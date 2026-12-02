"""In-image multi-backend LLM router with role dispatch and transient failover.

Implements ``HARN-02`` / Decision ``D5`` natively over Biomni's LangChain chat
model factory (:func:`biomni.llm.get_llm`) with zero external gateway proxies
or ``litellm`` dependency:

* **Role-based dispatch:** ``agent`` (primary ReAct loop), ``planning``
  (Chainlit research plan drafting & revisions), ``fast`` (triage, tool
  retrieval, database API call generation), and ``vision`` (fallback visual
  inspection when the primary model is text-only).
* **Ordered transient failover:** Retries across configured fallback models on
  transient provider errors (HTTP 429, 500, 502, 503, 504, 529, Bedrock
  throttling/service errors even when wrapped by ``ChatBedrock`` in
  ``ValueError``, connection and timeout errors) while re-adapting Anthropic
  ``cache_control`` markers per hop so failing over from Claude to GPT/Gemini
  never leaks unsupported keys. Client/auth/policy errors (400, 401, 403, 404,
  422, ``LLMProxyIdentityError``) fail fast without failover.
* **Strict GRIP proxy enforcement:** Every hop constructs its client through
  :func:`biomni.llm.get_llm`, so when ``BIOMNI_LLM_PROXY_URL`` is set, every
  role and every fallback hop goes through the GRIP proxy carrying per-session
  ``X-User-Id`` and ``X-Workspace-Id`` headers (with ``BIOMNI_LLM_PROXY_SCHEMA=auto``
  dispatching Claude to ``/v1/messages`` and non-Claude to ``/v1/chat/completions``).
  Explicit ``source="LLMProxy"`` fails closed if ``BIOMNI_LLM_PROXY_URL`` is unset.
* **Tamper & secret safety:** All routing environment variables are read via
  :func:`biomni.credentials.getenv`; ``BIOMNI_MODEL_ROUTES`` forbids inline
  ``api_key`` secrets (use ``api_key_env`` naming a credential env var instead)
  and is scrubbed from ``os.environ`` during code execution.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

from biomni import credentials
from biomni.llm import ALLOWED_SOURCES, SourceType, get_llm, model_supports_vision, resolve_source
from biomni.llm_proxy import LLMProxyIdentityError, llm_proxy_settings
from biomni.llm_resilience import (
    LLMUsageTracker,
    extract_usage,
    prepare_messages_for_cache,
    strip_cache_control,
    supports_prompt_caching,
)
from biomni.observability import emit_event

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import BaseMessage

    from biomni.config import BiomniConfig

logger = logging.getLogger(__name__)

ModelRole = Literal["agent", "planning", "fast", "vision"]
VALID_ROLES: frozenset[str] = frozenset({"agent", "planning", "fast", "vision"})

# HTTP status codes that justify failing over to the next backend hop.
_FAILOVER_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504, 529})

# HTTP status codes that represent client/auth/config errors and must NEVER trigger failover.
_NON_FAILOVER_HTTP_STATUSES = frozenset({400, 401, 403, 404, 405, 409, 413, 422})

# Exception class names (matched case-insensitively across provider SDKs and MRO
# without hard-importing optional packages) that indicate transient availability issues.
_FAILOVER_ERROR_NAMES = frozenset(
    {
        "ratelimiterror",
        "internalservererror",
        "apitimeouterror",
        "apiconnectionerror",
        "serviceunavailableerror",
        "overloadederror",
        "resourceexhausted",
        "serviceunavailable",
        "deadlineexceeded",
        "throttlingexception",
        "modeltimeouterror",
        "timeoutexception",
        "readtimeout",
        "readtimeouterror",
        "connecttimeout",
        "connecttimeouterror",
        "connecterror",
        "endpointconnectionerror",
        "connectionclosederror",
        "remoteprotocolerror",
    }
)

_NON_FAILOVER_ERROR_NAMES = frozenset(
    {
        "badrequesterror",
        "authenticationerror",
        "permissiondeniederror",
        "notfounderror",
        "unprocessableentityerror",
        "invalidargumenterror",
        "invalidargument",
        "unauthenticated",
        "permissiondenied",
        "validationexception",
        "accessdeniedexception",
    }
)

# AWS Bedrock botocore error codes that indicate transient throttling / outage.
_BEDROCK_FAILOVER_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "InternalServerException",
        "ModelTimeoutException",
        "ModelNotReadyException",
    }
)

_BEDROCK_NON_FAILOVER_CODES = frozenset(
    {
        "ValidationException",
        "AccessDeniedException",
        "ResourceNotFoundException",
        "UnrecognizedClientException",
        "InvalidSignatureException",
    }
)


@dataclass(frozen=True)
class ModelSpec:
    """Target model and optional provider overrides for one router hop."""

    model: str
    source: SourceType | None = None
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    api_key_env: str | None = None
    temperature: float | None = None

    def resolve_api_key(self) -> str | None:
        """Resolve the hop's custom API key via ``api_key_env`` (vault) or direct ``api_key``."""
        if self.api_key_env:
            return credentials.getenv(self.api_key_env)
        return self.api_key

    def public_dict(self) -> dict[str, Any]:
        """Safe diagnostic view with credentials omitted."""
        out: dict[str, Any] = {"model": self.model}
        if self.source is not None:
            out["source"] = self.source
        if self.base_url is not None:
            out["base_url"] = self.base_url
        if self.api_key_env is not None:
            out["api_key_env"] = self.api_key_env
        if self.temperature is not None:
            out["temperature"] = self.temperature
        return out


@dataclass(frozen=True)
class RouteConfig:
    """Ordered primary + fallback hops configured for a single role."""

    role: ModelRole
    primary: ModelSpec
    fallbacks: tuple[ModelSpec, ...] = ()

    def chain(self) -> tuple[ModelSpec, ...]:
        """Return ordered hops deduplicated by ``(model, source, base_url)``."""
        seen: set[tuple[str, str | None, str | None]] = set()
        ordered: list[ModelSpec] = []
        for spec in (self.primary, *self.fallbacks):
            key = (spec.model, spec.source, spec.base_url)
            if key not in seen:
                seen.add(key)
                ordered.append(spec)
        return tuple(ordered)


@dataclass(frozen=True)
class RoutedCallResult:
    """Response plus routing metadata from one :meth:`ModelRouter.invoke_with_meta` call."""

    response: BaseMessage
    role: ModelRole
    hop: int
    model: str
    source: str | None
    fallback_from: str | None = None


def _extract_http_status(exc: BaseException) -> int | None:
    """Best-effort extraction of an HTTP status code from provider SDK exceptions."""
    for attr in ("status_code", "http_status", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and 100 <= val <= 599:
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        if isinstance(resp, dict):
            meta = resp.get("ResponseMetadata")
            if isinstance(meta, dict):
                status = meta.get("HTTPStatusCode")
                if isinstance(status, int) and 100 <= status <= 599:
                    return status
        else:
            status = getattr(resp, "status_code", None)
            if isinstance(status, int) and 100 <= status <= 599:
                return status
    return None


def _extract_botocore_error_code(exc: BaseException) -> str | None:
    resp = getattr(exc, "response", None)
    if isinstance(resp, dict):
        err = resp.get("Error")
        if isinstance(err, dict):
            code = err.get("Code")
            if isinstance(code, str) and code:
                return code
    return None


def _mro_names(exc: BaseException) -> list[str]:
    names: list[str] = []
    for cls in type(exc).__mro__:
        if cls in (Exception, BaseException, object):
            break
        names.append(cls.__name__.lower())
    return names


def is_failover_error(exc: BaseException) -> bool:
    """Return True when ``exc`` is a transient backend failure eligible for failover.

    Walks ``__cause__`` / ``__context__`` and class MROs so wrapped provider
    errors (notably ``langchain_aws.ChatBedrock`` wrapping botocore
    ``ClientError`` inside ``ValueError``) classify accurately, while bare
    ``ValueError`` / ``TypeError`` / ``KeyError``, ``LLMProxyIdentityError``,
    and client/auth HTTP errors (400/401/403/404/422) never trigger failover.
    """
    if isinstance(exc, LLMProxyIdentityError | TypeError | KeyError | ImportError):
        return False

    if isinstance(exc, TimeoutError | ConnectionError):
        return True

    # Walk __cause__ / __context__ (bounded) so LangChain / ChatBedrock wrappers
    # around SDK errors classify accurately while never letting LLMProxyIdentityError
    # or 4xx client/auth errors fail over.
    current: BaseException | None = exc
    seen: set[int] = set()
    for _ in range(6):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))

        if isinstance(current, LLMProxyIdentityError):
            return False

        names = _mro_names(current)
        if any(name in _NON_FAILOVER_ERROR_NAMES for name in names):
            return False

        boto_code = _extract_botocore_error_code(current)
        if boto_code in _BEDROCK_NON_FAILOVER_CODES:
            return False
        if boto_code in _BEDROCK_FAILOVER_CODES:
            return True

        status = _extract_http_status(current)
        if status is not None:
            if status in _NON_FAILOVER_HTTP_STATUSES:
                return False
            if status in _FAILOVER_HTTP_STATUSES:
                return True

        if any(name in _FAILOVER_ERROR_NAMES for name in names):
            return True
        if isinstance(current, TimeoutError | ConnectionError):
            return True

        current = current.__cause__ or current.__context__

    return False


def _parse_spec(entry: Any, *, field_name: str) -> ModelSpec:
    if isinstance(entry, str):
        model = entry.strip()
        if not model:
            raise ValueError(f"{field_name} model string must be non-empty")
        return ModelSpec(model=model)
    if isinstance(entry, dict):
        if "api_key" in entry and entry["api_key"] is not None:
            raise ValueError(
                f"{field_name} must not contain inline 'api_key' secrets; "
                "set 'api_key_env' to the name of a credential environment variable instead"
            )
        model_raw = entry.get("model")
        if not isinstance(model_raw, str) or not model_raw.strip():
            raise ValueError(f"{field_name} dict must include a non-empty 'model' string")
        source_raw = entry.get("source")
        source_val: SourceType | None = None
        if source_raw is not None:
            if not isinstance(source_raw, str) or source_raw not in ALLOWED_SOURCES:
                raise ValueError(f"{field_name}.source must be one of {sorted(ALLOWED_SOURCES)}, got {source_raw!r}")
            source_val = cast("SourceType", source_raw)
        base_url = entry.get("base_url")
        if base_url is not None and not isinstance(base_url, str):
            raise ValueError(f"{field_name}.base_url must be a string")
        api_key_env = entry.get("api_key_env")
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env.strip()):
            raise ValueError(f"{field_name}.api_key_env must be a non-empty environment variable name")
        temp_raw = entry.get("temperature")
        temp_val: float | None = None
        if temp_raw is not None:
            if isinstance(temp_raw, bool) or not isinstance(temp_raw, int | float):
                raise ValueError(f"{field_name}.temperature must be numeric")
            temp_val = float(temp_raw)
        return ModelSpec(
            model=model_raw.strip(),
            source=source_val,
            base_url=base_url.strip() if isinstance(base_url, str) and base_url.strip() else None,
            api_key_env=api_key_env.strip() if isinstance(api_key_env, str) else None,
            temperature=temp_val,
        )
    raise ValueError(f"{field_name} must be a model string or dict, got {type(entry).__name__}")


def parse_model_routes(raw_json: str | None) -> dict[ModelRole, RouteConfig]:
    """Parse ``BIOMNI_MODEL_ROUTES`` JSON into validated :class:`RouteConfig` entries.

    Example JSON::

        {
            "agent": {"primary": "claude-sonnet-4-5", "fallbacks": ["gpt-4.1"]},
            "fast": {"primary": "claude-3-5-haiku-20241022", "fallbacks": ["gpt-4o-mini"]},
            "vision": {"primary": {"model": "gpt-4o", "source": "OpenAI"}},
        }
    """
    if not raw_json or not raw_json.strip():
        return {}
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"BIOMNI_MODEL_ROUTES must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("BIOMNI_MODEL_ROUTES must be a JSON object mapping role names to route configs")

    routes: dict[ModelRole, RouteConfig] = {}
    for role_key, raw_cfg in parsed.items():
        role_norm = str(role_key).strip().lower()
        if role_norm not in VALID_ROLES:
            raise ValueError(f"Unknown model role {role_key!r} in BIOMNI_MODEL_ROUTES; valid: {sorted(VALID_ROLES)}")
        role_typed = cast("ModelRole", role_norm)

        if isinstance(raw_cfg, str):
            primary = _parse_spec(raw_cfg, field_name=f"BIOMNI_MODEL_ROUTES[{role_norm}]")
            routes[role_typed] = RouteConfig(role=role_typed, primary=primary)
            continue
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"BIOMNI_MODEL_ROUTES[{role_norm}] must be a string or object")

        if "primary" in raw_cfg:
            primary_entry = raw_cfg["primary"]
        elif "model" in raw_cfg:
            primary_entry = raw_cfg
        else:
            raise ValueError(f"BIOMNI_MODEL_ROUTES[{role_norm}] must specify 'primary' (or 'model')")

        primary = _parse_spec(primary_entry, field_name=f"BIOMNI_MODEL_ROUTES[{role_norm}].primary")
        fallbacks_raw = raw_cfg.get("fallbacks", [])
        if fallbacks_raw is None:
            fallbacks_raw = []
        if not isinstance(fallbacks_raw, list):
            raise ValueError(f"BIOMNI_MODEL_ROUTES[{role_norm}].fallbacks must be a list")
        fallbacks = tuple(
            _parse_spec(item, field_name=f"BIOMNI_MODEL_ROUTES[{role_norm}].fallbacks[{i}]")
            for i, item in enumerate(fallbacks_raw)
        )
        routes[role_typed] = RouteConfig(role=role_typed, primary=primary, fallbacks=fallbacks)

    return routes


def parse_fallback_list(raw: str | list[str] | tuple[str, ...] | None) -> tuple[ModelSpec, ...]:
    """Parse ``BIOMNI_FALLBACK_LLMS`` (comma-separated string or list) into ``ModelSpec``s."""
    if not raw:
        return ()
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    specs: list[ModelSpec] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            specs.append(ModelSpec(model=cleaned))
    return tuple(specs)


def _extract_finish_reason(response: Any) -> str | None:
    meta = getattr(response, "response_metadata", None) or {}
    if not isinstance(meta, dict):
        return None
    reason = meta.get("stop_reason") or meta.get("finish_reason")
    return str(reason) if reason else None


def _messages_contain_image(messages: list[BaseMessage]) -> bool:
    for msg in messages:
        content = getattr(msg, "content", None)
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") in ("image_url", "image", "input_image"):
                    return True
    return False


def _secret_digest(value: str | None) -> str | None:
    if not value:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


class ModelRouter:
    """Role-aware multi-backend LLM router with per-hop prompt-cache adaptation and failover."""

    def __init__(
        self,
        routes: dict[ModelRole, RouteConfig],
        *,
        default_temperature: float = 0.7,
        max_retries: int = 3,
        request_timeout: float | None = 120.0,
        enable_prompt_caching: bool = True,
        default_stop_sequences: list[str] | None = None,
        prebound_agent_llm: BaseChatModel | None = None,
        explicit_roles: frozenset[ModelRole] = frozenset(),
    ) -> None:
        if "agent" not in routes:
            raise ValueError("ModelRouter requires an 'agent' route")
        self._routes: dict[ModelRole, RouteConfig] = dict(routes)
        self._default_temperature = default_temperature
        self._max_retries = max_retries
        self._request_timeout = request_timeout
        self._enable_prompt_caching = enable_prompt_caching
        self._default_stop_sequences = list(default_stop_sequences) if default_stop_sequences is not None else None
        self._prebound_agent_llm = prebound_agent_llm
        self._explicit_roles = explicit_roles
        self._clients: dict[tuple[Any, ...], BaseChatModel] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_config(
        cls,
        config: BiomniConfig | None = None,
        *,
        primary_model: str | None = None,
        primary_source: SourceType | None = None,
        primary_base_url: str | None = None,
        primary_api_key: str | None = None,
        stop_sequences: list[str] | None = None,
        prebound_agent_llm: BaseChatModel | None = None,
    ) -> ModelRouter:
        """Build a :class:`ModelRouter` from ``BiomniConfig`` and tamper-protected env vars.

        Precedence per role: explicit constructor override > ``BIOMNI_MODEL_ROUTES``
        JSON > dedicated role env var (``BIOMNI_PLANNING_LLM`` / ``BIOMNI_FAST_LLM``
        / ``BIOMNI_VISION_LLM``) > primary ``agent`` model. ``BIOMNI_FALLBACK_LLMS``
        appends global fallbacks to roles that do not declare their own fallback list.
        """
        from biomni.config import default_config

        cfg = config if config is not None else default_config
        agent_model = (primary_model or cfg.llm).strip()
        cfg_source = cfg.source if cfg.source in ALLOWED_SOURCES else None
        agent_source = primary_source if primary_source in ALLOWED_SOURCES else cast("SourceType | None", cfg_source)
        agent_base_url = primary_base_url if primary_base_url is not None else cfg.base_url
        agent_api_key = primary_api_key if primary_api_key not in (None, "EMPTY") else cfg.api_key

        agent_primary = ModelSpec(
            model=agent_model,
            source=agent_source,
            base_url=agent_base_url,
            api_key=agent_api_key,
        )

        env_routes = (credentials.getenv("BIOMNI_MODEL_ROUTES") or "").strip()
        raw_routes = env_routes if env_routes else getattr(cfg, "model_routes", None)
        json_routes = parse_model_routes(raw_routes)

        env_fallbacks = (credentials.getenv("BIOMNI_FALLBACK_LLMS") or "").strip()
        global_fallbacks = (
            parse_fallback_list(env_fallbacks)
            if env_fallbacks
            else parse_fallback_list(getattr(cfg, "fallback_llms", None))
        )

        explicit_roles: set[ModelRole] = set(json_routes.keys())
        routes: dict[ModelRole, RouteConfig] = {}

        # 1. Agent role (always present).
        if "agent" in json_routes:
            agent_route = json_routes["agent"]
            # An explicit constructor override takes precedence over env JSON.
            explicit_override_differs = (
                (primary_model is not None and primary_model.strip() != agent_route.primary.model)
                or (primary_source is not None and primary_source != agent_route.primary.source)
                or (primary_base_url is not None and primary_base_url != agent_route.primary.base_url)
                or (primary_api_key not in (None, "EMPTY") and primary_api_key != agent_route.primary.api_key)
            )
            if primary_model is not None and primary_model.strip() != agent_route.primary.model:
                agent_route = RouteConfig(
                    role="agent",
                    primary=agent_primary,
                    fallbacks=agent_route.fallbacks or global_fallbacks,
                )
            elif explicit_override_differs:
                if primary_source is not None:
                    merged_source: SourceType | None = primary_source
                elif primary_base_url is not None:
                    merged_source = "Custom"
                else:
                    merged_source = agent_route.primary.source
                if primary_base_url is not None:
                    merged_base_url: str | None = primary_base_url
                elif primary_source is not None and primary_source != "Custom":
                    merged_base_url = None
                else:
                    merged_base_url = agent_route.primary.base_url
                merged_primary = ModelSpec(
                    model=agent_route.primary.model,
                    source=merged_source,
                    base_url=merged_base_url,
                    api_key=(
                        primary_api_key if primary_api_key not in (None, "EMPTY") else agent_route.primary.api_key
                    ),
                    api_key_env=None if primary_api_key not in (None, "EMPTY") else agent_route.primary.api_key_env,
                    temperature=agent_route.primary.temperature,
                )
                agent_route = RouteConfig(
                    role="agent",
                    primary=merged_primary,
                    fallbacks=agent_route.fallbacks or global_fallbacks,
                )
            elif not agent_route.fallbacks and global_fallbacks:
                agent_route = RouteConfig(role="agent", primary=agent_route.primary, fallbacks=global_fallbacks)
            routes["agent"] = agent_route
        else:
            routes["agent"] = RouteConfig(role="agent", primary=agent_primary, fallbacks=global_fallbacks)

        effective_agent_primary = routes["agent"].primary

        # 2. Planning & fast roles.
        role_env_map: tuple[tuple[ModelRole, str, str], ...] = (
            ("planning", "BIOMNI_PLANNING_LLM", "planning_llm"),
            ("fast", "BIOMNI_FAST_LLM", "fast_llm"),
        )
        for role_name, env_var, cfg_attr in role_env_map:
            if role_name in json_routes:
                rc = json_routes[role_name]
                if not rc.fallbacks and global_fallbacks:
                    rc = RouteConfig(role=role_name, primary=rc.primary, fallbacks=global_fallbacks)
                routes[role_name] = rc
                continue

            env_model = (credentials.getenv(env_var) or "").strip()
            cfg_model = (getattr(cfg, cfg_attr, None) or "").strip() if not env_model else ""
            chosen = env_model or cfg_model
            if chosen:
                explicit_roles.add(role_name)
                role_primary = (
                    effective_agent_primary if chosen == effective_agent_primary.model else ModelSpec(model=chosen)
                )
                routes[role_name] = RouteConfig(role=role_name, primary=role_primary, fallbacks=global_fallbacks)
            else:
                routes[role_name] = RouteConfig(
                    role=role_name,
                    primary=effective_agent_primary,
                    fallbacks=routes["agent"].fallbacks,
                )

        # 3. Vision role (present when explicitly configured OR when the primary agent model is vision-capable).
        vision_fallbacks = tuple(fb for fb in global_fallbacks if model_supports_vision(fb.model, fb.source))
        if "vision" in json_routes:
            vc = json_routes["vision"]
            if not vc.fallbacks and vision_fallbacks:
                vc = RouteConfig(role="vision", primary=vc.primary, fallbacks=vision_fallbacks)
            routes["vision"] = vc
        else:
            env_vision = (credentials.getenv("BIOMNI_VISION_LLM") or "").strip()
            cfg_vision = (getattr(cfg, "vision_llm", None) or "").strip() if not env_vision else ""
            chosen_vision = env_vision or cfg_vision
            if chosen_vision:
                explicit_roles.add("vision")
                vision_primary = (
                    effective_agent_primary
                    if chosen_vision == effective_agent_primary.model
                    else ModelSpec(model=chosen_vision)
                )
                routes["vision"] = RouteConfig(role="vision", primary=vision_primary, fallbacks=vision_fallbacks)
            elif model_supports_vision(effective_agent_primary.model, effective_agent_primary.source):
                routes["vision"] = RouteConfig(
                    role="vision",
                    primary=effective_agent_primary,
                    fallbacks=vision_fallbacks,
                )

        return cls(
            routes,
            default_temperature=cfg.temperature,
            max_retries=cfg.llm_max_retries,
            request_timeout=cfg.llm_request_timeout,
            enable_prompt_caching=cfg.enable_prompt_caching,
            default_stop_sequences=stop_sequences,
            prebound_agent_llm=prebound_agent_llm,
            explicit_roles=frozenset(explicit_roles),
        )

    def has_role(self, role: ModelRole) -> bool:
        """Whether ``role`` has a configured route."""
        return role in self._routes

    def has_custom_route(self, role: ModelRole) -> bool:
        """Whether ``role`` is explicitly overridden or carries fallback hops."""
        route = self._routes.get(role)
        if route is None:
            return False
        return role in self._explicit_roles or len(route.chain()) > 1

    def route_for(self, role: ModelRole) -> RouteConfig:
        """Return the :class:`RouteConfig` for ``role`` (raising ``KeyError`` if absent)."""
        if role not in self._routes:
            raise KeyError(f"No model route configured for role {role!r}")
        return self._routes[role]

    def _resolve_hop_source(self, spec: ModelSpec, *, is_primary_agent_hop: bool) -> SourceType | None:
        """Resolve the provider source for one hop without letting primary env overrides hijack cross-provider fallbacks."""
        if llm_proxy_settings() is not None:
            return "LLMProxy"
        if spec.source is not None:
            if spec.source == "LLMProxy":
                raise ValueError("source 'LLMProxy' needs BIOMNI_LLM_PROXY_URL to be set")
            return spec.source
        if spec.base_url is not None:
            return "Custom"
        if not is_primary_agent_hop:
            # For cross-provider roles/fallbacks (e.g. local Custom primary + cloud gpt-4o
            # vision/fallback), infer the source directly from the model name before falling
            # back to global LLM_SOURCE/BIOMNI_SOURCE env vars.
            try:
                return resolve_source(spec.model, None, None, ignore_env_source=True)
            except ValueError:
                pass
        try:
            return resolve_source(spec.model, None, spec.base_url)
        except ValueError:
            return None

    def _build_hop_client(
        self,
        spec: ModelSpec,
        *,
        is_primary_agent_hop: bool,
        stop_sequences: list[str] | None,
        temperature: float | None,
    ) -> BaseChatModel:
        if (
            is_primary_agent_hop
            and self._prebound_agent_llm is not None
            and temperature is None
            and spec.temperature is None
            and stop_sequences == self._default_stop_sequences
        ):
            return self._prebound_agent_llm

        proxy_settings = llm_proxy_settings()
        proxy_key = (
            (proxy_settings.root_url, proxy_settings.schema, _secret_digest(proxy_settings.api_key))
            if proxy_settings is not None
            else None
        )
        effective_temp = (
            temperature
            if temperature is not None
            else (spec.temperature if spec.temperature is not None else self._default_temperature)
        )
        effective_source = self._resolve_hop_source(spec, is_primary_agent_hop=is_primary_agent_hop)
        resolved_api_key = spec.resolve_api_key()
        stop_key = tuple(stop_sequences) if stop_sequences is not None else None
        cache_key = (
            spec.model,
            effective_source,
            spec.base_url,
            _secret_digest(resolved_api_key),
            effective_temp,
            stop_key,
            proxy_key,
        )
        with self._lock:
            cached = self._clients.get(cache_key)
            if cached is not None:
                return cached

        # Construct outside the lock so concurrent sessions do not block each other.
        # Note: get_llm() enforces llm_proxy_settings() ahead of source/base_url, so
        # GRIP deployments never bypass the proxy regardless of effective_source.
        client = get_llm(
            model=spec.model,
            temperature=effective_temp,
            stop_sequences=stop_sequences,
            source=None if proxy_settings is not None else effective_source,
            base_url=spec.base_url,
            api_key=resolved_api_key,
            max_retries=self._max_retries,
            request_timeout=self._request_timeout,
        )
        with self._lock:
            self._clients.setdefault(cache_key, client)
            return self._clients[cache_key]

    def get(
        self,
        role: ModelRole = "agent",
        *,
        stop_sequences: list[str] | None = None,
        temperature: float | None = None,
    ) -> BaseChatModel:
        """Return the primary :class:`BaseChatModel` for ``role``."""
        route = self.route_for(role)
        primary_agent_spec = self._routes["agent"].primary
        effective_stops = (
            stop_sequences
            if stop_sequences is not None
            else (self._default_stop_sequences if role == "agent" else None)
        )
        return self._build_hop_client(
            route.primary,
            is_primary_agent_hop=(role == "agent" and route.primary == primary_agent_spec),
            stop_sequences=effective_stops,
            temperature=temperature,
        )

    def _deduplicated_resolved_chain(
        self,
        role: ModelRole,
        route: RouteConfig,
    ) -> list[tuple[ModelSpec, bool, SourceType | None]]:
        """Resolve and deduplicate hops by effective ``(model, resolved_source, base_url)``."""
        primary_agent_spec = self._routes["agent"].primary
        resolved_hops: list[tuple[ModelSpec, bool, SourceType | None]] = []
        seen_effective: set[tuple[str, SourceType | None, str | None]] = set()
        for idx, spec in enumerate(route.chain()):
            is_primary_agent = idx == 0 and role == "agent" and spec == primary_agent_spec
            hop_source = self._resolve_hop_source(spec, is_primary_agent_hop=is_primary_agent)
            eff_key = (spec.model, hop_source, spec.base_url)
            if eff_key in seen_effective:
                continue
            seen_effective.add(eff_key)
            resolved_hops.append((spec, is_primary_agent, hop_source))
        return resolved_hops

    def invoke_with_meta(
        self,
        role: ModelRole,
        messages: list[BaseMessage],
        *,
        cache_system: bool = True,
        rolling_prefix: bool = True,
        stop_sequences: list[str] | None = None,
        temperature: float | None = None,
        usage_tracker: LLMUsageTracker | None = None,
        step: int | None = None,
        enable_prompt_caching: bool | None = None,
        primary_override: Any = None,
    ) -> RoutedCallResult:
        """Invoke ``role`` across its ordered primary -> fallback chain with per-hop cache adaptation."""
        route = self.route_for(role)
        resolved_chain = self._deduplicated_resolved_chain(role, route)
        effective_stops = (
            stop_sequences
            if stop_sequences is not None
            else (self._default_stop_sequences if role == "agent" else None)
        )
        cache_enabled = self._enable_prompt_caching if enable_prompt_caching is None else enable_prompt_caching
        has_images = _messages_contain_image(messages)

        # Strip any pre-existing cache_control once for cross-provider fallback safety.
        stripped_messages: list[BaseMessage] | None = None
        fallback_from: str | None = None

        for hop_idx, (spec, is_primary_agent, hop_source) in enumerate(resolved_chain):
            hop_model = spec.model

            # When a multimodal turn fails over, skip text-only fallback hops if
            # a later vision-capable hop is available so we don't abort on HTTP 400.
            if (
                hop_idx > 0
                and has_images
                and not model_supports_vision(hop_model, hop_source)
                and any(
                    model_supports_vision(later_spec.model, later_source)
                    for later_spec, _later_primary, later_source in resolved_chain[hop_idx + 1 :]
                )
            ):
                logger.warning(
                    "Skipping text-only fallback hop %d (model=%s) for multimodal request",
                    hop_idx,
                    hop_model,
                )
                continue

            started = time.monotonic()
            try:
                if hop_idx == 0 and primary_override is not None:
                    client = primary_override
                    hop_model = (
                        getattr(client, "model", None)
                        or getattr(client, "model_name", None)
                        or getattr(client, "model_id", None)
                        or spec.model
                    )
                else:
                    client = self._build_hop_client(
                        spec,
                        is_primary_agent_hop=is_primary_agent,
                        stop_sequences=effective_stops,
                        temperature=temperature,
                    )
            except Exception as exc:
                has_next = hop_idx + 1 < len(resolved_chain)
                # Primary hop construction errors fail loudly; backup hop setup
                # errors (e.g. optional fallback provider key unset) skip to any
                # remaining fallback hop unless it is a proxy identity failure.
                skip_fallback = hop_idx > 0 and has_next and not isinstance(exc, LLMProxyIdentityError)
                self._emit_call(
                    response=None,
                    elapsed_s=time.monotonic() - started,
                    status="error",
                    role=role,
                    hop=hop_idx,
                    model=hop_model,
                    source=hop_source,
                    fallback_from=fallback_from,
                    step=step,
                    error_type=type(exc).__name__,
                    will_failover=skip_fallback,
                )
                if skip_fallback:
                    logger.warning(
                        "LLM fallback hop %d could not initialize role=%s model=%s (%s); trying next hop",
                        hop_idx,
                        role,
                        hop_model,
                        type(exc).__name__,
                    )
                    fallback_from = hop_model
                    continue
                raise

            hop_supports_cache = cache_enabled and supports_prompt_caching(hop_source, model=hop_model)
            if cache_system and hop_supports_cache:
                base_for_hop = messages if hop_idx == 0 else (stripped_messages or strip_cache_control(messages))
                hop_messages = prepare_messages_for_cache(
                    base_for_hop,
                    hop_source,
                    model=hop_model,
                    enabled=True,
                    rolling_prefix=rolling_prefix,
                )
            else:
                if stripped_messages is None:
                    stripped_messages = strip_cache_control(messages)
                hop_messages = stripped_messages

            try:
                response = client.invoke(hop_messages)
            except Exception as exc:
                has_next = hop_idx + 1 < len(resolved_chain)
                will_failover = has_next and is_failover_error(exc)
                self._emit_call(
                    response=None,
                    elapsed_s=time.monotonic() - started,
                    status="error",
                    role=role,
                    hop=hop_idx,
                    model=hop_model,
                    source=hop_source,
                    fallback_from=fallback_from,
                    step=step,
                    error_type=type(exc).__name__,
                    will_failover=will_failover,
                )
                if will_failover:
                    next_spec = resolved_chain[hop_idx + 1][0]
                    logger.warning(
                        "LLM hop %d failed for role=%s model=%s (%s); failing over to model=%s",
                        hop_idx,
                        role,
                        hop_model,
                        type(exc).__name__,
                        next_spec.model,
                    )
                    fallback_from = hop_model
                    continue
                raise

            usage = None
            if usage_tracker is not None:
                try:
                    usage = usage_tracker.record(response)
                except Exception:
                    logger.debug("usage tracking failed", exc_info=True)
            else:
                try:
                    usage = extract_usage(response)
                except Exception:
                    logger.debug("usage extraction failed", exc_info=True)

            self._emit_call(
                response=response,
                elapsed_s=time.monotonic() - started,
                status="ok",
                role=role,
                hop=hop_idx,
                model=hop_model,
                source=hop_source,
                fallback_from=fallback_from,
                step=step,
                usage=usage,
            )
            return RoutedCallResult(
                response=response,
                role=role,
                hop=hop_idx,
                model=hop_model,
                source=hop_source,
                fallback_from=fallback_from,
            )

        raise RuntimeError(f"ModelRouter exhausted all hops for role={role!r}")  # pragma: no cover

    def invoke(
        self,
        role: ModelRole,
        messages: list[BaseMessage],
        *,
        cache_system: bool = True,
        rolling_prefix: bool = True,
        stop_sequences: list[str] | None = None,
        temperature: float | None = None,
        usage_tracker: LLMUsageTracker | None = None,
        step: int | None = None,
        enable_prompt_caching: bool | None = None,
        primary_override: Any = None,
    ) -> BaseMessage:
        """Invoke ``role`` and return the chat model response message."""
        return self.invoke_with_meta(
            role,
            messages,
            cache_system=cache_system,
            rolling_prefix=rolling_prefix,
            stop_sequences=stop_sequences,
            temperature=temperature,
            usage_tracker=usage_tracker,
            step=step,
            enable_prompt_caching=enable_prompt_caching,
            primary_override=primary_override,
        ).response

    @staticmethod
    def _emit_call(
        *,
        response: Any,
        elapsed_s: float,
        status: str,
        role: ModelRole,
        hop: int,
        model: str,
        source: str | None,
        fallback_from: str | None,
        step: int | None,
        usage: Any = None,
        error_type: str | None = None,
        will_failover: bool | None = None,
    ) -> None:
        try:
            fields: dict[str, Any] = {
                "status": status,
                "role": role,
                "hop": hop,
                "latency_ms": round(elapsed_s * 1000, 1),
                "model": model,
                "source": source,
                "step": step,
            }
            if fallback_from is not None:
                fields["fallback_from"] = fallback_from
            if error_type is not None:
                fields["error_type"] = error_type
            if will_failover is not None:
                fields["will_failover"] = will_failover
            if response is not None:
                fields["finish_reason"] = _extract_finish_reason(response)
            if usage is not None:
                fields["input_tokens"] = usage.input_tokens
                fields["output_tokens"] = usage.output_tokens
                fields["cache_read_tokens"] = usage.cache_read_tokens
                fields["cache_creation_tokens"] = usage.cache_creation_tokens
            emit_event("llm_call", logger=logger, **{k: v for k, v in fields.items() if v is not None})
        except Exception:  # pragma: no cover - telemetry must never break a run
            logger.debug("llm_call telemetry failed", exc_info=True)

    def describe(self) -> dict[str, Any]:
        """Structured, credential-free summary of configured routes for startup logs."""
        out: dict[str, Any] = {}
        for role, rc in sorted(self._routes.items()):
            chain = rc.chain()
            out[role] = {
                "primary": chain[0].public_dict(),
                "fallbacks": [spec.public_dict() for spec in chain[1:]],
            }
        return out


__all__ = [
    "VALID_ROLES",
    "ModelRole",
    "ModelRouter",
    "ModelSpec",
    "RouteConfig",
    "RoutedCallResult",
    "is_failover_error",
    "parse_fallback_list",
    "parse_model_routes",
]
