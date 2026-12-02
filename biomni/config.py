"""
Biomni Configuration Management

Simple configuration class for centralizing common settings.
Maintains full backward compatibility with existing code.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from biomni import credentials


def resolve_data_lake_root() -> str:
    """Where the built-in data lake (including the AD-specific ``biomniAD`` subtree) lives on disk.

    Defaults to the ``data/biomni_data/data_lake`` folder shipped inside the repo, so a
    fresh checkout works with no configuration. Override with ``BIOMNI_DATA_LAKE_PATH``
    when the data lake is mounted somewhere else on the server (a dedicated volume, a
    different disk) - every caller resolves the location through this one function, so
    moving it later means setting one env var rather than hunting down hardcoded paths.
    """
    override = os.getenv("BIOMNI_DATA_LAKE_PATH", "").strip()
    if override:
        return os.path.abspath(override)
    repo_root = Path(__file__).resolve().parent.parent
    return str((repo_root / "data" / "biomni_data" / "data_lake").resolve())


def resolve_default_llm(fallback: str = "claude-sonnet-4-5") -> str:
    """Pick the default LLM model name from environment.

    Precedence: BIOMNI_LLM / BIOMNI_LLM_MODEL > BIOMNI_MODEL_ROUTES["agent"] >
    Azure OpenAI deployment > Azure Anthropic deployment > fallback.

    Azure OpenAI is selected only when DEPLOYMENT_NAME + ENDPOINT_URL + AZURE_OPENAI_API_KEY
    are all set. Azure Anthropic requires DEPLOYMENT_NAME + ENDPOINT_URL containing
    "anthropic" + AZURE_ANTHROPIC_API_KEY. This avoids misrouting users who configure
    both Azure providers with overlapping env vars.
    """
    override = (os.getenv("BIOMNI_LLM") or os.getenv("BIOMNI_LLM_MODEL") or "").strip()
    if override:
        return override

    raw_routes = (credentials.getenv("BIOMNI_MODEL_ROUTES") or "").strip()
    if raw_routes:
        try:
            from biomni.llm_router import parse_model_routes

            parsed_routes = parse_model_routes(raw_routes)
            if "agent" in parsed_routes:
                return parsed_routes["agent"].primary.model
        except ValueError:
            pass

    deployment = credentials.getenv("DEPLOYMENT_NAME")
    endpoint = credentials.getenv("ENDPOINT_URL")
    if deployment and endpoint:
        if credentials.getenv("AZURE_OPENAI_API_KEY"):
            return f"azure-{deployment}"
        if "anthropic" in endpoint and credentials.getenv("AZURE_ANTHROPIC_API_KEY"):
            return deployment

    return fallback


def resolve_session_agent_llm(default_llm: str) -> str | None:
    """Return the ``llm`` argument for constructing A1/AD1 in a chat session.

    Returns ``None`` only when neither ``BIOMNI_LLM`` nor ``BIOMNI_LLM_MODEL``
    is set and ``BIOMNI_MODEL_ROUTES`` explicitly defines an ``"agent"`` route,
    so A1/AD1 honors every field of ``BIOMNI_MODEL_ROUTES["agent"]`` while
    non-agent routes (e.g. ``fast`` or ``vision`` only) preserve ``default_llm``
    (including Azure auto-detected deployments).
    """
    if (os.getenv("BIOMNI_LLM") or os.getenv("BIOMNI_LLM_MODEL") or "").strip():
        return default_llm
    raw_routes = (credentials.getenv("BIOMNI_MODEL_ROUTES") or "").strip()
    if raw_routes:
        try:
            from biomni.llm_router import parse_model_routes

            if "agent" in parse_model_routes(raw_routes):
                return None
        except ValueError:
            pass
    return default_llm


@dataclass
class BiomniConfig:
    """Central configuration for Biomni agent.

    All settings are optional and have sensible defaults.
    API keys are still read from environment variables to maintain
    compatibility with existing .env file structure.

    Usage:
        # Create config with defaults
        config = BiomniConfig()

        # Override specific settings
        config = BiomniConfig(llm="gpt-4", timeout_seconds=1200)

        # Modify after creation
        config.path = "/custom/data/path"
    """

    # Data and execution settings
    path: str = os.path.join(os.path.expanduser("~"), ".biomni", "data")
    timeout_seconds: int = 600

    # LLM settings (API keys still from environment)
    llm: str = "claude-sonnet-4-5"
    temperature: float = 0.7

    # LLM resilience settings
    # Provider SDKs (anthropic, openai, etc.) implement their own exponential
    # backoff on 429 / 5xx - we forward these knobs to the SDK constructor.
    llm_max_retries: int = 3
    # Per-call request timeout (seconds). None disables. Distinct from
    # `timeout_seconds`, which gates code/tool execution, not LLM HTTP calls.
    llm_request_timeout: float | None = 120.0

    # Total wall-clock budget for one agent run (seconds). None disables (default,
    # preserving existing behavior). When set, the agent stops cleanly between
    # ReAct turns once the budget is exceeded - bounding the *number* of turns,
    # complementing `timeout_seconds` (which bounds a single code/tool step) and
    # the recursion limit. Recommended for interactive/demo deployments so a
    # long-running query fails fast and visibly instead of spinning.
    run_timeout_seconds: int | None = None

    # Prompt caching (currently honored for Anthropic models). When True the
    # agent annotates the large system prompt with cache_control so the
    # provider can charge cached-input rates on subsequent turns.
    enable_prompt_caching: bool = True

    # Per-run LLM usage / cost telemetry. Cheap; off by default to avoid
    # changing existing log output for users not opted in.
    enable_llm_telemetry: bool = False

    # Tool settings
    use_tool_retriever: bool = True
    auto_network_limited_mode: bool = True

    # Data licensing settings
    commercial_mode: bool = False  # If True, excludes non-commercial datasets

    # Custom model settings (for custom LLM serving)
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)  # Only for custom models, not provider API keys

    # LLM source (auto-detected if None)
    source: str | None = None

    # Multi-backend model routing overrides (HARN-02 / D5)
    planning_llm: str | None = None
    fast_llm: str | None = None
    vision_llm: str | None = None
    fallback_llms: list[str] = field(default_factory=list)
    model_routes: str | None = field(default=None, repr=False)

    # Third-party integrations
    protocols_io_access_token: str | None = None

    def __post_init__(self):
        """Load any environment variable overrides if they exist."""
        # Check for environment variable overrides (optional)
        # Support all known path env names for backwards compatibility.
        # Priority keeps BIOMNI_USER_DATA_PATH as the explicit user data root when set.
        # BIOMNI_DATA_PATH is preferred over BIOMNI_PATH because BIOMNI_PATH is often
        # reserved for built-in app data in container deployments.
        if os.getenv("BIOMNI_USER_DATA_PATH") or os.getenv("BIOMNI_DATA_PATH") or os.getenv("BIOMNI_PATH"):
            self.path = os.getenv("BIOMNI_USER_DATA_PATH") or os.getenv("BIOMNI_DATA_PATH") or os.getenv("BIOMNI_PATH")
        if os.getenv("BIOMNI_TIMEOUT_SECONDS"):
            self.timeout_seconds = int(os.getenv("BIOMNI_TIMEOUT_SECONDS"))
        if os.getenv("BIOMNI_LLM") or os.getenv("BIOMNI_LLM_MODEL"):
            self.llm = os.getenv("BIOMNI_LLM") or os.getenv("BIOMNI_LLM_MODEL")
        if os.getenv("BIOMNI_USE_TOOL_RETRIEVER"):
            self.use_tool_retriever = os.getenv("BIOMNI_USE_TOOL_RETRIEVER").lower() == "true"
        if os.getenv("BIOMNI_AUTO_NETWORK_LIMITED_MODE"):
            self.auto_network_limited_mode = os.getenv("BIOMNI_AUTO_NETWORK_LIMITED_MODE").lower() == "true"
        if os.getenv("BIOMNI_COMMERCIAL_MODE"):
            self.commercial_mode = os.getenv("BIOMNI_COMMERCIAL_MODE").lower() == "true"
        if os.getenv("BIOMNI_TEMPERATURE"):
            self.temperature = float(os.getenv("BIOMNI_TEMPERATURE"))
        if credentials.getenv("BIOMNI_CUSTOM_BASE_URL"):
            self.base_url = credentials.getenv("BIOMNI_CUSTOM_BASE_URL")
        if credentials.getenv("BIOMNI_CUSTOM_API_KEY"):
            self.api_key = credentials.getenv("BIOMNI_CUSTOM_API_KEY")
        if credentials.getenv("BIOMNI_SOURCE"):
            self.source = credentials.getenv("BIOMNI_SOURCE")

        # Multi-backend model routing env overrides (read via credentials vault so
        # generated code inside scrubbed_environ() cannot retarget routes).
        # Ignore whitespace-only env strings so programmatic BiomniConfig fields stay intact.
        env_planning = (credentials.getenv("BIOMNI_PLANNING_LLM") or "").strip()
        if env_planning:
            self.planning_llm = env_planning
        env_fast = (credentials.getenv("BIOMNI_FAST_LLM") or "").strip()
        if env_fast:
            self.fast_llm = env_fast
        env_vision = (credentials.getenv("BIOMNI_VISION_LLM") or "").strip()
        if env_vision:
            self.vision_llm = env_vision
        env_fallbacks = (credentials.getenv("BIOMNI_FALLBACK_LLMS") or "").strip()
        if env_fallbacks:
            self.fallback_llms = [part.strip() for part in env_fallbacks.split(",") if part.strip()]
        env_routes = (credentials.getenv("BIOMNI_MODEL_ROUTES") or "").strip()
        if env_routes:
            self.model_routes = env_routes

        # LLM resilience env-var overrides.
        if os.getenv("BIOMNI_LLM_MAX_RETRIES"):
            self.llm_max_retries = int(os.getenv("BIOMNI_LLM_MAX_RETRIES"))
        if os.getenv("BIOMNI_LLM_REQUEST_TIMEOUT"):
            raw = os.getenv("BIOMNI_LLM_REQUEST_TIMEOUT").strip().lower()
            self.llm_request_timeout = None if raw in ("", "none", "0") else float(raw)
        if os.getenv("BIOMNI_RUN_TIMEOUT_SECONDS"):
            raw = os.getenv("BIOMNI_RUN_TIMEOUT_SECONDS").strip().lower()
            # Non-positive (incl. a negative typo, which would arm a deadline in
            # the past and abort every run on turn 1) disables the budget.
            self.run_timeout_seconds = None if raw in ("", "none") else (int(raw) if int(raw) > 0 else None)
        if os.getenv("BIOMNI_ENABLE_PROMPT_CACHING"):
            self.enable_prompt_caching = os.getenv("BIOMNI_ENABLE_PROMPT_CACHING").lower() == "true"
        if os.getenv("BIOMNI_ENABLE_LLM_TELEMETRY"):
            self.enable_llm_telemetry = os.getenv("BIOMNI_ENABLE_LLM_TELEMETRY").lower() == "true"

        # Protocols.io access token (prefer specific env vars)
        env_token = credentials.getenv("PROTOCOLS_IO_ACCESS_TOKEN") or credentials.getenv(
            "BIOMNI_PROTOCOLS_IO_ACCESS_TOKEN"
        )
        if env_token:
            self.protocols_io_access_token = env_token

    def to_dict(self) -> dict:
        """Convert config to dictionary for easy access."""
        return {
            "path": self.path,
            "timeout_seconds": self.timeout_seconds,
            "llm": self.llm,
            "temperature": self.temperature,
            "llm_max_retries": self.llm_max_retries,
            "llm_request_timeout": self.llm_request_timeout,
            "run_timeout_seconds": self.run_timeout_seconds,
            "enable_prompt_caching": self.enable_prompt_caching,
            "enable_llm_telemetry": self.enable_llm_telemetry,
            "use_tool_retriever": self.use_tool_retriever,
            "auto_network_limited_mode": self.auto_network_limited_mode,
            "commercial_mode": self.commercial_mode,
            "base_url": self.base_url,
            "api_key": "***" if self.api_key and self.api_key != "EMPTY" else self.api_key,
            "source": self.source,
            "planning_llm": self.planning_llm,
            "fast_llm": self.fast_llm,
            "vision_llm": self.vision_llm,
            "fallback_llms": list(self.fallback_llms),
        }


# Global default config instance (optional, for convenience)
default_config = BiomniConfig()
