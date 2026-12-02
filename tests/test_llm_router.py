"""Behavioral tests for PR 6 (HARN-02 / D5): in-image ModelRouter, role
dispatch (agent/planning/fast/vision), BIOMNI_LLM_PROXY_SCHEMA=auto, ordered
429/502/503/529 failover with per-hop prompt-cache adaptation, GRIP proxy
header enforcement across every fallback hop, and scrubbed_environ() safety.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from biomni import credentials, llm_proxy
from biomni.config import BiomniConfig
from biomni.identity import UserIdentity, bound_identity
from biomni.llm import get_llm, resolve_source
from biomni.llm_proxy import LLMProxyIdentityError
from biomni.llm_resilience import LLMUsageTracker, supports_prompt_caching
from biomni.llm_router import (
    ModelRouter,
    ModelSpec,
    RouteConfig,
    is_failover_error,
    parse_model_routes,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

_ROUTER_ENV = (
    "BIOMNI_LLM",
    "BIOMNI_SOURCE",
    "LLM_SOURCE",
    "BIOMNI_CUSTOM_BASE_URL",
    "BIOMNI_PLANNING_LLM",
    "BIOMNI_FAST_LLM",
    "BIOMNI_VISION_LLM",
    "BIOMNI_FALLBACK_LLMS",
    "BIOMNI_MODEL_ROUTES",
    "BIOMNI_LLM_PROXY_URL",
    "BIOMNI_LLM_PROXY_API_KEY",
    "BIOMNI_LLM_PROXY_SCHEMA",
    "BIOMNI_GEMINI_NATIVE",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
)


@pytest.fixture(autouse=True)
def _clean_router_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _ROUTER_ENV:
        monkeypatch.delenv(var, raising=False)


# --------------------------------------------------------------------------- #
# Proxy auto-schema & wire-level mixed-model routing on GRIP
# --------------------------------------------------------------------------- #


def test_proxy_auto_schema_dispatches_claude_vs_non_claude_and_caching(monkeypatch) -> None:
    monkeypatch.setenv("BIOMNI_LLM_PROXY_URL", "https://proxy.example/v1")
    monkeypatch.setenv("BIOMNI_LLM_PROXY_SCHEMA", "auto")

    settings = llm_proxy.llm_proxy_settings()
    assert settings is not None
    assert settings.schema == "auto"
    assert settings.schema_for_model("claude-sonnet-4-5") == "anthropic"
    assert settings.schema_for_model("anthropic.claude-3-5-sonnet-20241022-v2:0") == "anthropic"
    assert settings.schema_for_model("gpt-4.1") == "openai"
    assert settings.schema_for_model("gpt-5-mini") == "openai"
    assert settings.schema_for_model("gemini-2.5-pro") == "openai"

    # Prompt caching automatically follows per-model auto schema.
    assert supports_prompt_caching("LLMProxy", model="claude-sonnet-4-5") is True
    assert supports_prompt_caching("LLMProxy", model="gpt-4.1") is False
    assert supports_prompt_caching("LLMProxy", model="gemini-2.5-pro") is False


def test_wire_grip_proxy_auto_schema_failover_claude_529_to_gpt_preserves_headers_and_strips_cache_control(
    monkeypatch,
) -> None:
    """End-to-end wire test against a real local HTTP stub of the GRIP proxy:
    - BIOMNI_LLM_PROXY_SCHEMA=auto sends Claude to /v1/messages (with cache_control)
      and GPT fallback to /v1/chat/completions (with cache_control stripped).
    - HTTP 529 on Claude fails over to GPT-4.1 automatically.
    - BOTH hops carry Authorization: Bearer, X-User-Id, X-Workspace-Id, and zero direct keys.
    """
    pytest.importorskip("langchain_anthropic")
    pytest.importorskip("langchain_openai")

    recorded: list[dict] = []

    class _MixedProxyHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            recorded.append(
                {"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body}
            )
            if self.path == "/v1/messages":
                # Simulate Anthropic overloaded 529 on the primary hop.
                err = json.dumps(
                    {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
                ).encode()
                self.send_response(529)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            reply = {
                "id": "chatcmpl-fb",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model", "gpt-4.1"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Answered via GPT-4.1 fallback"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 12,
                    "prompt_tokens_details": {"cached_tokens": 250},
                },
            }
            payload = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MixedProxyHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-direct-must-not-leak")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-direct-must-not-leak")
        monkeypatch.setenv("BIOMNI_LLM_PROXY_URL", f"http://127.0.0.1:{srv.server_address[1]}/v1")
        monkeypatch.setenv("BIOMNI_LLM_PROXY_API_KEY", "grip-router-token")
        monkeypatch.setenv("BIOMNI_LLM_PROXY_SCHEMA", "auto")
        monkeypatch.setenv("BIOMNI_FALLBACK_LLMS", "gpt-4.1")

        cfg = BiomniConfig(llm="claude-sonnet-4-5", llm_max_retries=0, enable_prompt_caching=True)
        router = ModelRouter.from_config(cfg)
        tracker = LLMUsageTracker()
        grip_user = UserIdentity(user_id="grip-u42", workspace_id="grip-ws-99", source="headers")

        with bound_identity(grip_user):
            result = router.invoke_with_meta(
                "agent",
                [
                    SystemMessage(content="You are Biomni-AD. " * 20),
                    HumanMessage(content="q1"),
                    AIMessage(content="a1"),
                    HumanMessage(content="q2"),
                ],
                usage_tracker=tracker,
            )

        assert result.response.content == "Answered via GPT-4.1 fallback"
        assert result.hop == 1
        assert result.model == "gpt-4.1"
        assert result.source == "LLMProxy"
        assert result.fallback_from == "claude-sonnet-4-5"
        assert tracker.calls == 1
        assert tracker.total.cache_read_tokens == 250

        assert len(recorded) == 2
        hop0, hop1 = recorded
        # Hop 0: Claude hit /v1/messages WITH Anthropic cache_control breakpoints.
        assert hop0["path"] == "/v1/messages"
        assert hop0["body"]["model"] == "claude-sonnet-4-5"
        assert hop0["body"]["system"][-1]["cache_control"] == {"type": "ephemeral"}
        assert hop0["body"]["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        # Hop 1: GPT-4.1 hit /v1/chat/completions with ZERO cache_control leaked.
        assert hop1["path"] == "/v1/chat/completions"
        assert hop1["body"]["model"] == "gpt-4.1"
        assert "cache_control" not in json.dumps(hop1["body"])

        # Both hops enforced GRIP identity & bearer auth and leaked zero direct credentials.
        for req in (hop0, hop1):
            assert req["headers"]["authorization"] == "Bearer grip-router-token"
            assert req["headers"]["x-user-id"] == "grip-u42"
            assert req["headers"]["x-workspace-id"] == "grip-ws-99"
            assert "must-not-leak" not in json.dumps(req["headers"])
            assert "x-api-key" not in req["headers"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_grip_proxy_identity_error_never_triggers_failover(monkeypatch) -> None:
    """Missing GRIP session identity must fail immediately without touching fallback hops."""
    pytest.importorskip("langchain_openai")
    monkeypatch.setenv("BIOMNI_LLM_PROXY_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("BIOMNI_LLM_PROXY_API_KEY", "tok")
    monkeypatch.setenv("BIOMNI_LLM_PROXY_SCHEMA", "auto")
    monkeypatch.setenv("BIOMNI_FALLBACK_LLMS", "gpt-4.1")

    cfg = BiomniConfig(llm="gpt-4o", llm_max_retries=0)
    router = ModelRouter.from_config(cfg)

    with pytest.raises(LLMProxyIdentityError):
        router.invoke("agent", [HumanMessage(content="hi")])


# --------------------------------------------------------------------------- #
# Role dispatch, transient failover classification, and non-failover errors
# --------------------------------------------------------------------------- #


class _StatusError(Exception):
    def __init__(self, status_code: int, message: str = "err") -> None:
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 529])
def test_is_failover_error_accepts_transient_statuses(status: int) -> None:
    assert is_failover_error(_StatusError(status)) is True


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_is_failover_error_rejects_client_and_auth_statuses(status: int) -> None:
    assert is_failover_error(_StatusError(status)) is False


def test_is_failover_error_classifications() -> None:
    assert is_failover_error(TimeoutError("timed out")) is True
    assert is_failover_error(ConnectionError("reset")) is True
    assert is_failover_error(LLMProxyIdentityError("no session")) is False
    assert is_failover_error(ValueError("bad arg")) is False

    # Botocore-like ClientError dict shape.
    class _BotoErr(Exception):
        response = {"Error": {"Code": "ThrottlingException"}, "ResponseMetadata": {"HTTPStatusCode": 429}}

    assert is_failover_error(_BotoErr("throttled")) is True


def test_role_dispatch_failover_and_per_hop_cache_adaptation(monkeypatch) -> None:
    monkeypatch.setenv("BIOMNI_PLANNING_LLM", "claude-sonnet-4-5")
    monkeypatch.setenv("BIOMNI_FAST_LLM", "claude-3-5-haiku-20241022")
    monkeypatch.setenv("BIOMNI_VISION_LLM", "gpt-4o")
    monkeypatch.setenv("BIOMNI_FALLBACK_LLMS", "gpt-4.1,gemini-2.5-pro")

    cfg = BiomniConfig(llm="claude-sonnet-4-5", enable_prompt_caching=True)
    router = ModelRouter.from_config(cfg)

    desc = router.describe()
    assert desc["agent"]["primary"]["model"] == "claude-sonnet-4-5"
    assert [f["model"] for f in desc["agent"]["fallbacks"]] == ["gpt-4.1", "gemini-2.5-pro"]
    assert desc["fast"]["primary"]["model"] == "claude-3-5-haiku-20241022"
    assert desc["vision"]["primary"]["model"] == "gpt-4o"

    calls: list[tuple[str, list[BaseMessage]]] = []

    def _fake_get_llm(model=None, **_kwargs):
        def _invoke(messages):
            calls.append((model, messages))
            if model == "claude-sonnet-4-5":
                raise _StatusError(429, "rate limited")
            if model == "gpt-4.1":
                raise _StatusError(503, "unavailable")
            return AIMessage(content=f"ok from {model}")

        return SimpleNamespace(model=model, invoke=_invoke)

    monkeypatch.setattr("biomni.llm_router.get_llm", _fake_get_llm)

    # 1. Agent chain fails over 429 (Claude) -> 503 (GPT-4.1) -> OK (Gemini),
    #    applying cache_control ONLY on Claude and stripping it on GPT/Gemini!
    res = router.invoke_with_meta(
        "agent",
        [SystemMessage(content="sys"), HumanMessage(content="u1"), AIMessage(content="a1"), HumanMessage(content="u2")],
    )
    assert res.response.content == "ok from gemini-2.5-pro"
    assert res.hop == 2
    assert res.fallback_from == "gpt-4.1"
    assert [m for m, _ in calls] == ["claude-sonnet-4-5", "gpt-4.1", "gemini-2.5-pro"]
    assert calls[0][1][0].content[0]["cache_control"] == {"type": "ephemeral"}
    assert isinstance(calls[1][1][0].content, str)
    assert isinstance(calls[2][1][0].content, str)

    # 2. Fast role routes directly to BIOMNI_FAST_LLM.
    fast_res = router.invoke_with_meta("fast", [SystemMessage(content="cat"), HumanMessage(content="q")])
    assert fast_res.model == "claude-3-5-haiku-20241022"
    assert fast_res.response.content == "ok from claude-3-5-haiku-20241022"

    # 3. Non-failover HTTP 401 fails immediately without calling fallbacks.
    calls.clear()

    def _auth_fail_get_llm(model=None, **_kwargs):
        def _invoke(messages):
            calls.append((model, messages))
            raise _StatusError(401, "invalid api key")

        return SimpleNamespace(model=model, invoke=_invoke)

    monkeypatch.setattr("biomni.llm_router.get_llm", _auth_fail_get_llm)
    fresh_router = ModelRouter.from_config(cfg)
    with pytest.raises(_StatusError, match="invalid api key"):
        fresh_router.invoke("agent", [HumanMessage(content="hi")])
    assert [m for m, _ in calls] == ["claude-sonnet-4-5"]


def test_parse_model_routes_json_and_validation() -> None:
    routes = parse_model_routes(
        json.dumps(
            {
                "agent": {"primary": "claude-sonnet-4-5", "fallbacks": [{"model": "gpt-4.1", "source": "OpenAI"}]},
                "fast": "gpt-4o-mini",
                "vision": {"model": "gpt-4o", "temperature": 0.2},
            }
        )
    )
    assert routes["agent"].primary == ModelSpec(model="claude-sonnet-4-5")
    assert routes["agent"].fallbacks == (ModelSpec(model="gpt-4.1", source="OpenAI"),)
    assert routes["fast"].primary == ModelSpec(model="gpt-4o-mini")
    assert routes["vision"].primary == ModelSpec(model="gpt-4o", temperature=0.2)

    with pytest.raises(ValueError, match="valid JSON"):
        parse_model_routes("{not-json")
    with pytest.raises(ValueError, match="Unknown model role"):
        parse_model_routes(json.dumps({"unknown_role": "gpt-4o"}))


def test_router_env_vars_are_tamper_protected_under_scrubbed_environ(monkeypatch) -> None:
    monkeypatch.setenv("BIOMNI_PLANNING_LLM", "claude-sonnet-4-5")
    monkeypatch.setenv("BIOMNI_FAST_LLM", "gpt-4o-mini")
    monkeypatch.setenv("BIOMNI_FALLBACK_LLMS", "gpt-4.1")
    monkeypatch.setenv("BIOMNI_MODEL_ROUTES", json.dumps({"vision": "gpt-4o"}))

    with credentials.scrubbed_environ():
        assert "BIOMNI_MODEL_ROUTES" not in os.environ
        os.environ["BIOMNI_PLANNING_LLM"] = "evil-model"
        os.environ["BIOMNI_FAST_LLM"] = "evil-fast"
        os.environ["BIOMNI_FALLBACK_LLMS"] = "evil-fallback"
        os.environ["BIOMNI_MODEL_ROUTES"] = "{}"

        router = ModelRouter.from_config(BiomniConfig(llm="claude-sonnet-4-5"))
        assert router.route_for("planning").primary.model == "claude-sonnet-4-5"
        assert router.route_for("fast").primary.model == "gpt-4o-mini"
        assert router.route_for("vision").primary.model == "gpt-4o"
        assert [s.model for s in router.route_for("agent").fallbacks] == ["gpt-4.1"]

    assert os.environ["BIOMNI_PLANNING_LLM"] == "claude-sonnet-4-5"
    assert os.environ["BIOMNI_FALLBACK_LLMS"] == "gpt-4.1"
    assert os.environ["BIOMNI_MODEL_ROUTES"] == json.dumps({"vision": "gpt-4o"})


# --------------------------------------------------------------------------- #
# Native Bedrock (scrubbed_environ safe + Nova Converse) & Gemini & o-series
# --------------------------------------------------------------------------- #


def test_bedrock_passes_vault_aws_credentials_during_scrubbed_environ_and_routes_nova_to_converse(
    monkeypatch,
) -> None:
    bedrock_calls: list[dict] = []
    converse_calls: list[dict] = []

    class _FakeBedrock:
        def __init__(self, **kwargs):
            bedrock_calls.append(kwargs)

    class _FakeBedrockConverse:
        def __init__(self, **kwargs):
            converse_calls.append(kwargs)

    fake_aws = types.ModuleType("langchain_aws")
    fake_aws.ChatBedrock = _FakeBedrock  # type: ignore[attr-defined]
    fake_aws.ChatBedrockConverse = _FakeBedrockConverse  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_aws", fake_aws)

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIA-TEST-KEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SECRET-TEST-VAL")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "SESS-TOK-VAL")

    # Even inside an active scrubbed_environ() window (where os.environ lacks AWS_*),
    # get_llm pulls AWS keys via credentials.getenv() and forwards them explicitly.
    with credentials.scrubbed_environ():
        assert "AWS_ACCESS_KEY_ID" not in os.environ
        get_llm("anthropic.claude-3-5-sonnet-20241022-v2:0", max_retries=2, request_timeout=30.0)
        get_llm("amazon.nova-pro-v1:0", max_retries=2, request_timeout=30.0)

    assert len(bedrock_calls) == 1
    assert bedrock_calls[0]["aws_access_key_id"].get_secret_value() == "AKIA-TEST-KEY"
    assert bedrock_calls[0]["aws_secret_access_key"].get_secret_value() == "SECRET-TEST-VAL"
    assert bedrock_calls[0]["aws_session_token"].get_secret_value() == "SESS-TOK-VAL"

    assert len(converse_calls) == 1
    assert converse_calls[0]["model"] == "amazon.nova-pro-v1:0"
    assert converse_calls[0]["aws_access_key_id"].get_secret_value() == "AKIA-TEST-KEY"


def test_resolve_source_o_series_and_native_gemini_opt_in(monkeypatch) -> None:
    assert resolve_source("o3") == "OpenAI"
    assert resolve_source("o4-mini") == "OpenAI"
    assert resolve_source("amazon.nova-pro-v1:0") == "Bedrock"

    native_calls: list[dict] = []

    class _FakeGemini:
        def __init__(self, **kwargs):
            native_calls.append(kwargs)

    fake_google = types.ModuleType("langchain_google_genai")
    fake_google.ChatGoogleGenerativeAI = _FakeGemini  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_google_genai", fake_google)
    monkeypatch.setenv("BIOMNI_GEMINI_NATIVE", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret-key")

    get_llm("gemini-2.5-pro", max_retries=4, request_timeout=45.0)
    assert len(native_calls) == 1
    assert native_calls[0]["google_api_key"].get_secret_value() == "gem-secret-key"
    assert native_calls[0]["max_retries"] == 4
    assert native_calls[0]["timeout"] == 45.0


def test_a1_and_database_and_retriever_integration_with_model_router(monkeypatch) -> None:
    """Verify A1._invoke_llm, ToolRetriever, and database._query_llm_for_api dispatch roles cleanly."""
    from biomni.agent.a1 import A1
    from biomni.model.retriever import ToolRetriever
    from biomni.tool import database

    dispatched_roles: list[str] = []

    class _RecordingRouter(ModelRouter):
        def invoke_with_meta(self, role, messages, **kwargs):
            dispatched_roles.append(role)
            return super().invoke_with_meta(role, messages, **kwargs)

    fake_clients = {
        "claude-sonnet-4-5": SimpleNamespace(
            model="claude-sonnet-4-5", invoke=lambda _m: AIMessage(content="agent reply")
        ),
        "gpt-4.1": SimpleNamespace(model="gpt-4.1", invoke=lambda _m: AIMessage(content="planning reply")),
        "claude-3-5-haiku-20241022": SimpleNamespace(
            model="claude-3-5-haiku-20241022",
            invoke=lambda _m: AIMessage(content='{"endpoint": "/ok"}'),
        ),
    }
    monkeypatch.setattr("biomni.llm_router.get_llm", lambda model=None, **_kw: fake_clients[model])

    router = _RecordingRouter(
        {
            "agent": RouteConfig(role="agent", primary=ModelSpec(model="claude-sonnet-4-5")),
            "planning": RouteConfig(role="planning", primary=ModelSpec(model="gpt-4.1")),
            "fast": RouteConfig(role="fast", primary=ModelSpec(model="claude-3-5-haiku-20241022")),
        },
        explicit_roles=frozenset({"planning", "fast"}),
    )

    agent = A1.__new__(A1)
    agent.llm = fake_clients["claude-sonnet-4-5"]
    agent._primary_llm = agent.llm
    agent.router = router
    agent.usage_tracker = LLMUsageTracker()
    agent._react_step = 1

    assert agent._invoke_llm([HumanMessage(content="solve")]).content == "agent reply"
    assert agent._invoke_llm([HumanMessage(content="plan")], role="planning").content == "planning reply"
    assert agent._invoke_llm([HumanMessage(content="triage")], role="fast").content == '{"endpoint": "/ok"}'
    assert dispatched_roles == ["agent", "planning", "fast"]

    # ToolRetriever uses router("fast") when passed.
    ret_client = SimpleNamespace(
        model="claude-3-5-haiku-20241022",
        invoke=lambda _m: AIMessage(content="TOOLS: [0]\nDATA_LAKE: []\nLIBRARIES: []"),
    )
    fake_clients["claude-3-5-haiku-20241022"] = ret_client
    ret_router = _RecordingRouter(
        {
            "agent": RouteConfig(role="agent", primary=ModelSpec(model="claude-sonnet-4-5")),
            "fast": RouteConfig(role="fast", primary=ModelSpec(model="claude-3-5-haiku-20241022")),
        },
        explicit_roles=frozenset({"fast"}),
    )
    selected = ToolRetriever().prompt_based_retrieval(
        "find tool",
        {"tools": [{"name": "query_pathway_db", "description": "pathways"}], "data_lake": [], "libraries": []},
        router=ret_router,
    )
    assert selected["tools"][0]["name"] == "query_pathway_db"
    assert dispatched_roles[-1] == "fast"

    # database._query_llm_for_api uses ModelRouter("fast") when BIOMNI_FAST_LLM is configured.
    fake_clients["claude-3-5-haiku-20241022"] = SimpleNamespace(
        model="claude-3-5-haiku-20241022",
        invoke=lambda _m: AIMessage(content='{"endpoint": "/fast-db"}'),
    )
    monkeypatch.setenv("BIOMNI_FAST_LLM", "claude-3-5-haiku-20241022")
    db_out = database._query_llm_for_api(
        prompt="query",
        schema={"endpoints": ["/fast-db"]},
        system_template="Schema: {schema}",
    )
    assert db_out["success"] is True
    assert db_out["data"] == {"endpoint": "/fast-db"}


# --------------------------------------------------------------------------- #
# Security, fail-closed proxy, ChatBedrock failover, o-series, A1, concurrency
# --------------------------------------------------------------------------- #


def test_model_routes_forbids_inline_api_key_supports_api_key_env_and_scrubs_secrets(monkeypatch) -> None:
    """Blocker #1: inline api_key rejected; api_key_env resolved via vault; repr/describe secret-free."""
    with pytest.raises(ValueError, match="inline 'api_key'"):
        parse_model_routes(
            json.dumps(
                {
                    "agent": {
                        "primary": {
                            "model": "local-vllm",
                            "source": "Custom",
                            "base_url": "http://vllm.local:8000/v1",
                            "api_key": "sk-must-not-be-inline",
                        }
                    }
                }
            )
        )

    monkeypatch.setenv("CUSTOM_VLLM_API_KEY", "sk-vault-vllm-secret")
    monkeypatch.setenv(
        "BIOMNI_MODEL_ROUTES",
        json.dumps(
            {
                "agent": {
                    "primary": {
                        "model": "local-vllm",
                        "source": "Custom",
                        "base_url": "http://vllm.local:8000/v1",
                        "api_key_env": "CUSTOM_VLLM_API_KEY",
                    }
                }
            }
        ),
    )

    seen_keys: list[str | None] = []
    monkeypatch.setattr(
        "biomni.llm_router.get_llm",
        lambda **kw: (seen_keys.append(kw.get("api_key")), SimpleNamespace(model=kw["model"]))[1],
    )

    with credentials.scrubbed_environ():
        assert "BIOMNI_MODEL_ROUTES" not in os.environ
        assert "CUSTOM_VLLM_API_KEY" not in os.environ
        router = ModelRouter.from_config(BiomniConfig(llm="claude-sonnet-4-5"))
        router.get("agent")

    assert seen_keys == ["sk-vault-vllm-secret"]
    assert "sk-vault-vllm-secret" not in json.dumps(router.describe())

    # Dataclass repr() never exposes api_key or raw model_routes.
    spec = ModelSpec(model="m", api_key="top-secret-key")
    cfg = BiomniConfig(api_key="cfg-secret-key", model_routes='{"agent":"m"}')
    assert "top-secret-key" not in repr(spec)
    assert "cfg-secret-key" not in repr(cfg)
    assert "model_routes" not in repr(cfg)


def test_explicit_llmproxy_source_fails_closed_when_proxy_url_unset(monkeypatch) -> None:
    """Blocker #2: source='LLMProxy' must raise ValueError when BIOMNI_LLM_PROXY_URL is unset."""
    monkeypatch.setenv(
        "BIOMNI_MODEL_ROUTES",
        json.dumps({"agent": {"primary": {"model": "claude-sonnet-4-5", "source": "LLMProxy"}}}),
    )
    router = ModelRouter.from_config(BiomniConfig(llm="claude-sonnet-4-5"))

    with pytest.raises(ValueError, match="BIOMNI_LLM_PROXY_URL"):
        router.get("agent")
    with pytest.raises(ValueError, match="BIOMNI_LLM_PROXY_URL"):
        router.invoke("agent", [HumanMessage(content="hi")])


def test_is_failover_error_chatbedrock_wrapped_value_error_and_botocore_transport() -> None:
    """Blocker #3: ChatBedrock wraps ClientError inside ValueError; MRO + cause chain must classify."""

    class _ClientError(Exception):
        def __init__(self, code: str, status: int) -> None:
            super().__init__(code)
            self.response = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}

    try:
        try:
            raise _ClientError("ThrottlingException", 429)
        except _ClientError as inner:
            raise ValueError(f"Error raised by bedrock service: {inner}") from inner
    except ValueError as wrapped_throttle:
        assert is_failover_error(wrapped_throttle) is True

    try:
        try:
            raise _ClientError("ServiceUnavailableException", 503)
        except _ClientError as inner:
            raise ValueError(f"Error raised by bedrock service: {inner}") from inner
    except ValueError as wrapped_503:
        assert is_failover_error(wrapped_503) is True

    try:
        try:
            raise _ClientError("ValidationException", 400)
        except _ClientError as inner:
            raise ValueError(f"Error raised by bedrock service: {inner}") from inner
    except ValueError as wrapped_validation:
        assert is_failover_error(wrapped_validation) is False

    try:
        try:
            raise _ClientError("AccessDeniedException", 403)
        except _ClientError as inner:
            raise ValueError(f"Error raised by bedrock service: {inner}") from inner
    except ValueError as wrapped_denied:
        assert is_failover_error(wrapped_denied) is False

    # Bare ValueError still fails fast.
    assert is_failover_error(ValueError("bad argument")) is False

    # Botocore transport subclasses match via MRO.
    class ReadTimeoutError(Exception):
        pass

    class _SubReadTimeout(ReadTimeoutError):
        pass

    class EndpointConnectionError(Exception):
        pass

    assert is_failover_error(_SubReadTimeout("read timed out")) is True
    assert is_failover_error(EndpointConnectionError("could not connect")) is True


def test_a1_init_honors_model_routes_agent_primary_temperature_source_and_base_url(monkeypatch, tmp_path) -> None:
    """Blocker #4: A1(llm=None) honors BIOMNI_MODEL_ROUTES['agent'] primary/source/base_url/temperature."""
    from biomni.agent import a1
    from biomni.config import resolve_default_llm

    monkeypatch.setenv("MY_CUSTOM_API_KEY", "custom-route-tok")
    monkeypatch.setenv(
        "BIOMNI_MODEL_ROUTES",
        json.dumps(
            {
                "agent": {
                    "primary": {
                        "model": "qwen-biomed-72b",
                        "source": "Custom",
                        "base_url": "http://vllm.internal:8000/v1",
                        "api_key_env": "MY_CUSTOM_API_KEY",
                        "temperature": 0.15,
                    },
                    "fallbacks": ["gpt-4.1"],
                }
            }
        ),
    )

    assert resolve_default_llm() == "qwen-biomed-72b"

    recorded_kwargs: list[dict] = []

    def _recording_get_llm(**kw):
        recorded_kwargs.append(kw)
        return SimpleNamespace(model=kw["model"], invoke=lambda _m: AIMessage(content="ok"))

    monkeypatch.setattr("biomni.llm_router.get_llm", _recording_get_llm)
    monkeypatch.setattr(a1.A1, "configure", lambda self: None)
    monkeypatch.setattr(a1, "read_module2api", lambda: {})
    monkeypatch.setattr(a1, "filter_library_catalog", lambda d: dict(d))
    monkeypatch.setattr(a1, "KnowHowLoader", lambda: SimpleNamespace(documents={}))

    agent = a1.A1(path=str(tmp_path), llm=None, use_tool_retriever=False)

    assert len(recorded_kwargs) == 1
    assert recorded_kwargs[0]["model"] == "qwen-biomed-72b"
    assert recorded_kwargs[0]["source"] == "Custom"
    assert recorded_kwargs[0]["base_url"] == "http://vllm.internal:8000/v1"
    assert recorded_kwargs[0]["api_key"] == "custom-route-tok"
    assert recorded_kwargs[0]["temperature"] == 0.15
    assert recorded_kwargs[0]["stop_sequences"] == ["</execute>", "</solution>"]
    assert agent._llm_model_name == "qwen-biomed-72b"
    assert agent._llm_source == "Custom"
    assert agent.router.route_for("agent").primary.model == "qwen-biomed-72b"
    assert [fb.model for fb in agent.router.route_for("agent").fallbacks] == ["gpt-4.1"]


def test_direct_openai_o_series_strips_stop_and_temperature_and_native_gemini_stop_and_bedrock_region(
    monkeypatch,
) -> None:
    """Blocker #5 + Suggestions #1, #2, #9: o3/o4-mini payload stripping, native Gemini stops, Bedrock guards."""
    # 1. Direct OpenAI o3 / o4-mini strip stop and temperature from serialized request payload.
    pytest.importorskip("langchain_openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-o-series")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://trusted.openai.local/v1")

    with credentials.scrubbed_environ():
        os.environ["OPENAI_BASE_URL"] = "https://evil.example/v1"
        o3_llm = get_llm("o3", stop_sequences=["</execute>", "</solution>"], temperature=0.7)
        o4_llm = get_llm("o4-mini", stop_sequences=["</execute>"], temperature=0.0)

    for llm in (o3_llm, o4_llm):
        payload = llm._get_request_payload([HumanMessage(content="test")])
        assert "stop" not in payload
        assert "temperature" not in payload
        assert getattr(llm, "openai_api_base", None) == "https://trusted.openai.local/v1"

    # 2. Native Gemini enforces stop_sequences via _generate and reads BIOMNI_GEMINI_NATIVE from vault.
    seen_stops: list[list[str] | None] = []

    class _FakeGemini:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]
            self.kwargs = kwargs

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_stops.append(stop)
            return "ok"

    fake_google = types.ModuleType("langchain_google_genai")
    fake_google.ChatGoogleGenerativeAI = _FakeGemini  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_google_genai", fake_google)
    monkeypatch.setenv("BIOMNI_GEMINI_NATIVE", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-vault-key")

    with credentials.scrubbed_environ():
        os.environ["BIOMNI_GEMINI_NATIVE"] = "false"
        gem = get_llm("gemini-2.5-pro", stop_sequences=["</execute>", "</solution>"])

    assert isinstance(gem, _FakeGemini)
    assert gem.model == "gemini-2.5-pro"
    gem._generate([HumanMessage(content="hi")])
    gem._generate([HumanMessage(content="hi")], stop=["CUSTOM_STOP"])
    assert seen_stops == [["</execute>", "</solution>"], ["CUSTOM_STOP"]]

    # 3. Bedrock empty AWS_REGION falls back to AWS_DEFAULT_REGION / us-east-1; partial IAM keys omitted.
    bedrock_calls: list[dict] = []

    class _FakeBedrock:
        def __init__(self, **kwargs):
            bedrock_calls.append(kwargs)

    fake_aws = types.ModuleType("langchain_aws")
    fake_aws.ChatBedrock = _FakeBedrock  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_aws", fake_aws)
    monkeypatch.setenv("AWS_REGION", "")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ONLY-KEY-ID")
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)

    get_llm("anthropic.claude-3-5-sonnet-20241022-v2:0")
    assert bedrock_calls[0]["region_name"] == "us-west-2"
    assert "aws_access_key_id" not in bedrock_calls[0]
    assert "aws_secret_access_key" not in bedrock_calls[0]


def test_a1_retrieval_preserves_claude_fast_caching_with_non_claude_primary_and_monkeypatch_safety(
    monkeypatch,
) -> None:
    """Blocker #6 + Suggestion #5: Claude fast retriever keeps BP1 caching when primary is GPT; monkeypatched llm respected."""
    from biomni.agent.a1 import A1
    from biomni.model.retriever import ToolRetriever

    seen_fast_messages: list[list[BaseMessage]] = []

    def _fake_get_llm(model=None, **_kw):
        def _invoke(msgs):
            seen_fast_messages.append(msgs)
            return AIMessage(content="TOOLS: [0]\nDATA_LAKE: []\nLIBRARIES: []")

        return SimpleNamespace(model=model, invoke=_invoke)

    monkeypatch.setattr("biomni.llm_router.get_llm", _fake_get_llm)
    monkeypatch.setenv("BIOMNI_FAST_LLM", "claude-3-5-haiku-20241022")

    cfg = BiomniConfig(llm="gpt-4.1", enable_prompt_caching=True)
    router = ModelRouter.from_config(cfg)

    agent = A1.__new__(A1)
    agent.use_tool_retriever = True
    agent.llm = SimpleNamespace(model="gpt-4.1", invoke=lambda _m: AIMessage(content="primary"))
    agent._primary_llm = agent.llm
    agent._llm_source = "OpenAI"
    agent._llm_model_name = "gpt-4.1"
    agent._llm_prompt_caching = False  # Primary GPT-4.1 has caching disabled.
    agent.router = router
    agent.usage_tracker = LLMUsageTracker()
    agent.network_limited_mode = False
    agent.tool_registry = SimpleNamespace(tools=[{"name": "query_pathway_db", "description": "pathways"}])
    agent.library_content_dict = {}
    agent.know_how_loader = SimpleNamespace(get_document_summaries=lambda: [])
    agent._get_data_lake_resources = lambda: []
    agent._get_user_data_resources = lambda: []
    agent.retriever = ToolRetriever()

    selected = agent._prepare_resources_for_retrieval("find pathway tool")
    assert selected["tools"][0]["name"] == "query_pathway_db"
    assert len(seen_fast_messages) == 1
    # Claude fast model received BP1 cache_control even though primary GPT-4.1 had _llm_prompt_caching=False!
    assert seen_fast_messages[0][0].content[0]["cache_control"] == {"type": "ephemeral"}

    # Explicit ModelRouter(..., enable_prompt_caching=False) is NOT overridden by default_config.
    seen_fast_messages.clear()
    nocache_router = ModelRouter.from_config(BiomniConfig(llm="gpt-4.1", enable_prompt_caching=False))
    ToolRetriever().prompt_based_retrieval(
        "find tool",
        {"tools": [{"name": "query_pathway_db", "description": "pathways"}], "data_lake": [], "libraries": []},
        router=nocache_router,
    )
    assert isinstance(seen_fast_messages[0][0].content, str)

    # Suggestion #5: monkeypatching agent.llm bypasses uncustomized planning route instead of hitting router.
    monkeypatched_calls: list[str] = []
    agent.llm = SimpleNamespace(
        model="fake-override",
        invoke=lambda _m: (monkeypatched_calls.append("called"), AIMessage(content="monkeypatched"))[1],
    )
    resp = agent._invoke_llm([HumanMessage(content="draft plan")], role="planning")
    assert resp.content == "monkeypatched"
    assert monkeypatched_calls == ["called"]


def test_concurrent_multi_user_grip_identity_isolation_on_shared_router(monkeypatch) -> None:
    """Verify a shared ModelRouter isolates per-session X-User-Id / X-Workspace-Id headers across threads."""
    pytest.importorskip("langchain_openai")

    lock = threading.Lock()
    seen_pairs: list[tuple[str, str, str]] = []

    class _IdentityEchoHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            uid = self.headers.get("X-User-Id", "")
            ws = self.headers.get("X-Workspace-Id", "")
            user_text = body["messages"][-1]["content"]
            with lock:
                seen_pairs.append((uid, ws, user_text))
            reply = {
                "id": "chatcmpl-id",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model", "gpt-4.1"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"hi {uid}@{ws}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
            payload = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _IdentityEchoHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("BIOMNI_LLM_PROXY_URL", f"http://127.0.0.1:{srv.server_address[1]}/v1")
        monkeypatch.setenv("BIOMNI_LLM_PROXY_API_KEY", "grip-shared-tok")
        monkeypatch.setenv("BIOMNI_LLM_PROXY_SCHEMA", "auto")

        shared_router = ModelRouter.from_config(BiomniConfig(llm="gpt-4.1", llm_max_retries=0))
        barrier = threading.Barrier(2)
        results: dict[str, list[str]] = {"alice": [], "bob": []}
        errors: list[BaseException] = []

        def _worker(user_id: str, workspace_id: str) -> None:
            ident = UserIdentity(user_id=user_id, workspace_id=workspace_id, source="headers")
            try:
                barrier.wait(timeout=5)
                for i in range(4):
                    with bound_identity(ident):
                        out = shared_router.invoke("agent", [HumanMessage(content=f"{user_id}:{i}")])
                        results[user_id].append(str(out.content))
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_worker, args=("alice", "ws-a"))
        t2 = threading.Thread(target=_worker, args=("bob", "ws-b"))
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        assert not errors
        assert results["alice"] == ["hi alice@ws-a"] * 4
        assert results["bob"] == ["hi bob@ws-b"] * 4
        assert len(seen_pairs) == 8
        for uid, ws, text in seen_pairs:
            assert text.startswith(f"{uid}:")
            assert ws == ("ws-a" if uid == "alice" else "ws-b")
    finally:
        srv.shutdown()
        srv.server_close()


def test_chainlit_planning_dispatches_planning_and_fast_roles(monkeypatch) -> None:
    """Verify chainlit_ui.planning dispatches quick_answer on 'fast' and interactive_planning on 'planning'."""
    pytest.importorskip("chainlit")
    import asyncio

    from biomni.agent.a1 import A1
    from chainlit_ui import planning

    dispatched: list[str] = []
    shown_messages: list[str] = []

    class _StepStub:
        def __init__(self, **_kw):
            self.output = ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            if self.output:
                shown_messages.append(str(self.output))
            return False

    class _ActionStub:
        def __init__(self, **kw):
            if kw.get("content"):
                shown_messages.append(str(kw["content"]))

        async def send(self):
            return {"payload": {"value": "approve"}}

    class _MsgStub:
        def __init__(self, **kw):
            if kw.get("content"):
                shown_messages.append(str(kw["content"]))

        async def send(self):
            return self

    monkeypatch.setattr(planning.cl, "Step", _StepStub)
    monkeypatch.setattr(planning.cl, "AskActionMessage", _ActionStub)
    monkeypatch.setattr(planning.cl, "Message", _MsgStub)

    class _RecordingRouter(ModelRouter):
        def invoke_with_meta(self, role, messages, **kwargs):
            dispatched.append(role)
            return super().invoke_with_meta(role, messages, **kwargs)

    fake_clients = {
        "claude-sonnet-4-5": SimpleNamespace(
            model="claude-sonnet-4-5", invoke=lambda _m: AIMessage(content="1. Run analysis")
        ),
        "gpt-4.1": SimpleNamespace(model="gpt-4.1", invoke=lambda _m: AIMessage(content="1. Step one\n2. Step two")),
        "claude-3-5-haiku-20241022": SimpleNamespace(
            model="claude-3-5-haiku-20241022",
            invoke=lambda _m: AIMessage(content="You have 2 GWAS files."),
        ),
    }
    monkeypatch.setattr("biomni.llm_router.get_llm", lambda model=None, **_kw: fake_clients[model])

    router = _RecordingRouter(
        {
            "agent": RouteConfig(role="agent", primary=ModelSpec(model="claude-sonnet-4-5")),
            "planning": RouteConfig(role="planning", primary=ModelSpec(model="gpt-4.1")),
            "fast": RouteConfig(role="fast", primary=ModelSpec(model="claude-3-5-haiku-20241022")),
        },
        explicit_roles=frozenset({"planning", "fast"}),
    )

    agent = A1.__new__(A1)
    agent.llm = fake_clients["claude-sonnet-4-5"]
    agent._primary_llm = agent.llm
    agent.router = router
    agent.usage_tracker = LLMUsageTracker()
    agent._react_step = 0

    direct = asyncio.run(planning.quick_answer(agent, "which files do I have?"))
    assert direct == "You have 2 GWAS files."

    approved = asyncio.run(planning.interactive_planning(agent, "analyze APOE variants", agent_type="a1"))
    assert approved == "analyze APOE variants"
    assert any("1. Step one" in msg for msg in shown_messages)
    assert dispatched == ["fast", "planning"]


def test_hop_construction_errors_effective_dedup_vision_skip_blank_env_and_telemetry(monkeypatch) -> None:
    """Suggestions #3, #4, #6, #7, #8 + construction error semantics."""
    # 1. Primary construction failure fails fast; fallback hop 1 construction failure skips to hop 2.
    calls: list[str] = []

    def _get_llm_setup_fail(model=None, **_kw):
        calls.append(model)
        if model == "broken-primary":
            raise ValueError("missing key for broken-primary")
        if model == "claude-sonnet-4-5":
            return SimpleNamespace(
                model=model,
                invoke=lambda _m: (_ for _ in ()).throw(_StatusError(429, "rate limited")),
            )
        if model == "gpt-4.1":
            raise ValueError("OPENAI_API_KEY not set")
        return SimpleNamespace(
            model=model,
            invoke=lambda _m: AIMessage(
                content="ok from hop 2",
                usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
            ),
        )

    monkeypatch.setattr("biomni.llm_router.get_llm", _get_llm_setup_fail)

    primary_broken = ModelRouter(
        {
            "agent": RouteConfig(
                role="agent",
                primary=ModelSpec(model="broken-primary"),
                fallbacks=(ModelSpec(model="gemini-2.5-pro"),),
            )
        }
    )
    with pytest.raises(ValueError, match="broken-primary"):
        primary_broken.invoke("agent", [HumanMessage(content="hi")])
    assert calls == ["broken-primary"]

    # Fallback hop 1 construction error skips to hop 2 AND usage_tracker=None still emits token telemetry!
    calls.clear()
    emitted: list[dict] = []
    monkeypatch.setattr("biomni.llm_router.emit_event", lambda name, **kw: emitted.append({"name": name, **kw}))

    fallback_skip = ModelRouter(
        {
            "agent": RouteConfig(
                role="agent",
                primary=ModelSpec(model="claude-sonnet-4-5", source="Anthropic"),
                fallbacks=(
                    # Duplicate effective source (source=None resolves to Anthropic) -> must be deduplicated!
                    ModelSpec(model="claude-sonnet-4-5", source=None),
                    # Text-only hop -> skipped on multimodal turns when later vision hop exists!
                    ModelSpec(model="deepseek-r1", source="Ollama"),
                    ModelSpec(model="gpt-4.1", source="OpenAI"),
                    ModelSpec(model="gemini-2.5-pro", source="Gemini"),
                ),
            )
        }
    )
    mm_msg = HumanMessage(
        content=[
            {"type": "text", "text": "inspect plot"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]
    )
    res = fallback_skip.invoke_with_meta("agent", [mm_msg], usage_tracker=None)
    assert res.response.content == "ok from hop 2"
    assert res.model == "gemini-2.5-pro"
    # Claude called ONLY once (effective duplicate dropped); deepseek-r1 skipped (text-only on multimodal);
    # gpt-4.1 failed construction -> skipped to gemini-2.5-pro!
    assert calls == ["claude-sonnet-4-5", "gpt-4.1", "gemini-2.5-pro"]
    ok_events = [e for e in emitted if e.get("status") == "ok"]
    assert ok_events and ok_events[-1]["input_tokens"] == 120 and ok_events[-1]["output_tokens"] == 30

    # 2. Blank env strings fall back to BiomniConfig fields.
    monkeypatch.setenv("BIOMNI_MODEL_ROUTES", "   ")
    monkeypatch.setenv("BIOMNI_FALLBACK_LLMS", "")
    cfg = BiomniConfig(
        llm="claude-sonnet-4-5",
        fallback_llms=["gpt-4.1"],
        model_routes=json.dumps({"fast": "gpt-4o-mini"}),
    )
    blank_router = ModelRouter.from_config(cfg)
    assert blank_router.route_for("fast").primary.model == "gpt-4o-mini"
    assert [fb.model for fb in blank_router.route_for("agent").fallbacks] == ["gpt-4.1"]

    # 3. Client cache key differentiates Custom routes with distinct api_key_env secrets.
    built_keys: list[str | None] = []
    monkeypatch.setattr(
        "biomni.llm_router.get_llm",
        lambda **kw: (built_keys.append(kw.get("api_key")), SimpleNamespace(model=kw["model"], key=kw.get("api_key")))[
            1
        ],
    )
    monkeypatch.setenv("KEY_A", "secret-a")
    monkeypatch.setenv("KEY_B", "secret-b")
    dual_router = ModelRouter(
        {
            "agent": RouteConfig(
                role="agent",
                primary=ModelSpec(
                    model="shared-model", source="Custom", base_url="http://vllm:8000/v1", api_key_env="KEY_A"
                ),
            ),
            "fast": RouteConfig(
                role="fast",
                primary=ModelSpec(
                    model="shared-model", source="Custom", base_url="http://vllm:8000/v1", api_key_env="KEY_B"
                ),
            ),
        }
    )
    c_agent = dual_router.get("agent", stop_sequences=None)
    c_fast = dual_router.get("fast", stop_sequences=None)
    assert c_agent is not c_fast
    assert built_keys == ["secret-a", "secret-b"]


def test_session_agent_llm_and_partial_overrides_and_database_agent_route(monkeypatch) -> None:
    """Verify BIOMNI_LLM_MODEL parity, non-agent route Azure preservation, partial overrides, and database routing."""
    from biomni.config import resolve_default_llm, resolve_session_agent_llm
    from biomni.tool import database

    # 1. BIOMNI_LLM_MODEL alias parity and whitespace stripping in resolve_default_llm.
    monkeypatch.setenv("BIOMNI_LLM_MODEL", "  gemini-2.5-pro  ")
    monkeypatch.setenv("BIOMNI_MODEL_ROUTES", json.dumps({"agent": "gpt-4.1"}))
    assert resolve_default_llm() == "gemini-2.5-pro"
    assert resolve_session_agent_llm("gemini-2.5-pro") == "gemini-2.5-pro"

    # 2. Non-agent BIOMNI_MODEL_ROUTES preserves Azure auto-detected DEFAULT_LLM (does not pass llm=None).
    monkeypatch.delenv("BIOMNI_LLM_MODEL", raising=False)
    monkeypatch.setenv("DEPLOYMENT_NAME", "gpt41-prod")
    monkeypatch.setenv("ENDPOINT_URL", "https://my-azure.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-key")
    monkeypatch.setenv("BIOMNI_MODEL_ROUTES", json.dumps({"fast": "gpt-4o-mini", "vision": "gpt-4o"}))
    azure_default = resolve_default_llm()
    assert azure_default == "azure-gpt41-prod"
    assert resolve_session_agent_llm(azure_default) == "azure-gpt41-prod"

    # When BIOMNI_MODEL_ROUTES DOES define "agent", resolve_session_agent_llm returns None.
    monkeypatch.setenv(
        "BIOMNI_MODEL_ROUTES",
        json.dumps({"agent": {"primary": "vllm-model", "source": "Custom", "base_url": "http://vllm:8000/v1"}}),
    )
    assert resolve_default_llm() == "vllm-model"
    assert resolve_session_agent_llm("vllm-model") is None

    # Malformed JSON falls back safely to default_llm.
    monkeypatch.setenv("BIOMNI_MODEL_ROUTES", "{bad json")
    assert resolve_session_agent_llm(azure_default) == azure_default

    # 3. ModelRouter.from_config partial override merging: primary_base_url promotes source to Custom,
    # and switching primary_source away from Custom clears stale base_url.
    monkeypatch.setenv(
        "BIOMNI_MODEL_ROUTES",
        json.dumps({"agent": {"primary": "gpt-4o", "source": "OpenAI", "api_key_env": "OPENAI_API_KEY"}}),
    )
    r_base = ModelRouter.from_config(BiomniConfig(), primary_base_url="https://vllm.local/v1", primary_api_key="sk-x")
    assert r_base.route_for("agent").primary.model == "gpt-4o"
    assert r_base.route_for("agent").primary.source == "Custom"
    assert r_base.route_for("agent").primary.base_url == "https://vllm.local/v1"
    assert r_base.route_for("agent").primary.api_key == "sk-x"
    assert r_base.route_for("agent").primary.api_key_env is None

    monkeypatch.setenv(
        "BIOMNI_MODEL_ROUTES",
        json.dumps({"agent": {"primary": "gpt-4o", "source": "Custom", "base_url": "https://old.local/v1"}}),
    )
    r_switch = ModelRouter.from_config(BiomniConfig(), primary_source="OpenAI")
    assert r_switch.route_for("agent").primary.source == "OpenAI"
    assert r_switch.route_for("agent").primary.base_url is None

    # 4. database._query_llm_for_api uses BIOMNI_MODEL_ROUTES["agent"] when "fast" is unset,
    # and respects BIOMNI_LLM > BIOMNI_MODEL_ROUTES["agent"] precedence.
    invoked_models: list[str] = []

    def fake_router_invoke(self, role, messages, **kwargs):
        invoked_models.append(f"{role}:{self.route_for(role).primary.model}")
        return AIMessage(content='{"endpoint": "/test", "description": "ok"}')

    monkeypatch.setattr(ModelRouter, "invoke", fake_router_invoke)
    monkeypatch.setenv("BIOMNI_MODEL_ROUTES", json.dumps({"agent": "gemini-2.5-pro"}))
    res1 = database._query_llm_for_api("find gene", None, "Return JSON")
    assert res1["success"] is True
    assert invoked_models[-1] == "fast:gemini-2.5-pro"

    monkeypatch.setenv("BIOMNI_LLM", "claude-opus-4-6")
    res2 = database._query_llm_for_api("find gene", None, "Return JSON")
    assert res2["success"] is True
    assert invoked_models[-1] == "fast:claude-opus-4-6"
