"""Behavioral tests for PR 5 (HARN-01): rolling 2-breakpoint prompt caching,
immutable SystemMessage mid-run, sub-call caching coverage, wire-level
Anthropic proxy serialization, and multi-provider cache usage accounting.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from biomni.agent.a1 import A1
from biomni.identity import UserIdentity, bound_identity
from biomni.llm_resilience import (
    LLMUsageTracker,
    prepare_messages_for_cache,
    strip_cache_control,
    supports_prompt_caching,
)
from biomni.model.retriever import ToolRetriever
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage


def _count_breakpoints(messages: list[BaseMessage]) -> int:
    total = 0
    for msg in messages:
        if isinstance(msg.content, list):
            for block in msg.content:
                if isinstance(block, dict) and block.get("cache_control"):
                    total += 1
    return total


# --------------------------------------------------------------------------- #
# Provider / model detection (including Bedrock Claude 3.5+/4+ vs legacy 2/3.0)
# --------------------------------------------------------------------------- #


def test_supports_prompt_caching_bedrock_claude_versions_and_proxy(monkeypatch) -> None:
    assert supports_prompt_caching("Anthropic") is True
    assert supports_prompt_caching("Bedrock") is False
    assert supports_prompt_caching("Bedrock", model="amazon.titan-text-express") is False
    # Legacy Bedrock Claude models reject cache_control with ValidationException.
    assert supports_prompt_caching("Bedrock", model="anthropic.claude-v2") is False
    assert supports_prompt_caching("Bedrock", model="anthropic.claude-instant-v1") is False
    assert supports_prompt_caching("Bedrock", model="anthropic.claude-3-sonnet-20240229-v1:0") is False
    assert supports_prompt_caching("Bedrock", model="anthropic.claude-3-haiku-20240307-v1:0") is False
    assert supports_prompt_caching("Bedrock", model="anthropic.claude-3-opus-20240229-v1:0") is False
    # Claude 3.5+ / 3.7+ / 4+ on Bedrock support prompt caching.
    assert supports_prompt_caching("Bedrock", model="anthropic.claude-3-5-sonnet-20241022-v2:0") is True
    assert supports_prompt_caching("Bedrock", model="anthropic.claude-3-5-haiku-20241022-v1:0") is True
    assert supports_prompt_caching("Bedrock", model="us.anthropic.claude-3-7-sonnet-20250219-v1:0") is True
    assert supports_prompt_caching("Bedrock", model="us.anthropic.claude-sonnet-4-5-20250929-v1:0") is True
    assert supports_prompt_caching("Bedrock", model="anthropic.claude-opus-4-20250514-v1:0") is True

    assert supports_prompt_caching("OpenAI", model="gpt-4o") is False
    assert supports_prompt_caching("Gemini", model="gemini-2.5-pro") is False

    monkeypatch.setenv("BIOMNI_LLM_PROXY_URL", "https://proxy.example")
    monkeypatch.setenv("BIOMNI_LLM_PROXY_SCHEMA", "anthropic")
    assert supports_prompt_caching("LLMProxy", model="claude-sonnet-4-5") is True
    monkeypatch.setenv("BIOMNI_LLM_PROXY_SCHEMA", "openai")
    assert supports_prompt_caching("LLMProxy", model="claude-sonnet-4-5") is False


# --------------------------------------------------------------------------- #
# Rolling 2-breakpoint ReAct prompt caching across 10 turns & protocol guards
# --------------------------------------------------------------------------- #


def test_rolling_two_breakpoint_stability_across_10_react_turns() -> None:
    """Across a 10-turn ReAct run:
    - Turn 1 places BP1 on SystemMessage only (1 breakpoint).
    - Turns 2..10 place EXACTLY 2 breakpoints: BP1 on SystemMessage, BP2 on the
      latest conversation message.
    - Caller's original messages are never mutated.
    - Every earlier turn's content prefix stays byte-identical across turns.
    """
    sys_msg = SystemMessage(content="You are Biomni-AD. " * 200, id="sys-1", name="system")
    history: list[BaseMessage] = [HumanMessage(content="Analyze APOE4 microglia expression.")]

    previous_prepared: list[BaseMessage] | None = None
    for turn in range(1, 11):
        raw_messages = [sys_msg, *history]
        prepared = prepare_messages_for_cache(raw_messages, "Anthropic", model="claude-sonnet-4-5")

        # Input messages and SystemMessage are never mutated, and metadata is preserved.
        assert isinstance(sys_msg.content, str)
        assert all(isinstance(m.content, str) for m in history)
        assert prepared[0].id == "sys-1"
        assert prepared[0].name == "system"

        if turn == 1:
            assert _count_breakpoints(prepared) == 1
            assert prepared[1] is raw_messages[1]
        else:
            assert _count_breakpoints(prepared) == 2
            assert prepared[0].content[0]["cache_control"] == {"type": "ephemeral"}
            assert isinstance(prepared[-1].content, list)
            assert prepared[-1].content[-1]["cache_control"] == {"type": "ephemeral"}
            for mid in prepared[1:-1]:
                assert _count_breakpoints([mid]) == 0

        if previous_prepared is not None:
            assert prepared[0].content == previous_prepared[0].content
            prev_clean = strip_cache_control(previous_prepared[1:])
            curr_prefix_clean = strip_cache_control(prepared[1 : 1 + len(prev_clean)])
            assert len(curr_prefix_clean) == len(prev_clean)
            for old_m, new_m in zip(prev_clean, curr_prefix_clean, strict=True):
                old_txt = old_m.content[0]["text"] if isinstance(old_m.content, list) else old_m.content
                new_txt = new_m.content[0]["text"] if isinstance(new_m.content, list) else new_m.content
                assert old_txt == new_txt

        previous_prepared = prepared
        history.append(AIMessage(content=f"<execute>step_{turn}()</execute>"))
        history.append(HumanMessage(content=f"<observation>result {turn}</observation>"))


def test_tool_message_skipped_and_four_breakpoint_cap_enforced() -> None:
    """BP2 must skip ToolMessage (Anthropic rejects cache_control in tool_result.content)
    and never exceed Anthropic/Bedrock's 4-breakpoint limit when SystemMessage already has 4.
    """
    msgs_with_tool = [
        SystemMessage(content="System prompt"),
        HumanMessage(content="Call tool"),
        AIMessage(content="Calling tool"),
        ToolMessage(content="tool output text", tool_call_id="call_1"),
    ]
    out = prepare_messages_for_cache(msgs_with_tool, "Anthropic")
    assert _count_breakpoints(out) == 2
    # ToolMessage is untouched; BP2 lands on the preceding AIMessage instead.
    assert out[3] is msgs_with_tool[3]
    assert out[2].content[0]["cache_control"] == {"type": "ephemeral"}

    # 4 pre-existing breakpoints on SystemMessage must NOT become 5 breakpoints.
    four_bp_sys = SystemMessage(
        content=[{"type": "text", "text": f"part {i}", "cache_control": {"type": "ephemeral"}} for i in range(4)]
    )
    out_capped = prepare_messages_for_cache(
        [four_bp_sys, HumanMessage(content="u1"), AIMessage(content="a1"), HumanMessage(content="u2")],
        "Anthropic",
    )
    assert _count_breakpoints(out_capped) == 4
    # Existing SystemMessage dicts are copied (not aliased).
    assert out_capped[0].content[0] is not four_bp_sys.content[0]

    # Null cache_control entries are stripped cleanly.
    null_cc = SystemMessage(
        content=[
            {"type": "text", "text": "part 1", "cache_control": None},
            {"type": "text", "text": "part 2", "cache_control": {"type": "ephemeral"}},
        ]
    )
    out_clean = prepare_messages_for_cache([null_cc, HumanMessage(content="hi")], "Anthropic")
    assert "cache_control" not in out_clean[0].content[0]
    assert out_clean[0].content[1]["cache_control"] == {"type": "ephemeral"}


def test_rolling_breakpoint_strips_stale_markers_and_covers_a1_multimodal_observation() -> None:
    """Re-preparing already-annotated messages never exceeds 2 breakpoints, and
    A1._build_multimodal_observation emits a trailing text block so BP2 covers image tokens.
    """
    b64 = "data:image/png;base64,iVBORw0KGgo="
    agent = A1.__new__(A1)
    agent._llm_model_name = "claude-sonnet-4-5"
    agent._llm_source = "Anthropic"
    obs_msg = agent._build_multimodal_observation(
        "<observation>Attached 1 image</observation>",
        [{"label": "fig.png", "data_url": b64, "width": 600, "height": 400, "detail": "auto", "bytes": 64}],
    )
    assert isinstance(obs_msg.content, list)
    assert obs_msg.content[-1]["type"] == "text"

    stale_history = [
        SystemMessage(content="Big system prompt"),
        HumanMessage(content=[{"type": "text", "text": "turn 1", "cache_control": {"type": "ephemeral"}}]),
        AIMessage(content="<execute>view_images('a.png')</execute>"),
        obs_msg,
    ]

    out = prepare_messages_for_cache(stale_history, "Bedrock", model="anthropic.claude-3-5-sonnet-20241022-v2:0")
    assert _count_breakpoints(out) == 2
    assert "cache_control" not in out[1].content[0]
    assert stale_history[1].content[0]["cache_control"] == {"type": "ephemeral"}
    tail_blocks = out[-1].content
    # image_url block carries no cache_control; trailing text block after image carries BP2.
    assert not any("cache_control" in b for b in tail_blocks if isinstance(b, dict) and b.get("type") == "image_url")
    assert tail_blocks[-1]["type"] == "text"
    assert tail_blocks[-1]["cache_control"] == {"type": "ephemeral"}

    # Even when a caller supplies an image_url as the very last block, BP2 targets the last text block.
    img_last = [
        SystemMessage(content="Big system prompt"),
        HumanMessage(content="q"),
        AIMessage(content="a"),
        HumanMessage(
            content=[
                {"type": "text", "text": "<observation>ok</observation>"},
                {"type": "image_url", "image_url": {"url": b64}},
            ]
        ),
    ]
    out2 = prepare_messages_for_cache(img_last, "Anthropic")
    assert _count_breakpoints(out2) == 2
    assert out2[-1].content[0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in out2[-1].content[1]

    stripped = strip_cache_control(out)
    assert _count_breakpoints(stripped) == 0
    assert _count_breakpoints(out) == 2


def test_whitespace_only_messages_are_skipped_for_cache_breakpoints() -> None:
    msgs = [
        SystemMessage(content="Real prompt"),
        HumanMessage(content="first question"),
        AIMessage(content="   \n  "),
    ]
    out = prepare_messages_for_cache(msgs, "Anthropic")
    assert _count_breakpoints(out) == 2
    assert out[1].content[0]["cache_control"] == {"type": "ephemeral"}
    assert out[2].content == "   \n  "


# --------------------------------------------------------------------------- #
# Wire-level Anthropic proxy serialization test (real ChatAnthropicViaProxy)
# --------------------------------------------------------------------------- #


def test_wire_anthropic_proxy_sends_two_breakpoints_and_grip_headers(monkeypatch) -> None:
    pytest.importorskip("langchain_anthropic")
    from biomni.llm import get_llm

    recorded: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            recorded.append(
                {"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body}
            )
            reply = {
                "id": "msg_cache_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "cache_read_input_tokens": 900,
                    "cache_creation_input_tokens": 50,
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

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-direct-must-not-leak")
        monkeypatch.setenv("BIOMNI_LLM_PROXY_URL", f"http://127.0.0.1:{srv.server_address[1]}")
        monkeypatch.setenv("BIOMNI_LLM_PROXY_API_KEY", "proxy-cache-token")
        monkeypatch.setenv("BIOMNI_LLM_PROXY_SCHEMA", "anthropic")

        llm = get_llm("claude-sonnet-4-5", max_retries=0)
        msgs = prepare_messages_for_cache(
            [
                SystemMessage(content="System instructions " * 100),
                HumanMessage(content="Initial query"),
                AIMessage(content="<execute>print(1)</execute>"),
                HumanMessage(content="<observation>1</observation>"),
            ],
            "LLMProxy",
            model="claude-sonnet-4-5",
        )
        grip_user = UserIdentity(user_id="cache-user", workspace_id="cache-ws", source="headers")
        tracker = LLMUsageTracker()
        with bound_identity(grip_user):
            resp = llm.invoke(msgs)
        usage = tracker.record(resp)

        (req,) = recorded
        assert req["path"] == "/v1/messages"
        assert req["headers"]["authorization"] == "Bearer proxy-cache-token"
        assert req["headers"]["x-user-id"] == "cache-user"
        assert req["headers"]["x-workspace-id"] == "cache-ws"
        assert "must-not-leak" not in json.dumps(req["headers"])
        assert "x-api-key" not in req["headers"]
        # Wire JSON carries BP1 on system and BP2 on the last user message.
        assert req["body"]["system"][-1]["cache_control"] == {"type": "ephemeral"}
        assert req["body"]["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        # Real langchain-anthropic UsageMetadata normalizes total input = 50 + 900 + 50 = 1000 -> 90% hit ratio.
        assert usage.input_tokens == 1000
        assert usage.cache_read_tokens == 900
        assert tracker.cache_hit_ratio == pytest.approx(0.9)
    finally:
        srv.shutdown()
        srv.server_close()


# --------------------------------------------------------------------------- #
# Immutable SystemMessage mid-run & next-run _begin_run() enforcement
# --------------------------------------------------------------------------- #


def test_mid_run_network_limited_mode_keeps_system_prompt_immutable_and_applies_on_next_run() -> None:
    agent = A1.__new__(A1)
    agent.auto_network_limited_mode = True
    agent.network_limited_mode = False
    agent.network_limited_mode_trigger = None
    agent._network_limited_notice_sent = False
    original_system_prompt = "You are Biomni-AD.\nTool catalog: [100 tools]."
    agent.system_prompt = original_system_prompt

    # Mid-run trigger returns policy notice once for the observation HumanMessage
    # and NEVER mutates self.system_prompt.
    notice1 = agent._enable_network_limited_mode("ConnectionError: DNS lookup failed", mid_run=True)
    assert agent.network_limited_mode is True
    assert agent.system_prompt == original_system_prompt
    assert notice1 is not None and "NETWORK-LIMITED MODE IS ACTIVE" in notice1

    # Second error in same run does not repeat notice or overwrite original trigger.
    notice2 = agent._enable_network_limited_mode("Read timed out", mid_run=True)
    assert notice2 is None
    assert agent.system_prompt == original_system_prompt
    assert agent.network_limited_mode_trigger == "ConnectionError: DNS lookup failed"

    # Next run's _begin_run() embeds the policy into system_prompt BEFORE Turn 1
    # even when use_tool_retriever=False, and stays idempotent without duplication.
    agent._begin_run()
    assert agent.system_prompt.count("### NETWORK_LIMITED_MODE_START") == 1
    prompt_after_run2_begin = agent.system_prompt
    agent._begin_run()
    assert agent.system_prompt == prompt_after_run2_begin


def test_a1_execute_node_injects_network_limited_notice_into_observation_without_mutating_system_prompt(
    monkeypatch,
) -> None:
    """Exercise A1's real compiled execute node when code execution prints a network error."""
    from biomni.agent import a1

    agent = A1.__new__(A1)
    agent.llm = SimpleNamespace(invoke=lambda _m: AIMessage(content="<solution>done</solution>"))
    agent._llm_source = "Anthropic"
    agent._llm_model_name = "claude-sonnet-4-5"
    agent._llm_prompt_caching = True
    agent.usage_tracker = LLMUsageTracker()
    agent.timeout_seconds = 30
    agent.auto_network_limited_mode = True
    agent.network_limited_mode = False
    agent.network_limited_mode_trigger = None
    agent._network_limited_notice_sent = False
    agent.self_critic = False
    agent.module2api = {}
    agent.library_content_dict = {}
    agent.data_lake_dict = {}
    agent.data_lake_dir = "/tmp"
    agent.data_root_dir = "/tmp"
    agent.path = "/tmp"
    agent.know_how_loader = SimpleNamespace(documents={})
    agent._react_step = 0
    agent._run_started_monotonic = None
    agent._run_deadline = None

    monkeypatch.setattr(agent, "_get_data_lake_resources", lambda: [])
    monkeypatch.setattr(agent, "_clear_execution_plots", lambda: None)
    monkeypatch.setattr(agent, "_inject_custom_functions_to_repl", lambda: None)
    monkeypatch.setattr(
        a1, "run_with_timeout", lambda _fn, _args, timeout=30: "ConnectionError: name resolution failed"
    )

    agent.configure(self_critic=False)
    initial_system_prompt = agent.system_prompt

    # Invoke the compiled execute node directly on a state containing an <execute> turn.
    exec_node = agent.app.nodes["execute"]
    out_state = exec_node.invoke(
        {"messages": [AIMessage(content="<execute>fetch_remote()</execute>")], "next_step": "execute"}
    )
    assert agent.network_limited_mode is True
    assert agent.system_prompt == initial_system_prompt
    obs_msg = out_state["messages"][-1]
    assert isinstance(obs_msg, HumanMessage)
    assert "NETWORK-LIMITED MODE IS ACTIVE" in obs_msg.content


# --------------------------------------------------------------------------- #
# Sub-call caching: ToolRetriever, chainlit_ui/planning.py, database._query_llm_for_api
# --------------------------------------------------------------------------- #


def test_tool_retriever_splits_static_catalog_and_handles_bedrock_and_openai_clients() -> None:
    seen_calls: list[list[BaseMessage]] = []

    class _RecorderLLM:
        model = "claude-sonnet-4-5"

        def invoke(self, messages):
            seen_calls.append(messages)
            return SimpleNamespace(
                content="TOOLS: [0]\nDATA_LAKE: [0]\nLIBRARIES: [0]",
                usage_metadata={"input_tokens": 50, "output_tokens": 10, "input_token_details": {"cache_read": 40}},
                response_metadata={},
            )

    resources = {
        "tools": [{"name": "query_pathway_db", "description": "Query Reactome and WikiPathways"}],
        "data_lake": ["ad_gwas.tsv"],
        "libraries": ["scanpy"],
    }
    retriever = ToolRetriever()
    tracker = LLMUsageTracker()

    retriever.prompt_based_retrieval(
        "What pathways involve TREM2?",
        resources,
        llm=_RecorderLLM(),
        source="Anthropic",
        model="claude-sonnet-4-5",
        enable_prompt_caching=True,
        usage_tracker=tracker,
    )
    retriever.prompt_based_retrieval(
        "What pathways involve APOE4?",
        resources,
        llm=_RecorderLLM(),
        source="Anthropic",
        model="claude-sonnet-4-5",
        enable_prompt_caching=True,
        usage_tracker=tracker,
    )

    assert len(seen_calls) == 2
    assert tracker.calls == 2
    assert tracker.total.cache_read_tokens == 80
    assert tracker.cache_hit_ratio == pytest.approx(0.8)

    for call, expected_query in zip(seen_calls, ("TREM2", "APOE4"), strict=True):
        assert len(call) == 2
        assert isinstance(call[0], SystemMessage)
        assert isinstance(call[1], HumanMessage)
        assert call[0].content[0]["cache_control"] == {"type": "ephemeral"}
        assert "query_pathway_db" in call[0].content[0]["text"]
        assert "USER QUERY:" not in call[0].content[0]["text"]
        assert expected_query in call[1].content

    assert seen_calls[0][0].content == seen_calls[1][0].content

    # ChatBedrock-like model exposing only `model_id` still enables caching for Claude 3.5+.
    bedrock_calls: list[list[BaseMessage]] = []

    class _FakeChatBedrock:
        model_id = "anthropic.claude-3-5-sonnet-20241022-v2:0"

        def invoke(self, messages):
            bedrock_calls.append(messages)
            return SimpleNamespace(content="TOOLS: []\nDATA_LAKE: []\nLIBRARIES: []")

    ToolRetriever().prompt_based_retrieval("bedrock query", resources, llm=_FakeChatBedrock())
    assert _count_breakpoints(bedrock_calls[0]) == 1

    # Direct ChatOpenAI-like client serving a claude-* alias must NOT receive Anthropic cache_control.
    openai_calls: list[list[BaseMessage]] = []

    class _FakeChatOpenAI:
        model = "claude-sonnet-4-5"

        def invoke(self, messages):
            openai_calls.append(messages)
            return SimpleNamespace(content="TOOLS: []\nDATA_LAKE: []\nLIBRARIES: []")

    ToolRetriever().prompt_based_retrieval("openai alias query", resources, llm=_FakeChatOpenAI())
    assert _count_breakpoints(openai_calls[0]) == 0


def test_planning_revisions_keep_system_message_immutable_propagate_revisions_and_guard_empty(monkeypatch) -> None:
    """interactive_planning must:
    - Keep SystemMessage byte-identical across revision rounds (BP1 cache hit).
    - Guard empty plan_text so Anthropic never gets an empty assistant turn.
    - Return the approved prompt INCLUDING user revisions so execution receives them.
    """
    had_chainlit = "chainlit" in sys.modules
    if not had_chainlit:
        cl_stub = types.ModuleType("chainlit")
        for attr in ("Step", "AskActionMessage", "AskUserMessage", "Action"):
            setattr(cl_stub, attr, lambda *a, **k: None)
        sys.modules["chainlit"] = cl_stub
        sys.modules.pop("chainlit_ui.planning", None)

    try:
        planning = importlib.import_module("chainlit_ui.planning")

        class _FakeStep:
            def __init__(self, **_kwargs):
                self.output = None

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        actions_queue = iter([{"payload": {"value": "revise"}}, {"payload": {"value": "approve"}}])

        class _FakeAskAction:
            def __init__(self, **_kwargs):
                pass

            async def send(self):
                return next(actions_queue)

        class _FakeAskUser:
            def __init__(self, **_kwargs):
                pass

            async def send(self):
                return {"output": "Focus on microglial TREM2 clusters only."}

        monkeypatch.setattr(
            planning,
            "cl",
            types.SimpleNamespace(
                Step=_FakeStep,
                AskActionMessage=_FakeAskAction,
                AskUserMessage=_FakeAskUser,
                Action=lambda **kw: kw,
            ),
        )

        captured_calls: list[list[BaseMessage]] = []
        replies = iter(["   ", "1. Revised TREM2 microglia plan", "You have cohort_a.h5ad."])

        class _FakeLLM:
            def invoke(self, messages):
                captured_calls.append(messages)
                return SimpleNamespace(
                    content=next(replies),
                    usage_metadata={
                        "input_tokens": 100,
                        "output_tokens": 25,
                        "input_token_details": {"cache_read": 80},
                    },
                    response_metadata={},
                )

        agent = A1.__new__(A1)
        agent.llm = _FakeLLM()
        agent._llm_source = "Anthropic"
        agent._llm_model_name = "claude-sonnet-4-5"
        agent._llm_prompt_caching = True
        agent.usage_tracker = LLMUsageTracker()
        agent.user_data_inventory = "cohort_a.h5ad\ncohort_b.h5ad"
        agent.data_root_dir = "/workspace"
        agent._react_step = 0

        approved = asyncio.run(planning.interactive_planning(agent, "Analyze AD microglia", agent_type="ad1"))
        assert approved is not None
        assert "Analyze AD microglia" in approved
        assert "Focus on microglial TREM2 clusters only." in approved
        assert len(captured_calls) == 2
        assert agent.usage_tracker.calls == 2
        assert agent.usage_tracker.total.cache_read_tokens == 160

        r1, r2 = captured_calls
        assert len(r1) == 2
        assert len(r2) == 4
        assert r1[0].content == r2[0].content  # Byte-identical SystemMessage!
        assert _count_breakpoints(r1) == 1
        assert _count_breakpoints(r2) == 2
        # Empty round-1 plan was replaced with a non-empty placeholder to avoid HTTP 400.
        assert isinstance(r2[2], AIMessage) and r2[2].content.strip() != ""
        assert "TREM2 clusters only" not in r2[0].content[0]["text"]
        assert "TREM2 clusters only" in r2[3].content[0]["text"]

        # quick_answer also flows through _invoke_llm with caching + usage tracking.
        monkeypatch.delenv("BIOMNI_ALWAYS_PLAN", raising=False)
        ans = asyncio.run(planning.quick_answer(agent, "Which files do I have?"))
        assert ans == "You have cohort_a.h5ad."
        assert agent.usage_tracker.calls == 3
        assert _count_breakpoints(captured_calls[2]) == 1
    finally:
        if not had_chainlit:
            sys.modules.pop("chainlit", None)
            sys.modules.pop("chainlit_ui.planning", None)


def test_database_query_llm_for_api_applies_prompt_caching_without_biopython(monkeypatch) -> None:
    """database.py must import without Bio/biopython and apply BP1 caching on _query_llm_for_api."""
    from biomni.config import default_config
    from biomni.tool import database

    captured: list[list[BaseMessage]] = []

    class _FakeLLM:
        def invoke(self, messages):
            captured.append(messages)
            return SimpleNamespace(content='{"endpoint": "/test", "params": {"q": "APOE"}}')

    monkeypatch.setattr(default_config, "llm", "claude-sonnet-4-5")
    # Also verify empty-string config.source falls through to model autodetection cleanly.
    monkeypatch.setattr(default_config, "source", "")
    monkeypatch.setattr(default_config, "enable_prompt_caching", True)
    monkeypatch.delenv("BIOMNI_LLM_PROXY_URL", raising=False)
    monkeypatch.setattr(database, "get_llm", lambda **_kw: _FakeLLM())

    out = database._query_llm_for_api(
        prompt="Find APOE",
        schema={"endpoints": [{"path": "/test", "params": ["q"]}]},
        system_template="API schema:\n{schema}\nReturn JSON.",
    )
    assert out["success"] is True
    assert out["data"] == {"endpoint": "/test", "params": {"q": "APOE"}}
    assert len(captured) == 1
    assert _count_breakpoints(captured[0]) == 1
    assert captured[0][0].content[0]["cache_control"] == {"type": "ephemeral"}


# --------------------------------------------------------------------------- #
# Multi-provider normalized cache usage & cache_hit_ratio accounting
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "response,expected_counts,expected_ratio",
    [
        # 1. OpenAI Chat Completions raw shape (prompt_tokens already includes cached_tokens)
        (
            SimpleNamespace(
                usage_metadata=None,
                response_metadata={
                    "token_usage": {
                        "prompt_tokens": 1200,
                        "completion_tokens": 150,
                        "prompt_tokens_details": {"cached_tokens": 1024},
                    }
                },
            ),
            (1200, 150, 1024, 0),
            1024 / 1200,
        ),
        # 2. OpenAI Responses API raw shape (input_tokens already includes cached_tokens)
        (
            SimpleNamespace(
                usage_metadata=None,
                response_metadata={
                    "usage": {
                        "input_tokens": 2000,
                        "output_tokens": 300,
                        "input_tokens_details": {"cached_tokens": 1500},
                    }
                },
            ),
            (2000, 300, 1500, 0),
            0.75,
        ),
        # 3. Gemini raw shape (prompt_token_count already includes cached_content_token_count)
        (
            SimpleNamespace(
                usage_metadata=None,
                response_metadata={
                    "usage_metadata": {
                        "prompt_token_count": 3000,
                        "candidates_token_count": 400,
                        "cached_content_token_count": 2400,
                    }
                },
            ),
            (3000, 400, 2400, 0),
            0.8,
        ),
        # 4. Bedrock Converse raw shape (inputTokens excludes cacheRead/Write -> folded to 1600 total)
        (
            SimpleNamespace(
                usage_metadata=None,
                response_metadata={
                    "usage": {
                        "inputTokens": 800,
                        "outputTokens": 120,
                        "cacheReadInputTokens": 600,
                        "cacheWriteInputTokens": 200,
                    }
                },
            ),
            (1600, 120, 600, 200),
            600 / 1600,
        ),
        # 5. LangChain >= 0.3 Anthropic tiered cache_creation (ephemeral_5m + ephemeral_1h)
        (
            SimpleNamespace(
                usage_metadata={
                    "input_tokens": 1000,
                    "output_tokens": 90,
                    "input_token_details": {
                        "cache_read": 750,
                        "ephemeral_5m_input_tokens": 100,
                        "ephemeral_1h_input_tokens": 50,
                    },
                },
                response_metadata={},
            ),
            (1000, 90, 750, 150),
            0.75,
        ),
        # 6. LangChain usage_metadata supplemented from OpenAI response_metadata
        (
            SimpleNamespace(
                usage_metadata={"input_tokens": 1000, "output_tokens": 90},
                response_metadata={
                    "token_usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 90,
                        "prompt_tokens_details": {"cached_tokens": 700},
                    }
                },
            ),
            (1000, 90, 700, 0),
            0.7,
        ),
        # 7. Raw Anthropic response_metadata.usage with tiered cache_creation dict (no usage_metadata)
        (
            SimpleNamespace(
                usage_metadata=None,
                response_metadata={
                    "usage": {
                        "input_tokens": 200,
                        "output_tokens": 80,
                        "cache_read_input_tokens": 600,
                        "cache_creation": {
                            "ephemeral_5m_input_tokens": 150,
                            "ephemeral_1h_input_tokens": 50,
                        },
                    }
                },
            ),
            (1000, 80, 600, 200),
            0.6,
        ),
    ],
)
def test_extract_usage_and_cache_hit_ratio_across_all_providers(response, expected_counts, expected_ratio) -> None:
    tracker = LLMUsageTracker()
    usage = tracker.record(response)
    assert (
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_read_tokens,
        usage.cache_creation_tokens,
    ) == expected_counts
    assert tracker.cache_hit_ratio == pytest.approx(expected_ratio)
