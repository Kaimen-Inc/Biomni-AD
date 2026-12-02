"""Tests for biomni.tool.availability - tools a deployment must not advertise.

``advanced_web_search_claude`` calls Anthropic directly. Behind the platform's
LLM proxy that would go around the per-user metering the platform requires, so
there it is neither offered to the agent nor callable.
"""

from __future__ import annotations

import pytest
from biomni.tool import availability
from biomni.tool.availability import CLAUDE_WEB_SEARCH, WEB_SEARCH


@pytest.fixture(autouse=True)
def _direct_claude(monkeypatch):
    """A deployment where the Claude web search works, unless a test says otherwise."""
    from biomni.config import default_config

    for name in (
        "BIOMNI_LLM_PROXY_URL",
        "BIOMNI_LLM_PROXY_SCHEMA",
        "BIOMNI_LLM_PROXY_API_KEY",
        "PROTOCOLS_IO_ACCESS_TOKEN",
        "BIOMNI_PROTOCOLS_IO_ACCESS_TOKEN",
        "SYNAPSE_AUTH_TOKEN",
        "BIOMNI_WEB_SEARCH_PROVIDER",
        "TAVILY_API_KEY",
        "BRAVE_API_KEY",
        "EXA_API_KEY",
        "SERPER_API_KEY",
        "SEARXNG_URL",
        "BIOMNI_SEARXNG_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setattr(default_config, "llm", "claude-sonnet-4-5")
    monkeypatch.setattr(default_config, "protocols_io_access_token", None, raising=False)


def test_available_with_a_claude_model_and_a_key():
    assert availability.claude_web_search_problem() is None
    assert CLAUDE_WEB_SEARCH not in availability.unavailable_tools()


def test_all_tool_requirements_reference_real_described_tools():
    import importlib
    import pathlib

    desc_dir = pathlib.Path(availability.__file__).resolve().parent / "tool_description"
    described = set()
    for path in desc_dir.glob("*.py"):
        if path.name.startswith("_"):
            continue
        mod = importlib.import_module(f"biomni.tool.tool_description.{path.stem}")
        described.update(spec["name"] for spec in getattr(mod, "description", []))

    unknown = set(availability.TOOL_REQUIREMENTS) - described
    assert not unknown, f"TOOL_REQUIREMENTS contains unknown tool names: {sorted(unknown)}"


def test_tool_requirements_hide_missing_packages_and_respect_advertise_all(monkeypatch):
    monkeypatch.delenv("BIOMNI_ADVERTISE_ALL_LIBRARIES", raising=False)
    monkeypatch.delenv("PROTOCOLS_IO_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("BIOMNI_PROTOCOLS_IO_ACCESS_TOKEN", raising=False)
    monkeypatch.setattr(availability, "is_available", lambda pkg: pkg not in {"SimpleITK", "torch", "nnunet"})

    problems = availability.unavailable_tools()
    assert "create_registration_visualization" in problems
    assert "SimpleITK" in problems["create_registration_visualization"]
    assert "segment_with_nn_unet" in problems
    assert "search_protocols" in problems

    names = _catalogue_names()
    assert "create_registration_visualization" not in names
    assert "segment_with_nn_unet" not in names
    assert "search_protocols" not in names

    # BIOMNI_ADVERTISE_ALL_LIBRARIES=true relaxes package checks only;
    # credential and proxy gates must still hold.
    monkeypatch.setenv("BIOMNI_ADVERTISE_ALL_LIBRARIES", "true")
    monkeypatch.setenv("BIOMNI_LLM_PROXY_URL", "https://proxy.example/v1")
    relaxed_problems = availability.unavailable_tools()
    assert "create_registration_visualization" not in relaxed_problems
    assert "segment_with_nn_unet" not in relaxed_problems
    assert "search_protocols" in relaxed_problems
    assert CLAUDE_WEB_SEARCH in relaxed_problems

    relaxed_names = _catalogue_names()
    assert "create_registration_visualization" in relaxed_names
    assert "search_protocols" not in relaxed_names
    assert CLAUDE_WEB_SEARCH not in relaxed_names


def test_protocols_io_tools_require_token_or_config(monkeypatch):
    from biomni.config import default_config

    monkeypatch.delenv("PROTOCOLS_IO_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("BIOMNI_PROTOCOLS_IO_ACCESS_TOKEN", raising=False)
    monkeypatch.setattr(default_config, "protocols_io_access_token", None, raising=False)

    assert availability.tool_requirement_problem("search_protocols") is not None
    assert availability.tool_requirement_problem("get_protocol_details") is not None

    monkeypatch.setenv("PROTOCOLS_IO_ACCESS_TOKEN", "tok-test-123")
    assert availability.tool_requirement_problem("search_protocols") is None
    assert availability.tool_requirement_problem("get_protocol_details") is None

    monkeypatch.delenv("PROTOCOLS_IO_ACCESS_TOKEN", raising=False)
    monkeypatch.setattr(default_config, "protocols_io_access_token", "cfg-tok-456", raising=False)
    assert availability.tool_requirement_problem("search_protocols") is None

    # Whitespace-only credentials must not count as configured.
    monkeypatch.setattr(default_config, "protocols_io_access_token", "   ", raising=False)
    monkeypatch.setenv("PROTOCOLS_IO_ACCESS_TOKEN", "  \t ")
    assert availability.tool_requirement_problem("search_protocols") is not None

    # Whitespace-only primary env var must fall back to secondary token in both availability and protocols.py.
    from biomni.tool import protocols

    monkeypatch.setenv("BIOMNI_PROTOCOLS_IO_ACCESS_TOKEN", "  fallback-tok-789  ")
    assert availability.tool_requirement_problem("search_protocols") is None
    assert protocols._access_token() == "fallback-tok-789"


def test_availability_respects_env_probe_monkeypatch_and_docker_executable_only(monkeypatch):
    from biomni import env_probe, utils

    monkeypatch.delenv("BIOMNI_ADVERTISE_ALL_LIBRARIES", raising=False)
    monkeypatch.setattr(env_probe, "is_available", lambda pkg: pkg != "FlowCytometryTools")
    assert availability.tool_requirement_problem("analyze_flow_cytometry_immunophenotyping") is not None
    assert availability.tool_requirement_problem("analyze_cell_senescence_and_apoptosis") is not None
    assert availability.tool_requirement_problem("analyze_cytokine_production_in_cd4_tcells") is not None

    # Even if Python package "docker" appears available, run_diffdock_with_smiles requires the docker CLI executable.
    monkeypatch.setattr(env_probe, "is_available", lambda _pkg: True)
    monkeypatch.setattr(env_probe, "_has_executable", lambda cmd: cmd != "docker")
    assert availability.tool_requirement_problem("run_diffdock_with_smiles") is not None

    monkeypatch.setattr(env_probe, "_has_executable", lambda cmd: cmd == "docker")
    assert availability.tool_requirement_problem("run_diffdock_with_smiles") is None

    # textify_api_dict omits categories whose tools were all filtered out.
    rendered = utils.textify_api_dict(
        {
            "biomni.tool.bioimaging": [],
            "biomni.tool.database": [{"name": "query_uniprot", "description": "Query UniProt"}],
        }
    )
    assert "biomni.tool.bioimaging" not in rendered
    assert "biomni.tool.database" in rendered


def test_unavailable_tools_deduplicates_package_probes(monkeypatch):
    monkeypatch.delenv("BIOMNI_ADVERTISE_ALL_LIBRARIES", raising=False)
    probed: list[str] = []

    def counting_probe(pkg: str) -> bool:
        probed.append(pkg)
        return False

    monkeypatch.setattr(availability, "is_available", counting_probe)
    availability.unavailable_tools()
    # SimpleITK and torch are required by many tools, yet each must only be probed once per call.
    assert probed.count("SimpleITK") == 1
    assert probed.count("torch") == 1
    assert probed.count("nibabel") == 1


@pytest.mark.parametrize("schema", [None, "anthropic", "not-a-schema"])
def test_withheld_behind_the_llm_proxy_even_with_a_key(monkeypatch, schema):
    monkeypatch.setenv("BIOMNI_LLM_PROXY_URL", "https://proxy.example/v1")
    if schema:
        monkeypatch.setenv("BIOMNI_LLM_PROXY_SCHEMA", schema)
    problem = availability.unavailable_tools()[CLAUDE_WEB_SEARCH]
    assert "LLM proxy" in problem and "query_academic_papers()" in problem

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
    problem_with_web = availability.unavailable_tools()[CLAUDE_WEB_SEARCH]
    assert "search_web()" in problem_with_web


def test_search_web_hidden_when_unconfigured_and_enabled_by_provider_key(monkeypatch):
    # Policy D2: unconfigured search_web is withheld even when BIOMNI_ADVERTISE_ALL_LIBRARIES=true.
    monkeypatch.setenv("BIOMNI_ADVERTISE_ALL_LIBRARIES", "true")
    assert availability.search_web_problem() is not None
    assert WEB_SEARCH in availability.unavailable_tools()
    assert WEB_SEARCH not in _catalogue_names()

    # Whitespace key must not count as configured.
    monkeypatch.setenv("TAVILY_API_KEY", "   ")
    assert availability.search_web_problem() is not None

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-valid-key")
    assert availability.search_web_problem() is None
    assert WEB_SEARCH not in availability.unavailable_tools()
    assert WEB_SEARCH in _catalogue_names()

    # Pinning an unconfigured provider hides search_web even if another key exists.
    monkeypatch.setenv("BIOMNI_WEB_SEARCH_PROVIDER", "brave")
    assert "BRAVE_API_KEY" in (availability.search_web_problem() or "")

    # Self-hosted SearXNG requires a valid, safe http:// or https:// base URL.
    monkeypatch.setenv("BIOMNI_WEB_SEARCH_PROVIDER", "searxng")
    for bad_url in (
        "not-a-url",
        "https://",
        "https:///foo",
        "http://   ",
        "https://user:pass@searx.internal",
        "http://169.254.169.254/latest/meta-data",
        "http://2852039166",
        "http://0xa9fea9fe",
        "http://[::1",
        "http://metadata.google.internal",
        "http://[fd00:ec2::254]",
        "https://searx.internal/?q=x",
    ):
        monkeypatch.setenv("SEARXNG_URL", bad_url)
        assert availability.search_web_problem() is not None, f"expected {bad_url!r} to be rejected"

    monkeypatch.setenv("SEARXNG_URL", "https://search.internal/search/")
    assert availability.search_web_problem() is None
    backend, base_url, err = availability.resolve_web_search_backend()
    assert (backend, base_url, err) == ("searxng", "https://search.internal", None)

    # Inside scrubbed_environ(), search_web_problem() still sees real keys and ignores tampered SEARXNG_URL.
    from biomni import credentials

    monkeypatch.delenv("BIOMNI_WEB_SEARCH_PROVIDER", raising=False)
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-scrub-test")
    with credentials.scrubbed_environ():
        assert availability.search_web_problem() is None


def test_withheld_without_a_claude_model(monkeypatch):
    from biomni.config import default_config

    monkeypatch.setattr(default_config, "llm", "gpt-4.1")
    assert "needs a Claude model" in availability.claude_web_search_problem()


def test_withheld_without_an_anthropic_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert "ANTHROPIC_API_KEY" in availability.claude_web_search_problem()


def _catalogue_names() -> set[str]:
    from biomni.utils import read_module2api

    return {api["name"] for apis in read_module2api().values() for api in apis}


def test_the_catalogue_leaves_out_what_cannot_run(monkeypatch):
    assert CLAUDE_WEB_SEARCH in _catalogue_names()
    monkeypatch.setenv("BIOMNI_LLM_PROXY_URL", "https://proxy.example/v1")
    names = _catalogue_names()
    assert CLAUDE_WEB_SEARCH not in names
    # Only unavailable tools are left out: the license-clean scholarly tools are still offered.
    assert {"query_academic_papers", "query_pubmed", "query_arxiv", "query_pathway_db"} <= names
    assert "query_kegg" not in names
    assert "search_google" not in names
    assert "query_scholar" not in names


def test_the_tool_refuses_behind_the_proxy_without_calling_anthropic(monkeypatch):
    literature = pytest.importorskip("biomni.tool.literature")
    anthropic = pytest.importorskip("anthropic")

    def no_client(*_args, **_kwargs):
        raise AssertionError("a direct Anthropic client must not be created behind the proxy")

    monkeypatch.setattr(anthropic, "Anthropic", no_client)
    monkeypatch.setenv("BIOMNI_LLM_PROXY_URL", "https://proxy.example/v1")
    with pytest.raises(RuntimeError, match="LLM proxy"):
        literature.advanced_web_search_claude("amyloid PET tracers")


def test_the_tool_sends_only_the_anthropic_key(monkeypatch):
    """Never the custom-endpoint key: that would hand one provider's credential to another."""
    literature = pytest.importorskip("biomni.tool.literature")
    anthropic = pytest.importorskip("anthropic")
    from biomni.config import default_config

    monkeypatch.setattr(default_config, "api_key", "custom-endpoint-key")
    created = {}

    class _Client:
        def __init__(self, api_key=None, **_kwargs):
            created["api_key"] = api_key
            self.messages = self

        def create(self, **_kwargs):
            raise RuntimeError("stop here")

    monkeypatch.setattr(anthropic, "Anthropic", _Client)
    monkeypatch.setattr(literature.time, "sleep", lambda _s: None)
    literature.advanced_web_search_claude("amyloid PET tracers", max_retries=1)
    assert created["api_key"] == "sk-ant-test"
