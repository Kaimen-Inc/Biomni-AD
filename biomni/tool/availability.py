"""Tools that some deployments cannot run, and why.

Most tools need nothing beyond a Python package, and a deployment missing one
simply fails the import. A few need optional packages, external binaries,
credentials, or a direct outbound provider route that not every deployment
allows, and advertising those to the agent is worse than useless: the system
prompt tells it to prefer built-in tools, so every advertised tool that cannot
run becomes a failed step the user watches.

Import-light (no tool implementations, no LangChain), because the tool
catalogue is filtered through it on every agent build.
"""

from __future__ import annotations

import functools
import ipaddress
import socket
import urllib.parse
from dataclasses import dataclass

from biomni import credentials, env_probe
from biomni.env_probe import advertise_all, is_available
from biomni.llm_proxy import llm_proxy_settings

CLAUDE_WEB_SEARCH = "advanced_web_search_claude"
WEB_SEARCH = "search_web"
WEB_SEARCH_PROVIDERS: tuple[str, ...] = ("tavily", "brave", "exa", "serper", "searxng")

_WEB_SEARCH_KEY_BY_PROVIDER: dict[str, str] = {
    "tavily": "TAVILY_API_KEY",
    "brave": "BRAVE_API_KEY",
    "exa": "EXA_API_KEY",
    "serper": "SERPER_API_KEY",
}

_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
        "instance-data.ec2.internal",
    }
)
_AWS_IMDS_IPV6 = ipaddress.ip_address("fd00:ec2::254")


def validate_searxng_url(raw_url: str) -> tuple[str | None, str | None]:
    """Validate and normalize a self-hosted SearXNG base URL.

    Returns ``(normalized_base_url, error_message)``. Rejects non-HTTP(S)
    schemes, malformed hosts/ports, embedded userinfo credentials, query
    strings, fragments, and cloud metadata / link-local hosts (SSRF defense).
    """
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return None, "SEARXNG_URL is not configured"
    if any(ch.isspace() for ch in cleaned):
        return None, "SEARXNG_URL must not contain whitespace"

    try:
        parsed = urllib.parse.urlparse(cleaned)
    except ValueError:
        return None, "SEARXNG_URL is not a valid URL"
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return None, "SEARXNG_URL must start with http:// or https://"
    if parsed.username is not None or parsed.password is not None:
        return None, "SEARXNG_URL must not embed credentials in the URL; use SEARXNG_API_KEY instead"
    if parsed.query or parsed.fragment:
        return None, "SEARXNG_URL must be a base URL without query parameters or fragments"

    try:
        port = parsed.port
    except ValueError:
        return None, "SEARXNG_URL contains an invalid port"

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return None, "SEARXNG_URL must include a valid hostname"

    if hostname in _BLOCKED_METADATA_HOSTS:
        return None, "SEARXNG_URL points to a blocked cloud metadata hostname"

    ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        try:
            packed = socket.inet_aton(hostname)
        except OSError:
            packed = None
        if packed is not None:
            ip = ipaddress.IPv4Address(packed)

    if ip is not None:
        if ip.is_link_local or ip.is_unspecified or ip.is_multicast or ip == _AWS_IMDS_IPV6:
            return None, "SEARXNG_URL points to a blocked link-local or metadata IP address"
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            mapped = ip.ipv4_mapped
            if mapped.is_link_local or mapped.is_unspecified or mapped.is_multicast:
                return None, "SEARXNG_URL points to a blocked link-local or metadata IP address"

    path = (parsed.path or "").rstrip("/")
    if path.lower().endswith("/search"):
        path = path[: -len("/search")].rstrip("/")

    host_netloc = f"[{hostname}]" if ip is not None and isinstance(ip, ipaddress.IPv6Address) else hostname
    if port is not None:
        host_netloc = f"{host_netloc}:{port}"
    normalized = f"{scheme}://{host_netloc}{path}"
    return normalized, None


def resolve_web_search_backend(provider: str | None = None) -> tuple[str | None, str | None, str | None]:
    """Resolve ``(provider_name, api_key_or_base_url, error_message)`` for ``search_web``.

    Shared by :mod:`biomni.tool.availability` and :mod:`biomni.tool.literature`
    so availability gating and runtime dispatch cannot drift. All env vars
    (including tamper-protected ``SEARXNG_URL`` / ``BIOMNI_WEB_SEARCH_PROVIDER``)
    are read through :func:`biomni.credentials.getenv`.
    """
    requested_raw = provider if provider is not None else credentials.getenv("BIOMNI_WEB_SEARCH_PROVIDER")
    requested = (requested_raw or "").strip().lower() if isinstance(requested_raw, str) else ""
    if provider is not None and not isinstance(provider, str):
        return None, None, "web search provider must be a string"
    if requested and requested not in WEB_SEARCH_PROVIDERS:
        return (
            None,
            None,
            f"unsupported web search provider '{requested}' (expected one of {', '.join(WEB_SEARCH_PROVIDERS)})",
        )

    candidates = (requested,) if requested else WEB_SEARCH_PROVIDERS
    searx_err: str | None = None
    for name in candidates:
        if name == "searxng":
            raw_url = (credentials.getenv("SEARXNG_URL") or "").strip() or (
                credentials.getenv("BIOMNI_SEARXNG_URL") or ""
            ).strip()
            if raw_url:
                normalized, url_err = validate_searxng_url(raw_url)
                if url_err is None and normalized is not None:
                    return "searxng", normalized, None
                searx_err = url_err
        else:
            env_name = _WEB_SEARCH_KEY_BY_PROVIDER[name]
            key = (credentials.getenv(env_name) or "").strip()
            if key:
                return name, key, None

    if requested == "searxng":
        return None, None, searx_err or "web search provider 'searxng' requires SEARXNG_URL, which is not configured"
    if requested:
        env_name = _WEB_SEARCH_KEY_BY_PROVIDER[requested]
        return None, None, f"web search provider '{requested}' requires {env_name}, which is not configured"
    if searx_err:
        return None, None, searx_err
    return (
        None,
        None,
        "no web search provider is configured (set TAVILY_API_KEY, BRAVE_API_KEY, EXA_API_KEY, "
        "SERPER_API_KEY, or SEARXNG_URL)",
    )


_ORIG_IS_AVAILABLE = env_probe.is_available
_ORIG_HAS_DISTRIBUTION = env_probe._has_distribution
_ORIG_HAS_MODULE = env_probe._has_module
_ORIG_HAS_EXECUTABLE = env_probe._has_executable


@functools.lru_cache(maxsize=256)
def _cached_default_probe(pkg: str) -> bool:
    return env_probe.is_available(pkg)


@functools.lru_cache(maxsize=64)
def _cached_default_executable(cmd: str) -> bool:
    return env_probe._has_executable(cmd)


def clear_probe_cache() -> None:
    """Clear cached package/executable availability probes (useful in tests)."""
    _cached_default_probe.cache_clear()
    _cached_default_executable.cache_clear()


def _package_is_available(pkg: str, cache: dict[str, bool] | None = None) -> bool:
    if cache is not None and pkg in cache:
        return cache[pkg]
    if is_available is not _ORIG_IS_AVAILABLE:
        available = is_available(pkg)
    elif (
        env_probe.is_available is not _ORIG_IS_AVAILABLE
        or env_probe._has_distribution is not _ORIG_HAS_DISTRIBUTION
        or env_probe._has_module is not _ORIG_HAS_MODULE
        or env_probe._has_executable is not _ORIG_HAS_EXECUTABLE
    ):
        available = env_probe.is_available(pkg)
    else:
        available = _cached_default_probe(pkg)
    if cache is not None:
        cache[pkg] = available
    return available


def _executable_is_available(cmd: str, cache: dict[str, bool] | None = None) -> bool:
    cache_key = f"exe:{cmd}"
    if cache is not None and cache_key in cache:
        return cache[cache_key]
    if is_available is not _ORIG_IS_AVAILABLE:
        available = is_available(cmd)
    elif env_probe._has_executable is not _ORIG_HAS_EXECUTABLE:
        available = env_probe._has_executable(cmd)
    else:
        available = _cached_default_executable(cmd)
    if cache is not None:
        cache[cache_key] = available
    return available


@dataclass(frozen=True)
class ToolRequirement:
    """Runtime dependencies that must be satisfied before advertising a tool."""

    packages: tuple[str, ...] = ()
    executables: tuple[str, ...] = ()
    env_any: tuple[str, ...] = ()
    config_attr: str | None = None


# Declarative dependency map for tools whose optional libraries, CLI binaries,
# or credentials are not guaranteed in every deployment (for example, the CPU-
# only AD Workbench container drops torch, DeepPurpose, SimpleITK, nibabel,
# cellpose, transformers, and docking CLIs). Package/binary checks respect
# ``BIOMNI_ADVERTISE_ALL_LIBRARIES=true`` just like ``biomni.env_probe``;
# credential and LLM-proxy gates always apply.
TOOL_REQUIREMENTS: dict[str, ToolRequirement] = {
    # bioimaging (medical imaging / nnUNet / SimpleITK)
    "split_modalities": ToolRequirement(packages=("nibabel",)),
    "prepare_input_for_nnunet": ToolRequirement(packages=("nibabel",)),
    "segment_with_nn_unet": ToolRequirement(packages=("nibabel", "torch", "nnunet")),
    "create_segmentation_visualization": ToolRequirement(packages=("nilearn",)),
    "quick_rigid_registration": ToolRequirement(packages=("SimpleITK",)),
    "quick_affine_registration": ToolRequirement(packages=("SimpleITK",)),
    "quick_deformable_registration": ToolRequirement(packages=("SimpleITK",)),
    "batch_register_images": ToolRequirement(packages=("SimpleITK",)),
    "calculate_similarity_metrics": ToolRequirement(packages=("SimpleITK",)),
    "create_registration_visualization": ToolRequirement(packages=("SimpleITK",)),
    # cell_biology
    "analyze_flow_cytometry_immunophenotyping": ToolRequirement(packages=("FlowCytometryTools",)),
    "perform_facs_cell_sorting": ToolRequirement(packages=("flowkit",)),
    # cancer_biology
    "analyze_cell_senescence_and_apoptosis": ToolRequirement(packages=("FlowCytometryTools",)),
    "detect_and_annotate_somatic_mutations": ToolRequirement(packages=("gatk", "snpEff")),
    "detect_and_characterize_structural_variations": ToolRequirement(packages=("lumpyexpress", "bcftools", "samtools")),
    "analyze_copy_number_purity_ploidy_and_focal_events": ToolRequirement(packages=("cnvkit",)),
    # genetics
    "bayesian_finemapping_with_deep_vi": ToolRequirement(packages=("torch",)),
    # genomics
    "annotate_celltype_with_panhumanpy": ToolRequirement(packages=("panhumanpy",)),
    "create_scvi_embeddings_scRNA": ToolRequirement(packages=("scvi",)),
    "generate_embeddings_with_state": ToolRequirement(packages=("uv", "state", "torch")),
    "generate_gene_embeddings_with_ESM_models": ToolRequirement(packages=("esm", "torch")),
    "generate_transcriptformer_embeddings": ToolRequirement(packages=("torch", "transcriptformer")),
    "get_uce_embeddings_scRNA": ToolRequirement(packages=("accelerate", "eval_single_anndata", "torch")),
    "interspecies_gene_conversion": ToolRequirement(packages=("pybiomart",)),
    "unsupervised_celltype_transfer_between_scRNA_datasets": ToolRequirement(packages=("popv",)),
    "find_enriched_motifs_with_homer": ToolRequirement(packages=("Homer",)),
    "perform_chipseq_peak_calling_with_macs2": ToolRequirement(packages=("macs2",)),
    # immunology
    "analyze_atac_seq_differential_accessibility": ToolRequirement(packages=("macs2",)),
    "analyze_cytokine_production_in_cd4_tcells": ToolRequirement(packages=("FlowCytometryTools",)),
    # lab_automation
    "test_pylabrobot_script": ToolRequirement(packages=("pylabrobot",)),
    # microbiology
    "annotate_bacterial_genome": ToolRequirement(packages=("prokka",)),
    "predict_rna_secondary_structure": ToolRequirement(packages=("RNA",)),
    "segment_cells_with_deep_learning": ToolRequirement(packages=("cellpose",)),
    # molecular_biology
    "annotate_plasmid": ToolRequirement(packages=("plannotate",)),
    # pharmacology
    "docking_autodock_vina": ToolRequirement(packages=("tdc", "pyscreener")),
    "predict_admet_properties": ToolRequirement(packages=("DeepPurpose",)),
    "predict_binding_affinity_protein_1d_sequence": ToolRequirement(packages=("DeepPurpose",)),
    "run_autosite": ToolRequirement(packages=("prepare_receptor", "autosite")),
    "run_diffdock_with_smiles": ToolRequirement(executables=("docker",)),
    # physiology
    "calculate_brain_adc_map": ToolRequirement(packages=("nibabel",)),
    "reconstruct_3d_face_from_mri": ToolRequirement(packages=("SimpleITK", "nibabel")),
    # support_tools
    "download_synapse_data": ToolRequirement(env_any=("SYNAPSE_AUTH_TOKEN",)),
    "view_images": ToolRequirement(packages=("Pillow",)),
    "view_pdf": ToolRequirement(packages=("Pillow", "pypdf", "pypdfium2")),
    # systems_biology
    "query_chatnt": ToolRequirement(packages=("transformers", "torch")),
    # protocols.io API (requires a bearer token)
    "search_protocols": ToolRequirement(
        env_any=("PROTOCOLS_IO_ACCESS_TOKEN", "BIOMNI_PROTOCOLS_IO_ACCESS_TOKEN"),
        config_attr="protocols_io_access_token",
    ),
    "get_protocol_details": ToolRequirement(
        env_any=("PROTOCOLS_IO_ACCESS_TOKEN", "BIOMNI_PROTOCOLS_IO_ACCESS_TOKEN"),
        config_attr="protocols_io_access_token",
    ),
}


def search_web_problem() -> str | None:
    """Why ``search_web`` cannot run here, or ``None`` if a web search backend is configured.

    Per policy (D2), ``search_web`` uses only official keyed search APIs
    (Tavily, Brave, Exa, Serper) or a self-hosted SearXNG instance and is
    hidden from the agent when none is configured.
    """
    _backend, _cred, error = resolve_web_search_backend()
    if error is None:
        return None
    return f"{WEB_SEARCH}: {error}."


def claude_web_search_problem() -> str | None:
    """Why ``advanced_web_search_claude`` cannot run here, or ``None`` if it can.

    It calls Anthropic's API directly, with Anthropic's server-side web search
    tool. Behind the platform's LLM proxy that is off limits: every model call
    there must go through the proxy, which meters usage per user and per
    workspace, and an ``ANTHROPIC_API_KEY`` left in the environment would let
    this one tool quietly go around it.
    """
    try:
        proxied = llm_proxy_settings() is not None
    except ValueError:
        proxied = True
    if proxied:
        fallback = (
            "Use search_web() or query_academic_papers() instead."
            if search_web_problem() is None
            else "Use query_academic_papers(), query_pubmed(), or query_arxiv() instead."
        )
        return (
            f"{CLAUDE_WEB_SEARCH} is not available in this deployment: model calls go through the platform's "
            f"LLM proxy, and this tool would call Anthropic directly. {fallback}"
        )

    from biomni.config import default_config

    if "claude" not in default_config.llm.lower():
        return f"{CLAUDE_WEB_SEARCH} needs a Claude model, and this deployment uses {default_config.llm}."
    if not (credentials.getenv("ANTHROPIC_API_KEY") or "").strip():
        return f"{CLAUDE_WEB_SEARCH} needs ANTHROPIC_API_KEY, which is not set."
    return None


def tool_requirement_problem(
    name: str,
    *,
    skip_package_checks: bool | None = None,
    _probe_cache: dict[str, bool] | None = None,
) -> str | None:
    """Why ``name`` cannot run in this deployment, or ``None`` if its requirements are met."""
    req = TOOL_REQUIREMENTS.get(name)
    if req is None:
        return None

    if req.env_any:
        has_cred = any((credentials.getenv(env_name) or "").strip() for env_name in req.env_any)
        if not has_cred and req.config_attr:
            from biomni.config import default_config

            cfg_val = getattr(default_config, req.config_attr, None)
            has_cred = bool(cfg_val.strip() if isinstance(cfg_val, str) else cfg_val)
        if not has_cred:
            env_list = " or ".join(req.env_any)
            return f"{name} needs {env_list}, which is not configured."

    skip_pkgs = advertise_all() if skip_package_checks is None else skip_package_checks
    if not skip_pkgs:
        missing = [pkg for pkg in req.packages if not _package_is_available(pkg, _probe_cache)]
        missing.extend(cmd for cmd in req.executables if not _executable_is_available(cmd, _probe_cache))
        if missing:
            return f"{name} requires {', '.join(missing)}, which is not installed in this deployment."

    return None


def unavailable_tools() -> dict[str, str]:
    """Tool name -> why this deployment cannot run it."""
    problems: dict[str, str] = {}
    claude_problem = claude_web_search_problem()
    if claude_problem:
        problems[CLAUDE_WEB_SEARCH] = claude_problem

    web_problem = search_web_problem()
    if web_problem:
        problems[WEB_SEARCH] = web_problem

    skip_pkgs = advertise_all()
    probe_cache: dict[str, bool] = {}
    for tool_name in TOOL_REQUIREMENTS:
        problem = tool_requirement_problem(tool_name, skip_package_checks=skip_pkgs, _probe_cache=probe_cache)
        if problem:
            problems[tool_name] = problem

    return problems


__all__ = [
    "CLAUDE_WEB_SEARCH",
    "TOOL_REQUIREMENTS",
    "ToolRequirement",
    "WEB_SEARCH",
    "WEB_SEARCH_PROVIDERS",
    "claude_web_search_problem",
    "clear_probe_cache",
    "resolve_web_search_backend",
    "search_web_problem",
    "tool_requirement_problem",
    "unavailable_tools",
    "validate_searxng_url",
]
