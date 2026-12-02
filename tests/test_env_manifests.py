"""Semantic validation of the Conda / Pip environment manifests.

These tests parse the YAML environment files into normalized package sets and
verify invariants that have caused real container failures:

- ``rdkit-pypi`` must never appear alongside ``rdkit`` (they unpack into the
  same ``site-packages/rdkit/`` directory with incompatible NumPy ABIs).
- No package name may appear twice in a manifest's pip section (for example
  both ``PyPDF2`` and ``pypdf2==3.0.1``).
- Deprecated/replaced packages (``PyPDF2``, ``pymed``) stay gone.
- License-clean PDF libraries (``pypdf``, ``pypdfium2``) and multi-backend LLM
  SDKs are declared cleanly in ``adworkbench_env.yml``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ENV_DIR = Path(__file__).resolve().parent.parent / "biomni_env"


def _normalize_pkg(spec: str) -> str:
    raw = re.split(r"[=<>!~\[;\s]", spec.strip())[0]
    return re.sub(r"[-_.]+", "-", raw).lower()


def _load_pip_specs(manifest_name: str) -> list[str]:
    data = yaml.safe_load((ENV_DIR / manifest_name).read_text(encoding="utf-8"))
    pip_specs: list[str] = []
    for entry in data.get("dependencies", []):
        if isinstance(entry, dict) and "pip" in entry:
            pip_specs.extend(entry["pip"])
    return pip_specs


@pytest.mark.parametrize("manifest", ["adworkbench_env.yml", "fixed_env.yml", "environment.yml", "bio_env.yml"])
def test_no_duplicate_pip_entries(manifest: str) -> None:
    specs = _load_pip_specs(manifest)
    seen: dict[str, str] = {}
    duplicates: list[tuple[str, str]] = []
    for spec in specs:
        key = _normalize_pkg(spec)
        if key in seen:
            duplicates.append((seen[key], spec))
        else:
            seen[key] = spec
    assert not duplicates, f"{manifest} contains duplicate pip specs: {duplicates}"


@pytest.mark.parametrize("manifest", ["adworkbench_env.yml", "fixed_env.yml", "bio_env.yml"])
def test_rdkit_is_not_shadowed_by_rdkit_pypi(manifest: str) -> None:
    pkgs = {_normalize_pkg(s) for s in _load_pip_specs(manifest)}
    assert "rdkit" in pkgs
    assert "rdkit-pypi" not in pkgs
    # pytdc==0.4.0 declares rdkit-pypi in its metadata, so it must stay out of
    # the pip dependency solve and be installed with --no-deps in Dockerfile.
    assert "pytdc" not in pkgs


@pytest.mark.parametrize("manifest", ["adworkbench_env.yml", "fixed_env.yml", "environment.yml", "bio_env.yml"])
def test_deprecated_pdf_and_pubmed_wrappers_are_replaced(manifest: str) -> None:
    pkgs = {_normalize_pkg(s) for s in _load_pip_specs(manifest)}
    assert "pypdf2" not in pkgs
    assert "pymed" not in pkgs
    assert "pypdf" in pkgs
    assert "pypdfium2" in pkgs


def test_adworkbench_env_ships_multibackend_llm_sdks() -> None:
    pkgs = {_normalize_pkg(s) for s in _load_pip_specs("adworkbench_env.yml")}
    for expected in (
        "langchain-openai",
        "langchain-anthropic",
        "langchain-google-genai",
        "langchain-ollama",
    ):
        assert expected in pkgs, f"missing {expected} in adworkbench_env.yml"


@pytest.mark.parametrize("manifest", ["adworkbench_env.yml", "fixed_env.yml", "bio_env.yml", "environment.yml"])
def test_tos_restricted_scraper_packages_are_excluded(manifest: str) -> None:
    pkgs = {_normalize_pkg(s) for s in _load_pip_specs(manifest)}
    for banned in (
        "googlesearch-python",
        "mi-googlesearch-python",
        "scholarly",
        "free-proxy",
        "fake-useragent",
        "selenium",
    ):
        assert banned not in pkgs, f"{manifest} must not ship ToS-restricted scraper package {banned}"
