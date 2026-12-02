"""Tests for SemVer single-source versioning, tag validation, and release workflow invariants."""

from __future__ import annotations

import pathlib
import re
import runpy
import subprocess
import sys

import biomni
import pytest
import yaml
from biomni import version as version_mod
from packaging.version import Version

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_PINNED_ACTION_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$")


def test_package_version_is_valid_semver_and_reexported() -> None:
    assert biomni.__version__ == version_mod.__version__
    normalized, is_prerelease = version_mod.validate_semver(version_mod.__version__)
    assert normalized == version_mod.__version__
    assert isinstance(is_prerelease, bool)


def test_sphinx_conf_reads_single_source_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    conf_ns = runpy.run_path(str(REPO_ROOT / "docs" / "source" / "conf.py"))
    assert conf_ns["release"] == version_mod.__version__


@pytest.mark.parametrize(
    ("raw", "expected_pre", "expected_pep440"),
    [
        ("1.0.0", False, "1.0.0"),
        ("0.1.0", False, "0.1.0"),
        ("2.10.3", False, "2.10.3"),
        ("1.1.0-alpha.0", True, "1.1.0a0"),
        ("1.1.0-beta.2", True, "1.1.0b2"),
        ("1.1.0-rc.1", True, "1.1.0rc1"),
    ],
)
def test_validate_semver_accepts_canonical_versions_and_pep440_mapping(
    raw: str, expected_pre: bool, expected_pep440: str
) -> None:
    ver, is_pre = version_mod.validate_semver(raw)
    assert ver == raw
    assert is_pre is expected_pre
    assert str(Version(ver)) == expected_pep440


@pytest.mark.parametrize(
    "bad",
    [
        "",
        " 1.0.0",
        "1.0.0 ",
        "1.0.0\n",
        "v1.0.0",
        "1.0",
        "1.0.0.0",
        "01.0.0",
        "1\u0661.0.0",
        "1.0.0-rc.\u0661",
        "1.0.0-rc1",
        "1.0.0-dev.1",
        "1.0.0+build1",
    ],
)
def test_validate_semver_rejects_invalid_strings(bad: str) -> None:
    with pytest.raises(ValueError, match="Invalid SemVer"):
        version_mod.validate_semver(bad)


def test_verify_release_tag_enforces_v_prefix_and_exact_match() -> None:
    current = version_mod.__version__
    assert version_mod.verify_release_tag(f"v{current}") == (current, False)
    assert version_mod.verify_release_tag("v1.2.0-rc.1", expected_version="1.2.0-rc.1") == ("1.2.0-rc.1", True)

    with pytest.raises(ValueError, match="must start with 'v'"):
        version_mod.verify_release_tag(current)

    for bad_ws in (f"v {current}", f" v{current}", f"v{current} "):
        with pytest.raises(ValueError):
            version_mod.verify_release_tag(bad_ws)

    with pytest.raises(ValueError, match="does not match"):
        version_mod.verify_release_tag("v99.0.0")


def test_version_cli_modes() -> None:
    current = version_mod.__version__
    assert version_mod._main([]) == 0
    assert version_mod._main(["--verify-tag", f"v{current}"]) == 0
    assert version_mod._main(["--check-prerelease", f"v{current}"]) == 0
    assert version_mod._main(["--verify-tag", "v0.0.1"]) == 1
    assert version_mod._main(["--verify-tag", "not-a-tag"]) == 1

    with pytest.raises(SystemExit) as exc_info:
        version_mod._main(["--verify-tag", f"v{current}", "--check-prerelease", f"v{current}"])
    assert exc_info.value.code == 2

    proc = subprocess.run(
        [sys.executable, "biomni/version.py", "--verify-tag", f"v{current}"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert f"v{current}" in proc.stdout

    sample_releases = [
        {"tag_name": "archive/biomni-ad-2026-08", "draft": False, "prerelease": False},
        {"tag_name": "v1.1.0", "draft": True, "prerelease": False},
        {"tag_name": "v1.1.0-rc.1", "draft": False, "prerelease": True},
        {"tag_name": "v1.0.0", "draft": False, "prerelease": False},
        {"tag_name": "v0.9.0", "draft": False, "prerelease": False},
    ]
    assert version_mod.select_previous_release_tag([], "v1.0.0") == ""
    assert version_mod.select_previous_release_tag(sample_releases, "v1.0.0") == "v0.9.0"
    assert version_mod.select_previous_release_tag(sample_releases, "v1.1.0") == "v1.0.0"


def test_workflows_and_release_config_invariants() -> None:
    release_cfg = yaml.safe_load((REPO_ROOT / ".github" / "release.yml").read_text(encoding="utf-8"))
    categories = release_cfg["changelog"]["categories"]
    assert len(categories) >= 4

    for wf_name in ("ci.yml", "docker.yml", "release.yml"):
        wf_path = REPO_ROOT / ".github" / "workflows" / wf_name
        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        # PyYAML parses bare `on:` as boolean True in YAML 1.1.
        triggers = wf.get("on") or wf.get(True)
        assert isinstance(triggers, dict), f"{wf_name} missing triggers"
        push_cfg = triggers.get("push", {})
        assert "v*" in push_cfg.get("tags", []), f"{wf_name} must trigger on v* tags"
        branches = push_cfg.get("branches", [])
        assert "feat/adworkbench" not in branches, f"{wf_name} still references retired feat/adworkbench"
        if wf_name in ("ci.yml", "docker.yml"):
            assert "biomni-ad" in branches, f"{wf_name} must trigger on biomni-ad trunk"

        assert wf.get("permissions") == {"contents": "read"}, f"{wf_name} must default to contents: read"

        for job_name, job in wf.get("jobs", {}).items():
            for step in job.get("steps", []):
                uses = step.get("uses")
                if uses:
                    assert _PINNED_ACTION_RE.fullmatch(uses), f"{wf_name}:{job_name} unpinned action {uses!r}"
                    if uses.startswith("actions/checkout@"):
                        with_cfg = step.get("with", {})
                        assert with_cfg.get("persist-credentials") is False, (
                            f"{wf_name}:{job_name} checkout must set persist-credentials: false"
                        )
