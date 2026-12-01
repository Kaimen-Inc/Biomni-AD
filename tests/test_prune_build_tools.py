"""Tests for docker/prune-build-tools.sh.

The script runs once, inside the image build, against an environment that only
exists there - so without this it is the one build-critical artifact with no way
to be exercised before a release. It deletes files out of the conda prefix, and
the failure mode if it deletes one file too many is an image whose scientific
stack no longer imports.

The prefix here is synthetic: it mirrors conda-forge's gcc layout closely enough
to pin down what the globs match, which is the part that is easy to get wrong
(and is architecture-dependent - the target directory is named for the build
triple).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "docker" / "prune-build-tools.sh"

# The compiler toolchain, which must go.
TOOLCHAIN_DIRS = [
    "lib/gcc/x86_64-conda-linux-gnu/13.2.0",
    "libexec/gcc/x86_64-conda-linux-gnu",
    "x86_64-conda-linux-gnu/sysroot/usr/lib",
    "share/gcc-13.2.0",
]
TOOLCHAIN_BINS = ["gcc", "g++", "gfortran", "cc", "c++", "cpp", "x86_64-conda-linux-gnu-gcc"]

# The compiler *runtime* libraries every compiled extension links against, and
# binutils, which ctypes.util.find_library shells out to on Linux. Removing any
# of these is the failure this test exists to catch.
MUST_SURVIVE = [
    "lib/libgcc_s.so.1",
    "lib/libstdc++.so.6",
    "lib/libgfortran.so.5",
]
BINUTILS = ["ld", "ar", "nm", "objdump"]


def _make_env(root: Path) -> Path:
    """A synthetic prefix that is a real Python environment.

    Built with ``venv`` rather than by symlinking an interpreter in: the script
    runs ``$PREFIX/bin/python``, and a *symlinked* interpreter resolves its
    prefix to this directory, finds no environment, and falls back to the base
    installation - so the self-check would import the whole development stack on
    every run. A genuine venv has an empty site-packages, so every candidate
    resolves as "not installed" and is skipped, which is both fast and closer to
    what the script meets in the image.
    """
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(root)], check=True, timeout=120)
    return root


@pytest.fixture
def prefix(tmp_path: Path) -> Path:
    """A synthetic conda prefix carrying a toolchain and the libs that must stay."""
    root = _make_env(tmp_path / "env")
    for d in TOOLCHAIN_DIRS:
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "bin").mkdir(parents=True, exist_ok=True)
    (root / "lib").mkdir(parents=True, exist_ok=True)

    for name in TOOLCHAIN_BINS:
        (root / "bin" / name).write_text("#!/bin/sh\n")
    # Static archives, which are dead weight once nothing can link them.
    (root / "lib/gcc/x86_64-conda-linux-gnu/13.2.0/libgcc.a").write_bytes(b"\0" * 4096)
    (root / "x86_64-conda-linux-gnu/sysroot/usr/lib/libc.a").write_bytes(b"\0" * 4096)

    for rel in MUST_SURVIVE:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("keep me")

    # binutils_linux-64 ships its tools as triple-prefixed binaries and makes the
    # bare names symlinks to them. Modelling that matters: writing plain files
    # here hid a prune that deleted the real binaries and left every bare name
    # dangling - present enough to pass an existence check, and broken.
    for tool in BINUTILS:
        real = root / "bin" / f"x86_64-conda-linux-gnu-{tool}"
        real.write_text("#!/bin/sh\n")
        link = root / "bin" / tool
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(real.name)

    return root


def _run(prefix: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), str(prefix)],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_removes_the_toolchain(prefix: Path) -> None:
    result = _run(prefix)
    assert result.returncode == 0, result.stderr

    for name in TOOLCHAIN_BINS:
        assert not (prefix / "bin" / name).exists(), f"{name} survived"
    assert not (prefix / "lib" / "gcc").exists()
    assert not (prefix / "libexec" / "gcc").exists()
    assert not (prefix / "x86_64-conda-linux-gnu").exists()


def test_keeps_the_runtime_libraries_and_binutils(prefix: Path) -> None:
    """The whole point: strip the compiler, keep what compiled code needs."""
    result = _run(prefix)
    assert result.returncode == 0, result.stderr

    for rel in MUST_SURVIVE:
        assert (prefix / rel).exists(), f"{rel} was removed - compiled extensions would break"

    for tool in BINUTILS:
        link = prefix / "bin" / tool
        # .exists() follows the symlink, so this fails on a dangling link - which
        # is exactly the shape of the bug this guards.
        assert link.exists(), f"bin/{tool} is gone or dangling - ctypes.util.find_library would break"
        assert (prefix / "bin" / f"x86_64-conda-linux-gnu-{tool}").exists(), f"binutils {tool} binary was deleted"


def test_removes_static_archives(prefix: Path) -> None:
    _run(prefix)
    assert not list(prefix.rglob("*.a"))


def test_reports_what_it_reclaimed(prefix: Path) -> None:
    result = _run(prefix)
    assert "prune-build-tools:" in result.stdout
    assert "MB removed" in result.stdout


def test_self_check_runs_and_passes(prefix: Path) -> None:
    """The import check is the safety net; it has to actually execute."""
    result = _run(prefix)
    assert "imported" in result.stdout, result.stdout


def test_self_check_actually_imports_against_a_populated_interpreter(tmp_path: Path) -> None:
    """With a real interpreter the check imports rather than skipping everything.

    This is the branch that catches a prune which took a shared library with it,
    so it must be exercised against an environment that has the stack installed.
    """
    root = tmp_path / "env"
    (root / "bin").mkdir(parents=True)
    os.symlink(sys.executable, root / "bin" / "python")

    result = _run(root)

    assert result.returncode == 0, result.stderr
    imported = int(result.stdout.split("imported ")[1].split(",")[0])
    assert imported > 0, f"expected real imports, got: {result.stdout}"


def test_is_a_no_op_on_an_environment_without_compilers(tmp_path: Path) -> None:
    """The minimal environment never had a toolchain; the same script must still pass."""
    root = _make_env(tmp_path / "env")
    (root / "lib").mkdir(parents=True, exist_ok=True)
    (root / "lib" / "libgcc_s.so.1").write_text("keep me")

    result = _run(root)

    assert result.returncode == 0, result.stderr
    assert (root / "lib" / "libgcc_s.so.1").exists()


def test_arm64_target_directory_is_matched_too(tmp_path: Path) -> None:
    """The target dir is named for the build triple, so the glob must not assume x86."""
    root = _make_env(tmp_path / "env")
    (root / "aarch64-conda-linux-gnu" / "sysroot").mkdir(parents=True)
    (root / "bin" / "aarch64-conda-linux-gnu-gcc").write_text("#!/bin/sh\n")

    assert _run(root).returncode == 0
    assert not (root / "aarch64-conda-linux-gnu").exists()
    assert not (root / "bin" / "aarch64-conda-linux-gnu-gcc").exists()


def test_missing_prefix_is_an_error(tmp_path: Path) -> None:
    result = subprocess.run(["bash", str(SCRIPT), str(tmp_path / "nope")], capture_output=True, text=True, timeout=60)
    assert result.returncode != 0
    assert "no such environment" in result.stderr


def test_script_is_executable_and_shellcheck_clean() -> None:
    assert SCRIPT.exists()
    assert os.access(SCRIPT, os.X_OK), "script must be executable"
    syntax = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    if shutil.which("shellcheck"):
        sc = subprocess.run(["shellcheck", "-S", "warning", str(SCRIPT)], capture_output=True, text=True)
        assert sc.returncode == 0, sc.stdout


def _site_packages(env_root: Path) -> Path:
    """Return the site-packages directory of a synthetic venv created by ``_make_env``."""
    candidates = sorted(env_root.glob("lib/python*/site-packages"))
    assert candidates, f"no site-packages under {env_root}"
    return candidates[0]


def _write_fake_healthy_rdkit(site_packages: Path) -> None:
    """Install a minimal fake ``rdkit`` package that passes the deep smoke check."""
    pkg = site_packages / "rdkit"
    chem = pkg / "Chem"
    std = chem / "MolStandardize"
    std.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("__version__ = '2025.03.5'\n")
    (chem / "__init__.py").write_text(
        "class _Mol:\n    pass\ndef MolFromSmiles(s):\n    return _Mol() if s else None\n"
    )
    (chem / "Descriptors.py").write_text("def MolWt(mol):\n    return 180.16\n")
    (chem / "Crippen.py").write_text("def MolMR(mol):\n    return 44.7\n")
    (chem / "Lipinski.py").write_text("def NumHDonors(mol):\n    return 1\n")
    (std / "__init__.py").write_text("")
    (std / "rdMolStandardize.py").write_text("class Uncharger:\n    def uncharge(self, mol):\n        return mol\n")


def test_deep_rdkit_check_fails_when_c_extension_is_broken(tmp_path: Path) -> None:
    """A pure-Python top-level ``import rdkit`` must not mask a broken ``rdkit.Chem``."""
    root = _make_env(tmp_path / "env")
    sp = _site_packages(root)
    pkg = sp / "rdkit"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("__version__ = '2025.03.5'\n")
    (pkg / "Chem.py").write_text("raise ImportError('numpy.core.multiarray failed to import')\n")

    result = _run(root)

    assert result.returncode != 0
    assert "rdkit (deep C++ check)" in result.stderr


def test_deep_rdkit_check_fails_when_rdkit_pypi_is_coinstalled(tmp_path: Path) -> None:
    """Co-installing deprecated ``rdkit-pypi`` with ``rdkit`` must fail the build."""
    root = _make_env(tmp_path / "env")
    sp = _site_packages(root)
    _write_fake_healthy_rdkit(sp)
    dist = sp / "rdkit_pypi-2022.9.5.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: rdkit-pypi\nVersion: 2022.9.5\n")

    result = _run(root)

    assert result.returncode != 0
    assert "rdkit-pypi is co-installed" in result.stderr


def test_deep_rdkit_check_passes_when_rdkit_is_clean(tmp_path: Path) -> None:
    """A working ``rdkit`` without ``rdkit-pypi`` passes the build verification."""
    root = _make_env(tmp_path / "env")
    sp = _site_packages(root)
    _write_fake_healthy_rdkit(sp)

    result = _run(root)

    assert result.returncode == 0, result.stderr
    imported = int(result.stdout.split("imported ")[1].split(",")[0])
    assert imported >= 1, result.stdout


@pytest.mark.parametrize(
    ("pkg_name", "module_source", "expected_error"),
    [
        (
            "pypdfium2",
            "class PdfDocument:\n    @staticmethod\n    def new():\n        raise OSError('missing libpdfium.so')\n",
            "pypdfium2 (deep check)",
        ),
        (
            "langchain_aws",
            "# missing ChatBedrock symbol\n",
            "langchain_aws (deep check)",
        ),
        (
            "langchain_google_genai",
            "# missing ChatGoogleGenerativeAI symbol\n",
            "langchain_google_genai (deep check)",
        ),
        (
            "tdc",
            "# missing Oracle symbol\n",
            "tdc (deep check)",
        ),
    ],
)
def test_deep_checks_fail_when_optional_stack_is_broken(
    tmp_path: Path, pkg_name: str, module_source: str, expected_error: str
) -> None:
    """Deep checks for --no-deps and native PDF packages fail the build when broken."""
    root = _make_env(tmp_path / "env")
    sp = _site_packages(root)
    (sp / f"{pkg_name}.py").write_text(module_source)

    result = _run(root)

    assert result.returncode != 0
    assert expected_error in result.stderr
