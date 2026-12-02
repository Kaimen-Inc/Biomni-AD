#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# prune-build-tools.sh - drop the compiler toolchain from the built conda env.
#
# ``adworkbench_env.yml`` pins conda-forge's ``compilers`` metapackage because
# several pip dependencies (annoy, fanc, macs2, pybedtools) have no wheels and
# build from source. Once they are built, gcc/g++/gfortran are dead weight - but
# the runtime stage copies the environment wholesale, so without this they ship
# in the final image, several hundred megabytes of it.
#
# What is removed is the *toolchain*: the target directory, gcc's internal
# libraries and the driver binaries. The compiler runtime libraries the built
# extensions actually link against - libgcc_s, libstdc++, libgfortran - live
# directly in ``$PREFIX/lib`` and come from separate packages, so they stay.
# Static archives go too: with no compiler in the image nothing can link them.
#
# Consequence worth knowing: agent-generated code can no longer pip-install a
# package that needs compiling. For a server image that is the right trade, and
# it is better as a clear failure than as a surprise.
#
# The script verifies its own work: every module that is still on disk must
# still import, so a bad prune fails the build instead of shipping a broken
# image. It is a no-op on an environment that never had compilers, which is why
# the minimal environment.yml build can run it unchanged.
#
# Usage: prune-build-tools.sh <conda-env-prefix>
# ---------------------------------------------------------------------------

set -euo pipefail

PREFIX="${1:?usage: prune-build-tools.sh <conda-env-prefix>}"
[ -d "$PREFIX" ] || { echo "ERROR: no such environment: $PREFIX" >&2; exit 1; }

before_kb=$(du -sk "$PREFIX" | cut -f1)

# Target directory and sysroot, named for the build triple - glob rather than
# hardcode so this works on both amd64 (x86_64-...) and arm64 (aarch64-...).
rm -rf "$PREFIX"/*-conda-linux-gnu
rm -rf "$PREFIX"/lib/gcc "$PREFIX"/libexec/gcc
rm -rf "$PREFIX"/share/gcc-* 2>/dev/null || true

# Compiler driver binaries and their unprefixed symlinks. binutils (ld, ar, nm,
# objdump, ...) is deliberately left alone: it is small next to gcc, and
# ``ctypes.util.find_library`` shells out to ``ld``/``objdump`` on Linux, so
# removing it would change how some packages locate shared libraries.
#
# That exemption has to be spelled out here, because binutils_linux-64 ships its
# tools *as* triple-prefixed binaries - ``x86_64-conda-linux-gnu-ld`` is the real
# file and ``ld`` is a symlink to it. Deleting everything matching the triple
# would therefore leave ``ld``, ``ar``, ``nm`` and ``objdump`` as dangling
# symlinks: still present, so a naive existence check passes, and broken.
# Matched in bash rather than through a `find | grep` pipeline: under
# `set -o pipefail`, grep exits 1 when find matches nothing, which is the normal
# case for an environment that never had compilers - and that would abort the
# script instead of doing nothing.
if [ -d "$PREFIX/bin" ]; then
    while IFS= read -r f; do
        case "${f##*-conda-linux-gnu-}" in
            ld|ar|as|nm|ranlib|strip|objcopy|objdump|readelf|size|strings) continue ;;
            addr2line|c++filt|elfedit|gprof|ld.bfd|ld.gold|dwp|gp-display-html) continue ;;
        esac
        rm -f "$f"
    done < <(find "$PREFIX/bin" -maxdepth 1 -name '*-conda-linux-gnu-*')
    for tool in cc c++ cpp gcc g++ gfortran; do
        rm -f "$PREFIX/bin/$tool"
    done
fi

# Static archives: nothing can link them once the toolchain is gone.
find "$PREFIX" -name '*.a' -type f -delete 2>/dev/null || true

after_kb=$(du -sk "$PREFIX" | cut -f1)
echo "prune-build-tools: $(( (before_kb - after_kb) / 1024 )) MB removed ($(( before_kb / 1024 )) MB -> $(( after_kb / 1024 )) MB)"

# ---------------------------------------------------------------------------
# Verify. Anything still present on disk must still import - that is what
# catches a prune that took a shared library with it. Modules absent from this
# environment are skipped rather than failed, so the same check serves both the
# full and the minimal environment.
# ---------------------------------------------------------------------------
"$PREFIX/bin/python" - <<'PY'
import importlib
import importlib.metadata as metadata
import importlib.util
import sys

CANDIDATES = [
    # core numeric / plotting stack, present in every environment
    "numpy", "scipy", "pandas", "sklearn", "matplotlib",
    # compiled extensions most likely to expose a broken prune
    "h5py", "pysam", "Bio", "cv2", "rdkit", "scanpy", "anndata", "pyarrow",
    "statsmodels", "numba", "llvmlite", "igraph", "cyvcf2", "pybedtools",
    # PDF and multimodal helpers (Apache-2.0 / BSD)
    "pypdf", "pypdfium2",
    # multi-backend LLM SDKs and --no-deps installs
    "langchain_openai", "langchain_anthropic", "langchain_aws",
    "langchain_google_genai", "langchain_ollama", "tdc",
    # the app's own stack
    "chainlit", "langchain", "biomni",
]

checked, skipped, failed = [], [], []
for name in CANDIDATES:
    try:
        if importlib.util.find_spec(name) is None:
            skipped.append(name)
            continue
    except Exception:
        skipped.append(name)
        continue
    try:
        importlib.import_module(name)
        checked.append(name)
    except Exception as exc:  # noqa: BLE001 - report every failure, not the first
        failed.append(f"  {name}: {type(exc).__name__}: {exc}")

# Functional C-extension and conflict checks. A bare ``import rdkit`` only
# executes pure-Python ``rdkit/__init__.py``, which passed even when
# ``rdkit-pypi==2022.9.5`` overwrote the C++ extensions with NumPy-1.x wheels.
if "rdkit" in checked:
    try:
        metadata.distribution("rdkit-pypi")
    except metadata.PackageNotFoundError:
        pass
    else:
        failed.append(
            "  rdkit: rdkit-pypi is co-installed with rdkit and overwrites site-packages/rdkit/"
        )
    try:
        from rdkit import Chem
        from rdkit.Chem import Crippen, Descriptors, Lipinski
        from rdkit.Chem.MolStandardize import rdMolStandardize

        mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
        if mol is None:
            raise RuntimeError("Chem.MolFromSmiles returned None for aspirin")
        mw = Descriptors.MolWt(mol)
        if not (179.0 < mw < 181.0):
            raise RuntimeError(f"unexpected MolWt for aspirin: {mw}")
        _ = (Crippen.MolMR(mol), Lipinski.NumHDonors(mol), rdMolStandardize.Uncharger().uncharge(mol))
    except Exception as exc:  # noqa: BLE001
        failed.append(f"  rdkit (deep C++ check): {type(exc).__name__}: {exc}")

if "pypdfium2" in checked:
    try:
        import pypdfium2

        doc = pypdfium2.PdfDocument.new()
        try:
            if len(doc) != 0:
                raise RuntimeError(f"unexpected page count for blank PDF: {len(doc)}")
        finally:
            doc.close()
    except Exception as exc:  # noqa: BLE001
        failed.append(f"  pypdfium2 (deep check): {type(exc).__name__}: {exc}")

if "langchain_aws" in checked:
    try:
        from langchain_aws import ChatBedrock, ChatBedrockConverse  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        failed.append(f"  langchain_aws (deep check): {type(exc).__name__}: {exc}")

if "langchain_google_genai" in checked:
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        failed.append(f"  langchain_google_genai (deep check): {type(exc).__name__}: {exc}")

if "tdc" in checked:
    try:
        from tdc import Oracle  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        failed.append(f"  tdc (deep check): {type(exc).__name__}: {exc}")

print(f"prune-build-tools: imported {len(checked)}, skipped {len(skipped)} not installed")
if failed:
    print("prune-build-tools: FAILED - these are on disk but no longer import or work:", file=sys.stderr)
    print("\n".join(failed), file=sys.stderr)
    sys.exit(1)
PY
