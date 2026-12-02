"""Behavioral hygiene tests for biomni.tool modules (PR 2: FIX-02, FIX-03, FIX-04)."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import pathlib
import subprocess
import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_all_tool_modules_import_without_torch():
    """FIX-02: Every biomni.tool.* module must import cleanly in CPU images without torch."""
    tool_dir = REPO_ROOT / "biomni" / "tool"
    top_level_torch: list[str] = []
    for path in sorted(tool_dir.glob("*.py")):
        if path.name.startswith("_"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "torch" or alias.name.startswith("torch."):
                        top_level_torch.append(f"{path.name}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                if node.module == "torch" or (node.module or "").startswith("torch."):
                    top_level_torch.append(f"{path.name}:{node.lineno}")
    assert not top_level_torch, f"Top-level torch imports found in biomni/tool: {top_level_torch}"

    script = """
import importlib, pathlib, sys

class BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("torch intentionally blocked by test", name=fullname)

sys.meta_path.insert(0, BlockTorch())
tool_dir = pathlib.Path("biomni/tool")
failures = []
for p in sorted(tool_dir.glob("*.py")):
    if p.name.startswith("_"):
        continue
    mod_name = f"biomni.tool.{p.stem}"
    try:
        importlib.import_module(mod_name)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing == "torch" or missing.startswith("torch.") or "torch" in str(exc):
            failures.append((mod_name, f"{type(exc).__name__}: {exc}"))
        elif missing == "biomni" or missing.startswith("biomni."):
            failures.append((mod_name, f"{type(exc).__name__}: {exc}"))
        # Other optional third-party scientific packages may be absent in minimal CI installs.
    except Exception as exc:
        failures.append((mod_name, f"{type(exc).__name__}: {exc}"))
assert not failures, f"Modules failed to import without torch: {failures}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_every_described_tool_callable_and_parameters_match():
    """FIX-03: Every tool_description entry must resolve to a callable whose signature accepts its params."""
    desc_dir = REPO_ROOT / "biomni" / "tool" / "tool_description"
    missing_funcs: list[tuple[str, str]] = []
    param_mismatches: list[tuple[str, str, list[str], list[str]]] = []
    checked_modules: list[str] = []

    for path in sorted(desc_dir.glob("*.py")):
        if path.name.startswith("_"):
            continue
        desc_mod = importlib.import_module(f"biomni.tool.tool_description.{path.stem}")
        try:
            tool_mod = importlib.import_module(f"biomni.tool.{path.stem}")
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing == "biomni" or missing.startswith("biomni."):
                raise
            # Optional scientific dependency absent in minimal CI environment.
            continue
        checked_modules.append(path.stem)
        for spec in getattr(desc_mod, "description", []):
            fn_name = spec["name"]
            fn = getattr(tool_mod, fn_name, None)
            if not callable(fn):
                missing_funcs.append((path.stem, fn_name))
                continue
            sig = inspect.signature(fn)
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                continue
            declared = {p["name"] for p in spec.get("required_parameters", []) + spec.get("optional_parameters", [])}
            actual = set(sig.parameters.keys())
            extra = sorted(declared - actual)
            if extra:
                param_mismatches.append((path.stem, fn_name, extra, sorted(actual)))

    assert "database" in checked_modules
    assert "support_tools" in checked_modules
    assert not missing_funcs, f"Described tools missing from module: {missing_funcs}"
    assert not param_mismatches, f"Described params not in callable signature: {param_mismatches}"


def test_create_registration_visualization_generates_pngs(tmp_path, monkeypatch):
    """FIX-03: bioimaging.create_registration_visualization produces comparison, difference, and overlay PNGs."""
    bioimaging = pytest.importorskip("biomni.tool.bioimaging")

    fake_sitk = types.SimpleNamespace(GetArrayFromImage=lambda img: img)
    monkeypatch.setitem(sys.modules, "SimpleITK", fake_sitk)

    arrays = {
        "fixed.nii.gz": np.linspace(0.0, 10.0, 4 * 16 * 16).reshape(4, 16, 16),
        "moving.nii.gz": np.linspace(1.0, 11.0, 4 * 16 * 16).reshape(4, 16, 16),
        "reg.nii.gz": np.linspace(0.2, 10.2, 4 * 16 * 16).reshape(4, 16, 16),
    }

    monkeypatch.setattr(bioimaging.ImageRegistrationTool, "load_image", lambda self, p: arrays[p])

    out_dir = tmp_path / "reg_vis"
    outputs = bioimaging.create_registration_visualization(
        "fixed.nii.gz",
        "moving.nii.gz",
        "reg.nii.gz",
        str(out_dir),
        prefix="brain_reg",
    )

    assert set(outputs.keys()) == {"comparison", "difference", "overlay"}
    for key, file_path in outputs.items():
        path = pathlib.Path(file_path)
        assert path.exists(), f"{key} output missing: {file_path}"
        assert path.name.startswith("brain_reg_")
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_create_registration_visualization_handles_mismatched_shapes_rgb_and_nan(tmp_path, monkeypatch):
    """FIX-03: handles mismatched fixed/moving shapes, 2D RGB images, constant data, and NaN/Inf voxels."""
    bioimaging = pytest.importorskip("biomni.tool.bioimaging")

    fake_sitk = types.SimpleNamespace(GetArrayFromImage=lambda img: img)
    monkeypatch.setitem(sys.modules, "SimpleITK", fake_sitk)

    fixed_rgb = np.ones((16, 20, 3), dtype=np.float64) * 5.0
    fixed_rgb[0, 0, 0] = np.nan
    fixed_rgb[1, 1, 1] = np.inf
    moving_different_shape = np.linspace(0.0, 255.0, 12 * 14 * 3).reshape(12, 14, 3)
    registered_constant = np.zeros((16, 20), dtype=np.float64)

    arrays = {
        "fixed.png": fixed_rgb,
        "moving.png": moving_different_shape,
        "reg.png": registered_constant,
    }
    monkeypatch.setattr(bioimaging.ImageRegistrationTool, "load_image", lambda self, p: arrays[p])

    outputs = bioimaging.create_registration_visualization(
        "fixed.png",
        "moving.png",
        "reg.png",
        str(tmp_path / "edge_vis"),
        prefix="edge",
    )
    assert set(outputs.keys()) == {"comparison", "difference", "overlay"}
    for file_path in outputs.values():
        assert pathlib.Path(file_path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_create_registration_visualization_sitk_resample_matches_2d_and_3d_dimension(tmp_path, monkeypatch):
    """FIX-03: _align_sitk_to_fixed uses dimension-matched sitkIdentity transform and skips vector images."""
    bioimaging = pytest.importorskip("biomni.tool.bioimaging")

    class _FakeSitkImage:
        def __init__(self, arr: np.ndarray, dim: int, components: int = 1):
            self.arr = arr
            self._dim = dim
            self._components = components

        def GetDimension(self) -> int:
            return self._dim

        def GetSize(self) -> tuple[int, ...]:
            # SimpleITK returns (width, height[, depth]) for scalar images.
            spatial = self.arr.shape[:-1] if self._components > 1 else self.arr.shape
            return tuple(reversed(spatial))

        def GetPixelID(self) -> int:
            return 1

        def GetNumberOfComponentsPerPixel(self) -> int:
            return self._components

    class _FakeTransform:
        def __init__(self, dim: int = 3, transform_type: int | None = None):
            self.dim = dim
            self.transform_type = transform_type

    resample_calls: list[dict] = []

    def fake_resample(candidate, reference, transform, interp, default_val, pixel_id):
        if transform.dim != reference.GetDimension():
            raise RuntimeError(f"Transform dim {transform.dim} != image dim {reference.GetDimension()}")
        if candidate.GetNumberOfComponentsPerPixel() > 1:
            raise RuntimeError("Vector image should not be resampled with scalar 0.0")
        resample_calls.append(
            {
                "dim": reference.GetDimension(),
                "transform_dim": transform.dim,
                "transform_type": transform.transform_type,
            }
        )
        return _FakeSitkImage(np.zeros_like(reference.arr), reference.GetDimension())

    fake_sitk = types.SimpleNamespace(
        Image=_FakeSitkImage,
        Transform=_FakeTransform,
        sitkIdentity=0,
        sitkLinear=2,
        Resample=fake_resample,
        GetArrayFromImage=lambda img: img.arr,
    )
    monkeypatch.setitem(sys.modules, "SimpleITK", fake_sitk)

    # 1. Real 2D scalar SimpleITK images with different sizes must pass dim=2 identity transform.
    imgs_2d = {
        "f2": _FakeSitkImage(np.linspace(0, 1, 16 * 16).reshape(16, 16), dim=2),
        "m2": _FakeSitkImage(np.linspace(0, 1, 12 * 12).reshape(12, 12), dim=2),
        "r2": _FakeSitkImage(np.linspace(0, 1, 16 * 16).reshape(16, 16), dim=2),
    }
    monkeypatch.setattr(bioimaging.ImageRegistrationTool, "load_image", lambda self, p: imgs_2d[p])
    out_2d = bioimaging.create_registration_visualization("f2", "m2", "r2", str(tmp_path / "sitk2d"), prefix="d2")
    assert set(out_2d) == {"comparison", "difference", "overlay"}
    assert len(resample_calls) == 1
    assert resample_calls[0] == {"dim": 2, "transform_dim": 2, "transform_type": 0}

    # 2. 3D scalar SimpleITK images with different sizes must pass dim=3 identity transform.
    imgs_3d = {
        "f3": _FakeSitkImage(np.linspace(0, 1, 4 * 16 * 16).reshape(4, 16, 16), dim=3),
        "m3": _FakeSitkImage(np.linspace(0, 1, 4 * 12 * 12).reshape(4, 12, 12), dim=3),
        "r3": _FakeSitkImage(np.linspace(0, 1, 4 * 16 * 16).reshape(4, 16, 16), dim=3),
    }
    monkeypatch.setattr(bioimaging.ImageRegistrationTool, "load_image", lambda self, p: imgs_3d[p])
    out_3d = bioimaging.create_registration_visualization("f3", "m3", "r3", str(tmp_path / "sitk3d"), prefix="d3")
    assert set(out_3d) == {"comparison", "difference", "overlay"}
    assert len(resample_calls) == 2
    assert resample_calls[1] == {"dim": 3, "transform_dim": 3, "transform_type": 0}

    # 3. 2D multi-component RGB SimpleITK images skip Resample and still produce PNGs.
    imgs_rgb = {
        "fr": _FakeSitkImage(np.ones((16, 16, 3)), dim=2, components=3),
        "mr": _FakeSitkImage(np.ones((10, 12, 3)), dim=2, components=3),
        "rr": _FakeSitkImage(np.ones((16, 16, 3)), dim=2, components=3),
    }
    monkeypatch.setattr(bioimaging.ImageRegistrationTool, "load_image", lambda self, p: imgs_rgb[p])
    out_rgb = bioimaging.create_registration_visualization("fr", "mr", "rr", str(tmp_path / "sitkrgb"), prefix="rgb")
    assert set(out_rgb) == {"comparison", "difference", "overlay"}
    assert len(resample_calls) == 2  # untouched: skipped vector Resample cleanly


def test_query_paleobiology_loads_paleobiology_schema(monkeypatch):
    """FIX-04: query_paleobiology loads paleobiology.pkl instead of nonexistent pbdb.pkl."""
    from biomni.tool import database

    captured: dict[str, object] = {}

    def fake_llm(prompt, schema, system_template):
        captured["prompt"] = prompt
        captured["schema"] = schema
        return {
            "success": True,
            "data": {
                "full_url": "https://paleobiodb.org/data1.2/taxa/list.json?name=Tyrannosaurus",
                "description": "Lookup Tyrannosaurus",
            },
        }

    def fake_rest(endpoint, method="GET", description=None, **_kwargs):
        captured["endpoint"] = endpoint
        return {"success": True, "result": {"records": [{"nam": "Tyrannosaurus"}]}}

    monkeypatch.setattr(database, "_query_llm_for_api", fake_llm)
    monkeypatch.setattr(database, "_query_rest_api", fake_rest)

    result = database.query_paleobiology(prompt="Find Tyrannosaurus fossils")
    assert result["success"] is True
    assert captured["schema"] is not None
    assert captured["endpoint"] == "https://paleobiodb.org/data1.2/taxa/list.json?name=Tyrannosaurus"


def test_query_rest_api_passes_timeout_and_retries_429_and_503(monkeypatch):
    """FIX-04: _query_rest_api enforces a default timeout and retries 429/503 with Retry-After."""
    from biomni.tool import database

    calls: list[dict] = []
    sleeps: list[float] = []

    def _resp(status: int, payload=None, headers=None, text=""):
        r = MagicMock()
        r.status_code = status
        r.headers = headers or {}
        r.text = text
        if payload is not None:
            r.json.return_value = payload
        if status >= 400:
            err = requests.HTTPError(f"HTTP {status}", response=r)
            r.raise_for_status.side_effect = err
        else:
            r.raise_for_status.return_value = None
        return r

    responses = iter(
        [
            _resp(429, headers={"Retry-After": "0.5"}, text="rate limited"),
            _resp(503, text="service unavailable"),
            _resp(200, payload={"ok": True}, text='{"ok": true}'),
        ]
    )

    def fake_get(endpoint, params=None, headers=None, timeout=None):
        calls.append({"endpoint": endpoint, "timeout": timeout})
        return next(responses)

    monkeypatch.setattr(database.requests, "get", fake_get)
    monkeypatch.setattr(database.time, "sleep", lambda s: sleeps.append(s))

    result = database._query_rest_api("https://example.org/api", retry_waits=(1.0, 2.0))
    assert result["success"] is True
    assert result["result"] == {"ok": True}
    assert len(calls) == 3
    assert all(c["timeout"] == database._REST_DEFAULT_TIMEOUT for c in calls)
    assert sleeps == [0.5, 2.0]


def test_query_rest_api_retries_network_timeout_then_returns_error(monkeypatch):
    """FIX-04: _query_rest_api retries transient timeouts a bounded number of times then fails cleanly."""
    from biomni.tool import database

    attempts = 0
    sleeps: list[float] = []

    def always_timeout(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        raise requests.Timeout("timed out")

    monkeypatch.setattr(database.requests, "get", always_timeout)
    monkeypatch.setattr(database.time, "sleep", lambda s: sleeps.append(s))

    result = database._query_rest_api("https://example.org/slow", retry_waits=(0.1, 0.2))
    assert result["success"] is False
    assert "timed out" in result["error"]
    assert attempts == 3
    assert sleeps == [0.1, 0.2]


def test_query_rest_api_does_not_retry_400_and_ignores_nan_retry_after(monkeypatch):
    """FIX-04: HTTP 400 fails immediately without sleeping, and Retry-After: nan uses default backoff."""
    from biomni.tool import database

    sleeps: list[float] = []
    calls = 0

    def bad_request(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        r = MagicMock()
        r.status_code = 400
        r.headers = {}
        r.text = "bad request"
        r.raise_for_status.side_effect = requests.HTTPError("400 Bad Request", response=r)
        return r

    monkeypatch.setattr(database.requests, "get", bad_request)
    monkeypatch.setattr(database.time, "sleep", lambda s: sleeps.append(s))

    res_400 = database._query_rest_api("https://example.org/bad", retry_waits=(0.5, 1.0))
    assert res_400["success"] is False
    assert calls == 1
    assert sleeps == []

    # Now verify Retry-After: nan falls back to default_wait and stale url_error resets on timeout.
    seq_calls = 0

    def flaky_then_timeout(*_args, **_kwargs):
        nonlocal seq_calls
        seq_calls += 1
        if seq_calls == 1:
            r = MagicMock()
            r.status_code = 503
            r.headers = {"Retry-After": "nan"}
            r.text = "stale-503-body"
            return r
        raise requests.Timeout("second attempt timed out")

    monkeypatch.setattr(database.requests, "get", flaky_then_timeout)
    res_timeout = database._query_rest_api("https://example.org/flaky", retry_waits=(0.75,))
    assert res_timeout["success"] is False
    assert sleeps == [0.75]
    assert res_timeout["response_url_error"] is None


def test_query_ncbi_database_posts_api_key_in_body_and_redacts_errors(monkeypatch):
    """FIX-04: NCBI E-utilities requests send API keys in POST body, never URL, and scrub keys from errors."""
    from biomni.tool import database

    secret_key = "ncbi-secret-token-xyz987"
    monkeypatch.setenv("NCBI_API_KEY", secret_key)
    monkeypatch.setenv("NCBI_EMAIL", "researcher@example.org")

    recorded: list[dict] = []

    def fake_post(endpoint, params=None, headers=None, data=None, json=None, timeout=None):
        recorded.append({"endpoint": endpoint, "params": params, "data": data, "timeout": timeout})
        r = MagicMock()
        if "esearch" in endpoint:
            r.status_code = 200
            r.headers = {}
            r.text = '{"esearchresult": {"count": "1", "idlist": ["12345"]}}'
            r.json.return_value = {"esearchresult": {"count": "1", "idlist": ["12345"]}}
            r.raise_for_status.return_value = None
        else:
            r.status_code = 400
            r.headers = {}
            r.text = f"Bad request for api_key={secret_key}"
            r.raise_for_status.side_effect = requests.HTTPError(f"400 Bad Request api_key={secret_key}", response=r)
        return r

    monkeypatch.setattr(database.requests, "post", fake_post)

    result = database._query_ncbi_database(database="clinvar", search_term="APOE", max_results=2)
    assert result["success"] is False
    assert len(recorded) == 2
    for call in recorded:
        assert secret_key not in call["endpoint"]
        assert call["params"] is None
        assert call["data"]["api_key"] == secret_key
        assert call["data"]["email"] == "researcher@example.org"
        assert call["timeout"] == database._REST_DEFAULT_TIMEOUT

    assert secret_key not in str(result.get("error", ""))
    assert secret_key not in str(result.get("response_text", ""))
    assert secret_key not in str(result.get("response_url_error", ""))
    assert "[REDACTED]" in str(result.get("error", ""))
    assert "[REDACTED]" in str(result.get("response_url_error", ""))


def test_scrub_secret_redacts_raw_and_url_encoded_forms():
    """FIX-04: _scrub_secret redacts raw, percent-encoded, and plus-encoded secret variants."""
    from biomni.tool import database

    secret = "tok+a/b=c d"
    text = (
        f"raw={secret} pct=https://api.test/?token=tok%2Ba%2Fb%3Dc%20d plus=https://api.test/?token=tok%2Ba%2Fb%3Dc+d"
    )
    cleaned = database._scrub_secret(text, secret)
    assert secret not in cleaned
    assert "tok%2Ba" not in cleaned
    assert cleaned.count("[REDACTED]") == 3


def test_execute_graphql_query_defaults_to_platform_v4_with_timeout_and_error_dict(monkeypatch):
    """FIX-04: execute_graphql_query defaults to Open Targets Platform v4, passes timeout, and returns error dict."""
    from biomni import utils

    captured: list[dict] = []

    def fake_post(url, json=None, headers=None, timeout=None):
        captured.append({"url": url, "json": json, "timeout": timeout})
        r = MagicMock()
        if len(captured) == 1:
            r.status_code = 200
            r.json.return_value = {"data": {"target": {"id": "ENSG00000130203"}}}
            r.text = '{"data": {}}'
        else:
            r.status_code = 502
            r.text = "Bad Gateway"
        return r

    monkeypatch.setattr(utils.requests, "post", fake_post)

    ok = utils.execute_graphql_query("query { target { id } }", {"id": "ENSG00000130203"})
    assert ok == {"data": {"target": {"id": "ENSG00000130203"}}}
    assert captured[0]["url"] == "https://api.platform.opentargets.org/api/v4/graphql"
    assert captured[0]["timeout"] == (10, 45)

    err = utils.execute_graphql_query("query { bad }", {})
    assert "error" in err
    assert "502" in err["error"]
    assert err["details"] == "Bad Gateway"


def test_jaspar_tfbs_uses_elixir_host_with_timeout(monkeypatch):
    """FIX-04: identify_transcription_factor_binding_sites queries jaspar.elixir.no with params and timeout."""
    pytest.importorskip("Bio.motifs")
    genetics = pytest.importorskip("biomni.tool.genetics")

    calls: list[dict] = []

    def fake_get(url, params=None, timeout=None):
        calls.append({"url": url, "params": params, "timeout": timeout})
        r = MagicMock()
        r.raise_for_status.return_value = None
        if url.endswith("/matrix/"):
            r.json.return_value = {"results": [{"matrix_id": "MA0099.3"}]}
        else:
            r.text = ">MA0099.3 FOS::JUN\n10 1 1 1\n1 10 1 1\n1 1 10 1\n1 1 1 10\n"
        return r

    monkeypatch.setattr(requests, "get", fake_get)

    log = genetics.identify_transcription_factor_binding_sites("ACGTTACGTT", "FOS::JUN", threshold=0.8)
    assert len(calls) == 2
    assert calls[0]["url"] == "https://jaspar.elixir.no/api/v1/matrix/"
    assert calls[0]["params"] == {"name": "FOS::JUN"}
    assert calls[1]["url"] == "https://jaspar.elixir.no/api/v1/matrix/MA0099.3.pfm"
    assert all(c["timeout"] == (10, 30) for c in calls)
    assert "MA0099.3" in log
    assert "Successfully retrieved PWM" in log
    assert "Error occurred during analysis" not in log


def test_annotate_celltype_scRNA_terminates_after_max_attempts(tmp_path, monkeypatch):
    """FIX-04: annotate_celltype_scRNA bounds LLM retries per cluster instead of spinning in while True."""
    import pandas as pd
    from langchain_core.runnables import RunnableLambda

    genomics = pytest.importorskip("biomni.tool.genomics")
    if importlib.util.find_spec("pyarrow") is None and importlib.util.find_spec("fastparquet") is None:
        pytest.skip("parquet engine not installed")

    class _FakeAdata:
        def __init__(self):
            self.obs = pd.DataFrame({"leiden": pd.Categorical(["0", "1", "0", "1"])})
            self.uns = {
                "rank_genes_groups": {
                    "names": {"0": ["APOE", "TREM2"], "1": ["GFAP", "AQP4"]},
                    "scores": {"0": [5.0, 4.0], "1": [6.0, 3.0]},
                }
            }

        def write(self, path, **_kwargs):
            pathlib.Path(path).write_text("mock h5ad")

    fake_adata = _FakeAdata()
    fake_scanpy = types.SimpleNamespace(
        read_h5ad=lambda _path: fake_adata,
        tl=types.SimpleNamespace(rank_genes_groups=lambda *_a, **_kw: None),
    )
    monkeypatch.setattr(genomics, "sc", fake_scanpy)

    # Create mock data_dir and data_lake files expected by annotate_celltype_scRNA
    (tmp_path / "sample.h5ad").write_text("placeholder")
    pd.DataFrame({"cell_type": ["microglia;astrocyte"]}).to_parquet(tmp_path / "czi_census_datasets_v4.parquet")

    invocations = 0

    def bad_llm(_prompt_val):
        nonlocal invocations
        invocations += 1
        return "not_in_ontology; 0.4; guessed label"

    monkeypatch.setattr(genomics, "get_llm", lambda *_a, **_kw: RunnableLambda(bad_llm))

    log = genomics.annotate_celltype_scRNA(
        adata_filename="sample.h5ad",
        data_dir=str(tmp_path),
        data_info="human cortex",
        data_lake_path=str(tmp_path),
        cluster="leiden",
        llm="gpt-4.1",
        max_attempts=2,
    )

    assert invocations == 4  # 2 clusters * 2 max_attempts
    assert "did not match cell ontology after 2 attempt(s)" in log
    assert list(fake_adata.obs["cell_type"]) == ["not_in_ontology"] * 4


def test_annotate_celltype_scRNA_handles_list_content_empty_label_and_unparseable(tmp_path, monkeypatch):
    """FIX-04: list-typed AIMessage content parses cleanly and empty/unparseable output falls back to 'unknown'."""
    import pandas as pd
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    genomics = pytest.importorskip("biomni.tool.genomics")
    if importlib.util.find_spec("pyarrow") is None and importlib.util.find_spec("fastparquet") is None:
        pytest.skip("parquet engine not installed")

    class _FakeAdata:
        def __init__(self):
            self.obs = pd.DataFrame({"leiden": pd.Categorical(["0", "1"])})
            self.uns = {
                "rank_genes_groups": {
                    "names": {"0": ["APOE", "TREM2"], "1": ["GFAP", "AQP4"]},
                    "scores": {"0": [5.0, 4.0], "1": [6.0, 3.0]},
                }
            }

        def write(self, path, **_kwargs):
            pathlib.Path(path).write_text("mock h5ad")

    fake_adata = _FakeAdata()
    fake_scanpy = types.SimpleNamespace(
        read_h5ad=lambda _path: fake_adata,
        tl=types.SimpleNamespace(rank_genes_groups=lambda *_a, **_kw: None),
    )
    monkeypatch.setattr(genomics, "sc", fake_scanpy)
    (tmp_path / "sample.h5ad").write_text("placeholder")
    pd.DataFrame({"cell_type": ["microglia;astrocyte"]}).to_parquet(tmp_path / "czi_census_datasets_v4.parquet")

    # Cluster 0 gets list-typed AIMessage matching ontology; cluster 1 gets empty label then unparseable text.
    replies = iter(
        [
            AIMessage(
                content=[
                    {"type": "thinking", "thinking": "checking markers"},
                    {"type": "text", "text": "microglia; 0.95; APOE and TREM2"},
                ]
            ),
            AIMessage(content="; 0.4; missing label"),
            AIMessage(content="no semicolons at all"),
        ]
    )
    monkeypatch.setattr(genomics, "get_llm", lambda *_a, **_kw: RunnableLambda(lambda _x: next(replies)))

    genomics.annotate_celltype_scRNA(
        adata_filename="sample.h5ad",
        data_dir=str(tmp_path),
        data_info="human cortex",
        data_lake_path=str(tmp_path),
        cluster="leiden",
        llm="claude-sonnet-4-5",
        max_attempts=2,
    )
    assert list(fake_adata.obs["cell_type"]) == ["microglia", "unknown"]
