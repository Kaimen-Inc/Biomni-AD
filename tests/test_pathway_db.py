"""Behavioral tests for license-clean pathway search (TOOL-01: query_pathway_db + query_kegg shim)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests
from biomni.tool import database


@pytest.fixture(autouse=True)
def _reset_wikipathways_cache(monkeypatch):
    monkeypatch.setattr(database, "_wikipathways_cache", None)


def _mock_response(status_code: int, payload=None, text: str = ""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = {}
    resp.text = text
    if payload is not None:
        resp.json.return_value = payload
    else:
        resp.json.side_effect = ValueError("not json")
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}", response=resp)
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_query_pathway_db_combines_reactome_wikipathways_and_quickgo(monkeypatch):
    requested_urls: list[str] = []

    def fake_get(url, params=None, headers=None, timeout=None):
        requested_urls.append(url)
        assert "kegg.jp" not in url
        assert timeout == database._REST_DEFAULT_TIMEOUT
        if "reactome.org/ContentService/search/query" in url:
            assert params["query"] == "microglial activation"
            assert params["species"] == "Homo sapiens"
            return _mock_response(
                200,
                {
                    "results": [
                        {
                            "entries": [
                                {
                                    "stId": "R-HSA-168249",
                                    "name": "<span class='highlighting'>Microglial</span> &amp; innate immune signaling",
                                    "species": ["Homo sapiens"],
                                    "summation": "Signaling in <b>microglia</b> (&beta;-amyloid response).",
                                }
                            ]
                        }
                    ]
                },
            )
        if "wikipathways.org/json/findPathwaysByText.json" in url:
            return _mock_response(
                200,
                {
                    "pathwayInfo": [
                        {
                            "id": "WP3937",
                            "name": "Microglia pathogen phagocytosis pathway",
                            "species": "Homo sapiens",
                            "description": "TREM2 and TYROBP signaling in microglial activation.",
                            "datanodes": "TREM2, TYROBP, APOE, SYK",
                            "url": "https://www.wikipathways.org/pathways/WP3937.html",
                        },
                        {
                            "id": "WP9999",
                            "name": "Mouse microglial activation",
                            "species": "Mus musculus",
                            "description": "Different species should be filtered out.",
                            "datanodes": "Trem2",
                        },
                    ]
                },
            )
        if "ebi.ac.uk/QuickGO/services/ontology/go/search" in url:
            return _mock_response(
                200,
                {
                    "results": [
                        {
                            "id": "GO:0001774",
                            "name": "microglial cell activation",
                            "aspect": "biological_process",
                            "isObsolete": False,
                            "definition": {"text": "Activation of microglia in response to CNS injury."},
                        },
                        {
                            "id": "GO:0099999",
                            "name": "obsolete microglial term",
                            "aspect": "biological_process",
                            "isObsolete": True,
                        },
                    ]
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(database.requests, "get", fake_get)

    res = database.query_pathway_db("microglial activation", species="Homo sapiens", include_genes=False)
    assert res["success"] is True
    assert res["errors"] == {}
    assert res["sources_queried"] == ["reactome", "wikipathways", "quickgo"]
    assert res["count"] == 3

    by_source = {item["source"]: item for item in res["pathways"]}
    assert set(by_source) == {"reactome", "wikipathways", "quickgo"}
    assert by_source["reactome"]["id"] == "R-HSA-168249"
    assert by_source["reactome"]["name"] == "Microglial & innate immune signaling"
    assert by_source["reactome"]["description"] == "Signaling in microglia (\u03b2-amyloid response)."
    assert by_source["reactome"]["license"] == "CC0"
    assert "<span" not in by_source["reactome"]["name"]
    assert "<b>" not in by_source["reactome"]["description"]

    assert by_source["wikipathways"]["id"] == "WP3937"
    assert by_source["wikipathways"]["species"] == "Homo sapiens"
    assert by_source["wikipathways"]["license"] == "CC0"

    assert by_source["quickgo"]["id"] == "GO:0001774"
    assert by_source["quickgo"]["license"] == "CC BY 4.0"


def test_query_pathway_db_direct_ids_auto_narrow_and_include_genes(monkeypatch):
    seen_urls: list[str] = []

    def fake_get(url, params=None, headers=None, timeout=None):
        seen_urls.append(url)
        if url.endswith("/data/query/R-HSA-70171"):
            return _mock_response(
                200,
                {
                    "stId": "R-HSA-70171",
                    # Test list-valued Reactome name fallback when displayName is omitted.
                    "name": ["Glycolysis &amp; glucose metabolism"],
                    "speciesName": "Homo sapiens",
                    "summation": [{"text": "Conversion of glucose to pyruvate."}],
                },
            )
        if url.endswith("/data/participants/R-HSA-70171/referenceEntities"):
            return _mock_response(
                200,
                [
                    {"geneName": ["HK1", "HK2"]},
                    {"geneName": ["PFKM"]},
                ],
            )
        if "wikipathways.org/json/findPathwaysByText.json" in url:
            return _mock_response(
                200,
                {
                    "pathwayInfo": [
                        {
                            "id": "WP534",
                            "name": "Glycolysis and gluconeogenesis",
                            "species": "Homo sapiens",
                            "description": "Core glucose catabolism pathway.",
                            "datanodes": "HK1, GAPDH, PKM",
                            "url": "https://www.wikipathways.org/pathways/WP534.html",
                        }
                    ]
                },
            )
        if url.endswith("/ontology/go/terms/GO:0006096"):
            return _mock_response(
                200,
                {
                    "results": [
                        {
                            "id": "GO:0006096",
                            "name": "glycolytic process",
                            "aspect": "biological_process",
                            "isObsolete": False,
                            "definition": {"text": "Chemical reactions breaking down glucose."},
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(database.requests, "get", fake_get)

    # Default sources=None auto-narrows direct IDs to the owning database without cross-source calls.
    r_hit = database.query_pathway_db("R-HSA-70171", include_genes=True)
    assert r_hit["success"] is True
    assert r_hit["sources_queried"] == ["reactome"]
    assert r_hit["pathways"][0]["id"] == "R-HSA-70171"
    assert r_hit["pathways"][0]["name"] == "Glycolysis & glucose metabolism"
    assert r_hit["pathways"][0]["genes"] == ["HK1", "HK2", "PFKM"]

    wp_hit = database.query_pathway_db("WP534", include_genes=True)
    assert wp_hit["success"] is True
    assert wp_hit["sources_queried"] == ["wikipathways"]
    assert wp_hit["pathways"][0]["id"] == "WP534"
    assert wp_hit["pathways"][0]["genes"] == ["HK1", "GAPDH", "PKM"]

    go_hit = database.query_pathway_db("GO:0006096")
    assert go_hit["success"] is True
    assert go_hit["sources_queried"] == ["quickgo"]
    assert go_hit["pathways"][0]["id"] == "GO:0006096"


def test_query_pathway_db_reactome_404_json_messages_vs_500_containing_404(monkeypatch):
    monkeypatch.setattr(database.time, "sleep", lambda _s: None)

    def fake_get(url, params=None, headers=None, timeout=None):
        if "search/query" in url and params and params.get("query") == "no_such_pathway_xyz":
            # Real Reactome zero-hit response: HTTP 404 with JSON {"messages": [...]} (no "404" in error text).
            return _mock_response(
                404,
                {"code": 404, "reason": "Not Found", "messages": ["No entries found for query: no_such_pathway_xyz"]},
            )
        if url.endswith("/data/query/R-HSA-1404"):
            # HTTP 500 on an ID containing "404" must NOT be mistaken for a 404 empty hit.
            return _mock_response(500, {"message": "Internal failure while reading R-HSA-1404"})
        if url.endswith("/data/query/R-HSA-999999"):
            return _mock_response(404, {"code": 404, "messages": ["No entry found"]})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(database.requests, "get", fake_get)

    empty_search = database.query_pathway_db("no_such_pathway_xyz", sources=["reactome"])
    assert empty_search["success"] is True
    assert empty_search["count"] == 0
    assert empty_search["errors"] == {}

    missing_id = database.query_pathway_db("R-HSA-999999", sources=["reactome"])
    assert missing_id["success"] is True
    assert missing_id["count"] == 0
    assert missing_id["errors"] == {}

    server_err = database.query_pathway_db("R-HSA-1404", sources=["reactome"])
    assert server_err["success"] is False
    assert "reactome" in server_err["errors"]


def test_query_pathway_db_partial_and_total_failures(monkeypatch):
    monkeypatch.setattr(database.time, "sleep", lambda _s: None)

    def partial_get(url, params=None, headers=None, timeout=None):
        if "reactome.org" in url:
            raise requests.Timeout("reactome timed out")
        if "QuickGO" in url:
            return _mock_response(
                200,
                {"results": [{"id": "GO:0006096", "name": "glycolytic process", "isObsolete": False}]},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(database.requests, "get", partial_get)
    partial = database.query_pathway_db("glycolysis", sources=["reactome", "quickgo"])
    assert partial["success"] is True
    assert partial["count"] == 1
    assert "reactome" in partial["errors"]
    assert "quickgo" not in partial["errors"]

    def all_down(url, params=None, headers=None, timeout=None):
        raise requests.ConnectionError("network unreachable")

    monkeypatch.setattr(database.requests, "get", all_down)
    down = database.query_pathway_db("glycolysis", sources=["reactome", "quickgo"])
    assert down["success"] is False
    assert set(down["errors"]) == {"reactome", "quickgo"}


def test_query_pathway_db_validation():
    empty = database.query_pathway_db("   ")
    assert empty["success"] is False
    assert "non-empty" in empty["error"]

    non_str = database.query_pathway_db(None)  # type: ignore[arg-type]
    assert non_str["success"] is False

    bad_limit = database.query_pathway_db("glycolysis", max_results="ten")  # type: ignore[arg-type]
    assert bad_limit["success"] is False
    assert "max_results" in bad_limit["error"]

    bool_limit = database.query_pathway_db("glycolysis", max_results=True)  # type: ignore[arg-type]
    assert bool_limit["success"] is False

    bad_src = database.query_pathway_db("glycolysis", sources=["kegg"])
    assert bad_src["success"] is False
    assert "Unsupported pathway source" in bad_src["error"]

    non_str_src = database.query_pathway_db("glycolysis", sources=[123])  # type: ignore[list-item]
    assert non_str_src["success"] is False
    assert "Unsupported pathway source" in non_str_src["error"]
    assert "123" in non_str_src["error"]


def test_wikipathways_dict_datanodes_haystack_ignores_dict_keys(monkeypatch):
    database._wikipathways_cache = None

    def fake_get(url, params=None, headers=None, timeout=None):
        return _mock_response(
            200,
            {
                "pathwayInfo": [
                    {
                        "id": "WP999",
                        "name": "Lipid Metabolism",
                        "species": "Homo sapiens",
                        "description": "Cholesterol transport",
                        "datanodes": [{"symbol": "APOE"}, {"name": "ABCA1"}],
                    }
                ]
            },
        )

    monkeypatch.setattr(database.requests, "get", fake_get)
    no_hit = database.query_pathway_db("symbol", sources=["wikipathways"])
    assert no_hit["success"] is True
    assert no_hit["count"] == 0

    gene_hit = database.query_pathway_db("APOE", sources=["wikipathways"], include_genes=True)
    assert gene_hit["success"] is True
    assert gene_hit["count"] == 1
    assert gene_hit["pathways"][0]["genes"] == ["APOE", "ABCA1"]


def test_query_kegg_deprecated_shim_redirects_without_hitting_kegg(monkeypatch):
    seen_urls: list[str] = []

    def fake_get(url, params=None, headers=None, timeout=None):
        seen_urls.append(url)
        assert "kegg.jp" not in url, "query_kegg shim must never contact rest.kegg.jp"
        if "reactome.org" in url:
            return _mock_response(
                200,
                {
                    "results": [
                        {"entries": [{"stId": "R-HSA-70171", "name": "Glycolysis", "species": ["Homo sapiens"]}]}
                    ]
                },
            )
        if "wikipathways.org" in url:
            return _mock_response(200, {"pathwayInfo": []})
        if "QuickGO" in url:
            return _mock_response(200, {"results": []})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(database.requests, "get", fake_get)

    with pytest.warns(DeprecationWarning, match="query_pathway_db"):
        missing = database.query_kegg(None, None)
    assert missing["success"] is False
    assert missing["deprecated"] is True
    assert missing["replacement"] == "query_pathway_db"

    with pytest.warns(DeprecationWarning, match="query_pathway_db"):
        blank = database.query_kegg("   ", None)
    assert blank["success"] is False
    assert blank["deprecated"] is True
    assert not seen_urls, "whitespace-only query_kegg prompt must not trigger network queries"

    with pytest.warns(DeprecationWarning, match="query_pathway_db"):
        res = database.query_kegg("glycolysis")

    assert res["deprecated"] is True
    assert res["replacement"] == "query_pathway_db"
    assert res["success"] is True
    assert res["pathways"][0]["id"] == "R-HSA-70171"
    assert seen_urls and all("kegg.jp" not in u for u in seen_urls)

    with pytest.warns(DeprecationWarning, match="query_pathway_db"):
        concise = database.query_kegg("glycolysis", verbose=False)
    assert concise["deprecated"] is True
    assert concise["replacement"] == "query_pathway_db"
    assert "notice" in concise
    assert "result" in concise

    with pytest.warns(DeprecationWarning, match="query_pathway_db"):
        ep_res = database.query_kegg(prompt=None, endpoint="find/pathway/glycolysis")
    assert ep_res["deprecated"] is True
    assert ep_res["query"] == "glycolysis"
