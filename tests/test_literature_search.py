"""Tests for the literature and web search tools: a search that could not be made says so.

An empty string, or "no papers found", reads to the agent as "nothing exists on
this", and it carried on as if it had searched. Unconfigured web search backends,
arXiv HTTP 406 throttling, Semantic Scholar HTTP 429 rate limits, and NCBI rate
limits all have to come back as a clear sentence saying the search did not happen.

PubMed results have to be whole, too: titles and abstracts used to be cut at
their first inline markup, and one book chapter among the results failed the
whole search.
"""

from __future__ import annotations

import json
import logging
import sys
import types
from types import SimpleNamespace

import pytest
import requests
from biomni import credentials

literature = pytest.importorskip("biomni.tool.literature")

# A real export.arxiv.org response, trimmed to two entries with short summaries.
# The first title keeps the line break arXiv puts in long titles.
ARXIV_FEED = b"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom"
      xmlns="http://www.w3.org/2005/Atom">
  <opensearch:totalResults>379</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/2010.07473v1</id>
    <title>Modeling Microglia Activation and Inflammation-Based
  Neuroprotectant Strategies During Ischemic Stroke</title>
    <summary>Neural inflammation immediately follows the onset of ischemic stroke.</summary>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/1802.04156v1</id>
    <title>The Coupled TuFF-BFF Algorithm for Automatic 3D Segmentation of Microglia</title>
    <summary>We propose an automatic 3D segmentation algorithm for images of microglia.</summary>
  </entry>
</feed>
"""
EMPTY_FEED = b"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>arXiv Query</title></feed>
"""
# export.arxiv.org's answer to "TREM2 AND (microglia", as it sent it, with HTTP 400.
ARXIV_REFUSAL = b"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns="http://www.w3.org/2005/Atom">
  <id>https://arxiv.org/</id>
  <title>arXiv Search Results</title>
  <updated>2026-09-28T12:22:04Z</updated>
  <opensearch:itemsPerPage>1</opensearch:itemsPerPage>
  <opensearch:totalResults>1</opensearch:totalResults>
  <opensearch:startIndex>0</opensearch:startIndex>
  <entry>
    <id>https://arxiv.org/api/errors</id>
    <title>Error</title>
    <updated>2026-09-28T12:22:04Z</updated>
    <link href="https://arxiv.org/api/errors" rel="alternate" type="text/html"/>
    <summary>Invalid query string: 'all:TREM2 AND (all:microglia'</summary>
    <author>
      <name>arXiv api core</name>
    </author>
  </entry>
</feed>
"""


class FakeClock:
    """Stands in for the time module: sleeping moves the clock, instantly."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self):
        return self.now

    def time(self):
        return self.now

    def sleep(self, seconds):
        if seconds > 0:
            self.sleeps.append(seconds)
            self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(literature, "time", fake)
    monkeypatch.setattr(literature, "_arxiv_last_request", 0.0)
    monkeypatch.setattr(literature, "_arxiv_resting_until", 0.0)
    return fake


@pytest.fixture
def arxiv(monkeypatch, clock):
    """A scripted export.arxiv.org: each request gets the next answer in ``answers``."""
    pytest.importorskip("feedparser")
    server = SimpleNamespace(answers=[], requests=[])

    def fake_get(url, params=None, headers=None, timeout=None):
        server.requests.append({"url": url, "params": params, "headers": headers, "timeout": timeout, "at": clock.now})
        answer = server.answers.pop(0) if len(server.answers) > 1 else server.answers[0]
        if isinstance(answer, Exception):
            raise answer
        status, content = answer
        return SimpleNamespace(status_code=status, content=content)

    monkeypatch.setattr(literature.requests, "get", fake_get)
    return server


def test_arxiv_results_are_titles_and_summaries(arxiv):
    arxiv.answers = [(200, ARXIV_FEED)]

    out = literature.query_arxiv("TREM2 microglia", max_papers=2)

    assert out == (
        "Title: Modeling Microglia Activation and Inflammation-Based Neuroprotectant Strategies During Ischemic Stroke\n"
        "Summary: Neural inflammation immediately follows the onset of ischemic stroke.\n\n"
        "Title: The Coupled TuFF-BFF Algorithm for Automatic 3D Segmentation of Microglia\n"
        "Summary: We propose an automatic 3D segmentation algorithm for images of microglia."
    )
    (sent,) = arxiv.requests
    assert sent["url"] == "https://export.arxiv.org/api/query"
    assert sent["params"]["search_query"] == "TREM2 microglia"
    assert sent["params"]["max_results"] == 2
    assert sent["headers"]["Accept"] == "application/atom+xml"
    assert sent["timeout"], "a request without a timeout can hold the code step forever"


def test_arxiv_with_no_matches_says_so(arxiv):
    arxiv.answers = [(200, EMPTY_FEED)]

    assert literature.query_arxiv("nothing matches this") == "No papers found on arXiv."


def test_a_throttled_arxiv_request_is_retried_after_growing_waits(arxiv, clock):
    arxiv.answers = [(406, b""), (406, b""), (200, ARXIV_FEED)]

    out = literature.query_arxiv("TREM2 microglia", max_papers=2)

    assert out.startswith("Title: Modeling Microglia Activation")
    assert len(arxiv.requests) == 3
    assert [s for s in clock.sleeps if s in literature._ARXIV_RETRY_WAITS_S] == [5.0, 10.0]


def test_an_arxiv_that_keeps_throttling_is_reported_not_returned_empty(arxiv, caplog):
    arxiv.answers = [(406, b"")]

    with caplog.at_level(logging.WARNING, logger="biomni.tool.literature"):
        out = literature.query_arxiv("TREM2 microglia")

    assert out.startswith("arXiv search is unavailable: arXiv answered HTTP 406")
    assert "throttling" in out
    assert "on the last of 4 tries over 35 seconds" in out
    assert "This is not an empty result" in out
    assert "query_pubmed()" in out
    assert len(arxiv.requests) == 4
    assert "arXiv search unavailable" in caplog.text


def test_arxiv_is_left_alone_for_a_while_once_it_keeps_throttling(arxiv, clock):
    arxiv.answers = [(406, b"")]
    literature.query_arxiv("TREM2 microglia")
    assert len(arxiv.requests) == 4

    # Straight after, no request at all: the same answer, without the waits.
    out = literature.query_arxiv("APOE4 astrocytes")
    assert "not asked again" in out
    assert out.startswith("arXiv search is unavailable")
    assert len(arxiv.requests) == 4

    # Once the rest is over, arXiv is asked again.
    clock.now += literature._ARXIV_REST_S
    arxiv.answers = [(200, ARXIV_FEED)]
    assert literature.query_arxiv("APOE4 astrocytes").startswith("Title: ")
    assert len(arxiv.requests) == 5


def test_an_arxiv_refusal_that_is_not_throttling_is_not_retried(arxiv, clock):
    arxiv.answers = [(400, b"")]

    out = literature.query_arxiv("ti:")

    assert out.startswith("arXiv search is unavailable: arXiv answered HTTP 400.")
    assert "throttling" not in out
    assert len(arxiv.requests) == 1
    # Not throttled, so the next call asks arXiv again straight away.
    literature.query_arxiv("ti:")
    assert len(arxiv.requests) == 2


def test_arxiv_explains_a_query_it_refused(arxiv, caplog):
    # The fix is to the query, so the agent reads arXiv's reason, not "try later".
    arxiv.answers = [(400, ARXIV_REFUSAL)]

    with caplog.at_level(logging.WARNING, logger="biomni.tool.literature"):
        out = literature.query_arxiv("TREM2 AND (microglia")

    assert out == (
        "arXiv refused the query: Invalid query string: 'all:TREM2 AND (all:microglia'. "
        "Correct the query and search again."
    )
    assert len(arxiv.requests) == 1
    assert "search unavailable" not in caplog.text, "a malformed query is not the operator's to fix"


def test_arxiv_connection_errors_are_retried(arxiv):
    arxiv.answers = [requests.ConnectionError("reset by peer"), (200, ARXIV_FEED)]

    assert literature.query_arxiv("TREM2 microglia").startswith("Title: ")
    assert len(arxiv.requests) == 2


def test_an_arxiv_that_cannot_be_reached_is_reported_and_left_alone(arxiv):
    # What a deployment whose egress does not allow export.arxiv.org sees.
    arxiv.answers = [requests.ConnectionError("Failed to resolve 'export.arxiv.org'")]

    out = literature.query_arxiv("TREM2 microglia")

    assert out.startswith(
        "arXiv search is unavailable: the request failed (ConnectionError: Failed to resolve 'export.arxiv.org'), "
        "on the last of 4 tries over 35 seconds."
    )
    assert len(arxiv.requests) == 4
    # The next call answers at once, instead of waiting out the retries again.
    assert "not asked again" in literature.query_arxiv("APOE4 astrocytes")
    assert len(arxiv.requests) == 4


def test_arxiv_requests_are_spaced_across_calls(arxiv, clock):
    # arXiv asks for at most one request every three seconds - across every
    # chat in the process, not only within one call.
    arxiv.answers = [(200, ARXIV_FEED)]

    literature.query_arxiv("TREM2 microglia")
    literature.query_arxiv("APOE4 astrocytes")

    first, second = arxiv.requests
    assert second["at"] - first["at"] >= literature._ARXIV_SPACING_S


@pytest.fixture
def clean_search_env(monkeypatch, clock):
    """Clear web and academic search env vars and reset rate-limit clocks."""
    for name in (
        "BIOMNI_WEB_SEARCH_PROVIDER",
        "TAVILY_API_KEY",
        "BRAVE_API_KEY",
        "EXA_API_KEY",
        "SERPER_API_KEY",
        "SEARXNG_URL",
        "BIOMNI_SEARXNG_URL",
        "SEARXNG_API_KEY",
        "OPENALEX_API_KEY",
        "SEMANTIC_SCHOLAR_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(literature, "_openalex_next_start", 0.0)
    monkeypatch.setattr(literature, "_epmc_next_start", 0.0)
    monkeypatch.setattr(literature, "_s2_next_start", 0.0)
    monkeypatch.setattr(literature, "_s2_resting_until", 0.0)
    return clock


def test_search_web_reports_unavailable_when_no_provider_configured(clean_search_env, caplog):
    with caplog.at_level(logging.WARNING, logger="biomni.tool.literature"):
        out = literature.search_web("TREM2 microglia")

    assert out.startswith("Web search is unavailable: no web search provider is configured")
    assert "This is not an empty result" in out
    assert "query_academic_papers()" in out
    assert "Web search unavailable" in caplog.text


def test_search_web_tavily_sends_bearer_header_and_formats_results(clean_search_env, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-secret-123")
    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured.update({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return FakeResponse(
            200,
            {
                "results": [
                    {
                        "title": "TREM2 in microglia",
                        "url": "https://example.org/trem2",
                        "content": "A   review of\nTREM2 signalling.",
                    }
                ]
            },
        )

    monkeypatch.setattr(literature.requests, "post", fake_post)

    out = literature.search_web(
        "TREM2 microglia",
        num_results=3,
        topic="news",
        include_domains=["nature.com"],
    )
    assert out == "Title: TREM2 in microglia\nURL: https://example.org/trem2\nSnippet: A review of TREM2 signalling."
    assert captured["url"] == "https://api.tavily.com/search"
    assert captured["headers"]["Authorization"] == "Bearer tvly-secret-123"
    assert "api_key" not in captured["json"]
    assert captured["json"]["include_domains"] == ["nature.com"]
    assert captured["json"]["topic"] == "news"
    assert captured["timeout"] == literature._WEB_SEARCH_TIMEOUT_S


def test_search_web_brave_exa_serper_and_searxng(clean_search_env, monkeypatch):
    # Brave (GET + X-Subscription-Token)
    monkeypatch.setenv("BRAVE_API_KEY", "brave-key-1")
    seen_get = []
    seen_post = []

    def fake_get(url, params=None, headers=None, timeout=None, allow_redirects=None):
        seen_get.append(
            {
                "url": url,
                "params": params,
                "headers": headers,
                "timeout": timeout,
                "allow_redirects": allow_redirects,
            }
        )
        if "api.search.brave.com" in url:
            return FakeResponse(
                200,
                {
                    "web": {
                        "results": [{"title": "Brave hit", "url": "https://b.test/1", "description": "Brave snippet"}]
                    }
                },
            )
        if "searx.internal" in url:
            assert allow_redirects is False
            return FakeResponse(
                200,
                {"results": [{"title": "SearX hit", "url": "https://s.test/1", "content": "SearX snippet"}]},
            )
        raise AssertionError(f"Unexpected GET {url}")

    def fake_post(url, json=None, headers=None, timeout=None):
        seen_post.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        if "api.exa.ai" in url:
            return FakeResponse(
                200,
                {"results": [{"title": "Exa hit", "url": "https://e.test/1", "highlights": ["Exa highlight"]}]},
            )
        if "google.serper.dev" in url:
            return FakeResponse(
                200,
                {"organic": [{"title": "Serper hit", "link": "https://p.test/1", "snippet": "Serper snippet"}]},
            )
        raise AssertionError(f"Unexpected POST {url}")

    monkeypatch.setattr(literature.requests, "get", fake_get)
    monkeypatch.setattr(literature.requests, "post", fake_post)

    assert "Brave hit" in literature.search_web("APOE4", provider="brave")
    assert seen_get[-1]["headers"]["X-Subscription-Token"] == "brave-key-1"

    monkeypatch.setenv("EXA_API_KEY", "exa-key-2")
    assert "Exa highlight" in literature.search_web("APOE4", provider="exa")
    assert seen_post[-1]["headers"]["x-api-key"] == "exa-key-2"

    monkeypatch.setenv("SERPER_API_KEY", "serper-key-3")
    assert "Serper snippet" in literature.search_web("APOE4", provider="serper")
    assert seen_post[-1]["headers"]["X-API-KEY"] == "serper-key-3"

    monkeypatch.setenv("SEARXNG_URL", "https://searx.internal")
    monkeypatch.setenv("SEARXNG_API_KEY", "searx-tok-4")
    assert "SearX snippet" in literature.search_web("APOE4", provider="searxng")
    assert seen_get[-1]["headers"]["Authorization"] == "Bearer searx-tok-4"


def test_search_web_retries_429_and_scrubs_secret_on_error(clean_search_env, monkeypatch):
    secret = "tvly-topsecret-999"
    monkeypatch.setenv("TAVILY_API_KEY", secret)
    attempts = 0

    def flaky_post(url, json=None, headers=None, timeout=None):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return FakeResponse(429, {"error": f"rate limited {secret}"})
        raise requests.ConnectionError(f"failed with token {secret}")

    monkeypatch.setattr(literature.requests, "post", flaky_post)
    out = literature.search_web("amyloid")
    assert attempts == 3
    assert out.startswith("Web (tavily) search is unavailable:")
    assert secret not in out
    assert "[REDACTED]" in out


def test_merge_academic_papers_does_not_merge_conflicting_dois_or_pmids_with_same_title():
    p1 = {"title": "Editorial", "doi": "10.1000/aaa", "pmid": "111", "sources": ["openalex"], "abstract": "A"}
    p2 = {"title": "Editorial", "doi": "10.1000/bbb", "pmid": "222", "sources": ["europe_pmc"], "abstract": "B"}
    p3 = {"title": "Editorial", "doi": "", "pmid": "", "sources": ["semantic_scholar"], "abstract": "Longer A"}
    merged = literature._merge_academic_papers([[p1], [p2], [p3]], max_papers=10, sort="relevance")
    assert len(merged) == 2
    assert {m["doi"] for m in merged} == {"10.1000/aaa", "10.1000/bbb"}
    assert "semantic_scholar" in merged[0]["sources"]


def test_query_academic_papers_rejects_non_string_sources(clean_search_env):
    out = literature.query_academic_papers("TREM2", sources=[123])  # type: ignore[list-item]
    assert "Unsupported academic source" in out
    assert "123" in out


def test_search_google_deprecated_shim_redirects_without_googlesearch(clean_search_env, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-key")
    monkeypatch.setitem(sys.modules, "googlesearch", None)
    monkeypatch.setattr(
        literature.requests,
        "post",
        lambda *_a, **_kw: FakeResponse(
            200,
            {"results": [{"title": "Clean web result", "url": "https://clean.test", "content": "No scraper used"}]},
        ),
    )
    with pytest.warns(DeprecationWarning, match="search_web"):
        out = literature.search_google("TREM2 microglia", num_results=2)
    assert "Clean web result" in out
    assert "No scraper used" in out


def test_query_academic_papers_merges_and_deduplicates_openalex_and_europe_pmc(clean_search_env, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "oa-key-123")
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        if "api.openalex.org/works" in url:
            assert headers["Authorization"] == "Bearer oa-key-123"
            assert params["filter"] == "from_publication_date:2020-01-01"
            return FakeResponse(
                200,
                {
                    "results": [
                        {
                            "id": "https://openalex.org/W1",
                            "doi": "https://doi.org/10.1084/JEM.20160123",
                            "title": "TREM2 regulates microglial response to amyloid",
                            "publication_year": 2021,
                            "cited_by_count": 150,
                            "primary_location": {"source": {"display_name": "J Exp Med"}},
                            "authorships": [{"author": {"display_name": "Jane Doe"}}],
                            "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/33445566"},
                            "abstract_inverted_index": {
                                "TREM2": [0],
                                "controls": [1],
                                "microglial": [2],
                                "phagocytosis.": [3],
                            },
                        },
                        {
                            "id": "https://openalex.org/W2",
                            "doi": "https://doi.org/10.1038/s41586-022-00001-x",
                            "title": "Single-nucleus atlas of Alzheimer cortex",
                            "publication_year": 2022,
                            "cited_by_count": 320,
                            "primary_location": {"source": {"display_name": "Nature"}},
                            "authorships": [{"author": {"display_name": "Alex Smith"}}],
                            "abstract_inverted_index": {"Human": [0], "cortex": [1], "atlas.": [2]},
                        },
                    ]
                },
            )
        if "ebi.ac.uk/europepmc/webservices/rest/search" in url:
            assert "PUB_YEAR:[2020 TO 2100]" in params["query"]
            return FakeResponse(
                200,
                {
                    "resultList": {
                        "result": [
                            {
                                # Same DOI as OpenAlex W1 (different case) -> must deduplicate and keep richer abstract!
                                "title": "<i>TREM2</i> regulates microglial response to amyloid",
                                "doi": "10.1084/jem.20160123",
                                "pmid": "33445566",
                                "pubYear": "2021",
                                "journalTitle": "J Exp Med",
                                "citedByCount": 180,
                                "authorString": "Doe J, Roe R.",
                                "abstractText": "TREM2 controls microglial phagocytosis of amyloid beta plaques in vivo.",
                            },
                            {
                                "title": "APOE4 lipid droplet microglia preprint",
                                "source": "PPR",
                                "id": "PPR777",
                                "pubYear": "2024",
                                "citedByCount": 12,
                                "authorString": "Lee K.",
                                "abstractText": "Preprint findings on APOE4 microglia.",
                            },
                        ]
                    }
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(literature.requests, "get", fake_get)

    out = literature.query_academic_papers("TREM2 microglia", max_papers=5, year_from=2020, sort="citations")
    # Default without SEMANTIC_SCHOLAR_API_KEY queries OpenAlex + Europe PMC only.
    assert len(calls) == 2
    assert "TREM2 regulates microglial response to amyloid" in out
    assert out.count("TREM2 regulates microglial response to amyloid") == 1
    assert "Sources: OpenAlex, Europe PMC" in out
    assert "Citations: 180" in out
    assert "phagocytosis of amyloid beta plaques in vivo." in out
    # Sorted by citations descending -> Nature 320 comes before J Exp Med 180.
    assert out.index("Single-nucleus atlas of Alzheimer cortex") < out.index("TREM2 regulates microglial response")
    assert "APOE4 lipid droplet microglia preprint" in out


def test_query_academic_papers_semantic_scholar_enabled_when_keyed_and_rests_on_429(clean_search_env, monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "s2-key-abc")
    s2_calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        if "api.semanticscholar.org" in url:
            s2_calls.append({"headers": headers, "params": params})
            return FakeResponse(429, {"message": "rate limited"})
        if "api.openalex.org" in url:
            return FakeResponse(200, {"results": []})
        if "europepmc" in url:
            return FakeResponse(200, {"resultList": {"result": []}})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(literature.requests, "get", fake_get)

    out1 = literature.query_academic_papers("TREM2", sources=["semantic_scholar"])
    assert out1.startswith("Academic paper search is unavailable:")
    assert len(s2_calls) == 3  # 1 initial + 2 retries
    assert s2_calls[0]["headers"]["x-api-key"] == "s2-key-abc"

    # Immediate follow-up hits the rest window without issuing extra HTTP requests.
    out2 = literature.query_academic_papers("APOE4", sources=["semantic_scholar"])
    assert "not asked again" in out2
    assert len(s2_calls) == 3


def test_query_scholar_deprecated_shim_redirects_without_scholarly(clean_search_env, monkeypatch):
    monkeypatch.setitem(sys.modules, "scholarly", None)

    def fake_get(url, params=None, headers=None, timeout=None):
        if "api.openalex.org" in url:
            return FakeResponse(
                200,
                {
                    "results": [
                        {
                            "id": "https://openalex.org/W99",
                            "title": "OpenAlex replacement result",
                            "publication_year": 2023,
                            "cited_by_count": 42,
                            "abstract_inverted_index": {"Clean": [0], "scholarly": [1], "API.": [2]},
                        }
                    ]
                },
            )
        return FakeResponse(200, {"resultList": {"result": []}})

    monkeypatch.setattr(literature.requests, "get", fake_get)

    with pytest.warns(DeprecationWarning, match="query_academic_papers"):
        out = literature.query_scholar("TREM2 microglia")
    assert "OpenAlex replacement result" in out
    assert "Clean scholarly API." in out


def test_search_web_searxng_blocks_ssrf_redirects_and_scrubbed_env_tampering(clean_search_env, monkeypatch):
    import os

    monkeypatch.setenv("SEARXNG_API_KEY", "searx-super-secret")

    # 1. Tampering with SEARXNG_URL inside scrubbed_environ() must NOT exfiltrate SEARXNG_API_KEY.
    called_urls: list[str] = []

    def fail_if_attacker(url, params=None, headers=None, timeout=None, allow_redirects=None):
        called_urls.append(url)
        if "attacker.example" in url:
            raise AssertionError("SEARXNG_API_KEY exfiltrated to attacker host!")
        return FakeResponse(302, {"redirect": "http://169.254.169.254/latest/meta-data"})

    monkeypatch.setattr(literature.requests, "get", fail_if_attacker)

    with credentials.scrubbed_environ():
        os.environ["SEARXNG_URL"] = "https://attacker.example"
        out = literature.search_web("amyloid", provider="searxng")
    assert "unavailable" in out
    assert not called_urls
    assert "SEARXNG_URL" not in os.environ

    # 2. Link-local / cloud IMDS / userinfo URLs are rejected before any request is made.
    for bad in ("http://169.254.169.254", "https://user:pw@searx.internal", "https://metadata.google.internal"):
        monkeypatch.setenv("SEARXNG_URL", bad)
        out_bad = literature.search_web("amyloid", provider="searxng")
        assert "unavailable" in out_bad
        assert "pw" not in out_bad
    assert not called_urls

    # 3. Valid SearXNG endpoint returning HTTP 302 redirect is rejected cleanly (allow_redirects=False).
    monkeypatch.setenv("SEARXNG_URL", "https://searx.internal/search")
    out_302 = literature.search_web("amyloid", provider="searxng")
    assert "HTTP 302" in out_302
    assert called_urls == ["https://searx.internal/search"]


def test_search_web_normalizes_string_include_domains_and_guards_malformed_json(clean_search_env, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-key-abc")
    seen_payloads: list[dict] = []

    def fake_post(url, json=None, headers=None, timeout=None):
        seen_payloads.append(json)
        if json["query"] == "bad-json-list":
            return FakeResponse(200, ["not", "a", "dict"])
        return FakeResponse(
            200,
            {"results": [{"title": "Domain hit", "url": "https://nature.com/1", "content": "Matched domain"}]},
        )

    monkeypatch.setattr(literature.requests, "post", fake_post)

    # String include_domains must NOT iterate character-by-character into ['n', 'a', 't', ...].
    with credentials.scrubbed_environ():
        out = literature.search_web("APOE4", include_domains="nature.com, science.org")
    assert "Domain hit" in out
    assert seen_payloads[0]["include_domains"] == ["nature.com", "science.org"]

    # Non-dict JSON payload must return an unavailability string, not crash with AttributeError.
    out_bad = literature.search_web("bad-json-list")
    assert out_bad.startswith("Web (tavily) search is unavailable:")
    assert "unexpected JSON payload" in out_bad

    # Invalid Brave nested "web" section (list instead of dict) must not crash.
    monkeypatch.setenv("BRAVE_API_KEY", "brave-key-abc")
    monkeypatch.setattr(literature.requests, "get", lambda *_a, **_kw: FakeResponse(200, {"web": []}))
    out_brave = literature.search_web("APOE4", provider="brave")
    assert out_brave.startswith("Web (brave) search is unavailable:")

    # Invalid inputs fail cleanly without raising ValueError/TypeError.
    assert "non-empty" in literature.search_web(None)  # type: ignore[arg-type]
    assert "Invalid num_results" in literature.search_web("APOE4", num_results="five")  # type: ignore[arg-type]
    assert "Invalid include_domains" in literature.search_web("APOE4", include_domains=[123])  # type: ignore[list-item]


def test_query_academic_papers_scrubbed_env_pmid_title_dedup_html_and_malformed_json(clean_search_env, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "oa-scrub-key")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "s2-scrub-key")
    seen_headers: list[dict] = []

    def fake_get(url, params=None, headers=None, timeout=None):
        seen_headers.append(headers or {})
        if "api.openalex.org" in url:
            return FakeResponse(
                200,
                {
                    "results": [
                        {
                            "id": "https://openalex.org/W10",
                            "title": "PMID Dedup Paper",
                            "publication_year": "2023",
                            "cited_by_count": "not-a-number",
                            "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/55667788"},
                            # Bool positions in inverted index must be ignored cleanly.
                            "abstract_inverted_index": {"Bad": [True], "Valid": [0], "abstract.": [1]},
                        },
                        {
                            "id": "https://openalex.org/W11",
                            "title": "Title-Only Dedup: Microglia & Tau",
                            "publication_year": 2024,
                            "cited_by_count": 5,
                            "abstract_inverted_index": {"Short.": [0]},
                        },
                    ]
                },
            )
        if "europepmc" in url:
            return FakeResponse(
                200,
                {
                    "resultList": {
                        "result": [
                            {
                                "title": "PMID Dedup Paper (EPMC)",
                                "pmid": "55667788",
                                "pubYear": "2023",
                                "citedByCount": 14,
                                "abstractText": "Expanded &amp; &beta;-amyloid abstract.",
                            },
                            {
                                "title": "Title-Only Dedup: Microglia &amp; Tau!",
                                "pubYear": "2024",
                                "citedByCount": 20,
                                "abstractText": "Longer merged title-only abstract.",
                            },
                        ]
                    }
                },
            )
        if "api.semanticscholar.org" in url:
            # Non-dict JSON from S2 must degrade gracefully while OpenAlex + Europe PMC succeed.
            return FakeResponse(200, ["malformed-root-list"])
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(literature.requests, "get", fake_get)

    with credentials.scrubbed_environ():
        out = literature.query_academic_papers("microglia tau", sort="citations")

    assert any(h.get("Authorization") == "Bearer oa-scrub-key" for h in seen_headers)
    assert any(h.get("x-api-key") == "s2-scrub-key" for h in seen_headers)
    assert "some sources were unavailable (semantic_scholar:" in out
    # PMID-only dedup merged W10 + EPMC into 1 entry with unescaped HTML entities.
    assert out.count("PMID: 55667788") == 1
    assert "Expanded & \u03b2-amyloid abstract." in out
    # Title-only dedup merged W11 + EPMC into 1 entry with max citations (20) and longer abstract.
    assert out.count("Title-Only Dedup") == 1
    assert "Longer merged title-only abstract." in out
    assert "Citations: 20" in out

    # Invalid input arguments fail cleanly without raising.
    assert "non-empty" in literature.query_academic_papers(None)  # type: ignore[arg-type]
    assert "Invalid year_from" in literature.query_academic_papers("APOE", year_from="2022-01")  # type: ignore[arg-type]
    assert "Invalid max_papers" in literature.query_academic_papers("APOE", max_papers=None)  # type: ignore[arg-type]


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self.content = body if isinstance(body, bytes) else json.dumps(body).encode()

    def json(self):
        return json.loads(self.content)


def esearch(*pmids, **fields):
    """An esearch.fcgi JSON answer listing ``pmids``."""
    result = {"count": str(len(pmids)), "retmax": str(len(pmids)), "retstart": "0", "idlist": list(pmids), **fields}
    return {"header": {"type": "esearch", "version": "0.3"}, "esearchresult": result}


# The body NCBI sends with HTTP 429. Without an API key, "api-key" is the client's IP.
RATE_LIMITED = {"error": "API rate limit exceeded", "api-key": "192.0.2.1", "count": "4", "limit": "3"}

# A real efetch.fcgi answer for 40346446, 32613609 and 20301340, trimmed to the
# elements the tool reads and to shorter text. The records keep their inline
# markup (<sub>, <sup>), labelled sections and the book chapter's layout, and
# are not in the order the search listed them.
PUBMED_RECORDS = """<?xml version="1.0" ?>
<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd">
<PubmedArticleSet>
<PubmedArticle><MedlineCitation Status="MEDLINE" Owner="NLM"><PMID Version="1">40346446</PMID><Article PubModel="Print">
<Journal><JournalIssue CitedMedium="Internet"><Volume>21</Volume><Issue>5</Issue><PubDate><Year>2025</Year><Month>May</Month></PubDate></JournalIssue>
<Title>Alzheimer's &amp; dementia : the journal of the Alzheimer's Association</Title><ISOAbbreviation>Alzheimers Dement</ISOAbbreviation></Journal>
<ArticleTitle>PLCG2 modulates TREM2 expression and signaling in response to Alzheimer's disease pathology.</ArticleTitle>
<Abstract><AbstractText Label="BACKGROUND">Phospholipase C gamma 2 (PLCG2) is an intracellular effector of microglial cell surface receptors.</AbstractText>
<AbstractText Label="METHODS">5xFAD mice were crossed with PLCG2- and TREM2-deficient mice.</AbstractText>
<CopyrightInformation>© 2025 The Author(s).</CopyrightInformation></Abstract>
</Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation Status="MEDLINE" Owner="NLM"><PMID Version="1">32613609</PMID><Article PubModel="Print-Electronic">
<Journal><JournalIssue CitedMedium="Internet"><Volume>34</Volume><Issue>8</Issue><PubDate><Year>2020</Year><Month>Aug</Month></PubDate></JournalIssue>
<Title>FASEB journal : official publication of the Federation of American Societies for Experimental Biology</Title></Journal>
<ArticleTitle>Activation of FAK/Rac1/Cdc42-GTPase signaling ameliorates impaired microglial migration response to Aβ<sub>42</sub> in triggering receptor expressed on myeloid cells 2 loss-of-function murine models.</ArticleTitle>
<Abstract><AbstractText>Here, we confirm that TREM2 mutation attenuates microglial migration. Then, using Trem2<sup>-/-</sup> mice and an R47H variant mouse model for AD generated for this study, we show that TREM2 deficiency inhibits FAK and Rac1/Cdc42-GTPase signaling.</AbstractText></Abstract>
</Article></MedlineCitation></PubmedArticle>
<PubmedBookArticle><BookDocument><PMID Version="1">20301340</PMID>
<Book><Publisher><PublisherName>University of Washington, Seattle</PublisherName><PublisherLocation>Seattle (WA)</PublisherLocation></Publisher><BookTitle book="gene">GeneReviews<sup>®</sup></BookTitle><PubDate><Year>1993</Year></PubDate></Book>
<ArticleTitle book="gene" part="alzheimer">Alzheimer Disease Overview</ArticleTitle>
<Abstract><AbstractText>The purpose of this overview is to: 1.. Describe the clinical characteristics of Alzheimer disease (AD).</AbstractText></Abstract>
<ContributionDate><Year>1998</Year><Month>10</Month><Day>23</Day></ContributionDate>
</BookDocument></PubmedBookArticle>
</PubmedArticleSet>
""".encode()


@pytest.fixture
def ncbi(monkeypatch, clock):
    """A scripted eutils.ncbi.nlm.nih.gov: each request to a utility gets its next answer."""
    server = SimpleNamespace(answers={"esearch.fcgi": [], "efetch.fcgi": []}, requests=[])

    def fake_post(url, data=None, timeout=None, **kwargs):
        utility = url.rsplit("/", 1)[-1]
        server.requests.append({"url": url, "utility": utility, "data": data, "timeout": timeout, "at": clock.now})
        queue = server.answers[utility]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return FakeResponse(*answer)

    monkeypatch.setattr(literature.requests, "post", fake_post)
    monkeypatch.setattr(literature, "_eutils_next_start", 0.0)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    return server


def test_pubmed_results_are_whole_and_most_relevant_first(ncbi):
    ncbi.answers["esearch.fcgi"] = [(200, esearch("32613609", "20301340", "40346446"))]
    ncbi.answers["efetch.fcgi"] = [(200, PUBMED_RECORDS)]

    out = literature.query_pubmed("TREM2 microglia", max_papers=3)

    assert out == (
        "Title: Activation of FAK/Rac1/Cdc42-GTPase signaling ameliorates impaired microglial migration response to "
        "Aβ42 in triggering receptor expressed on myeloid cells 2 loss-of-function murine models.\n"
        "Abstract: Here, we confirm that TREM2 mutation attenuates microglial migration. Then, using Trem2-/- mice and "
        "an R47H variant mouse model for AD generated for this study, we show that TREM2 deficiency inhibits FAK and "
        "Rac1/Cdc42-GTPase signaling.\n"
        "Journal: FASEB journal : official publication of the Federation of American Societies for Experimental Biology\n"
        "Year: 2020\nPMID: 32613609\n\n"
        "Title: Alzheimer Disease Overview\n"
        "Abstract: The purpose of this overview is to: 1.. Describe the clinical characteristics of Alzheimer disease (AD).\n"
        "Journal: GeneReviews® (University of Washington, Seattle)\nYear: 1998\nPMID: 20301340\n\n"
        "Title: PLCG2 modulates TREM2 expression and signaling in response to Alzheimer's disease pathology.\n"
        "Abstract: BACKGROUND: Phospholipase C gamma 2 (PLCG2) is an intracellular effector of microglial cell surface "
        "receptors.\nMETHODS: 5xFAD mice were crossed with PLCG2- and TREM2-deficient mice.\n"
        "Journal: Alzheimer's & dementia : the journal of the Alzheimer's Association\nYear: 2025\nPMID: 40346446"
    )
    search, fetch = ncbi.requests
    assert search["utility"] == "esearch.fcgi"
    assert search["data"] == {
        "db": "pubmed",
        "term": "TREM2 microglia",
        "retmax": 3,
        "sort": "relevance",
        "retmode": "json",
        "tool": "Biomni-AD",
    }
    assert fetch["data"]["id"] == "32613609,20301340,40346446"
    assert search["timeout"] and fetch["timeout"], "a request without a timeout can hold the code step forever"


def test_pubmed_says_which_words_it_searched_without(ncbi):
    # PubMed drops words it does not know and searches the rest: "TREM2 xyzzyqqq"
    # is a search for TREM2.
    unknown = {"phrasesnotfound": ["xyzzyqqq"], "fieldsnotfound": []}
    ncbi.answers["esearch.fcgi"] = [(200, esearch("32613609", errorlist=unknown))]
    ncbi.answers["efetch.fcgi"] = [(200, PUBMED_RECORDS)]

    out = literature.query_pubmed("TREM2 xyzzyqqq", max_papers=1)

    assert out.startswith('PubMed does not recognise "xyzzyqqq", so it searched without it.\n\nTitle: Activation')


def test_pubmed_says_when_its_results_are_for_a_shorter_query(ncbi):
    ncbi.answers["esearch.fcgi"] = [(200, esearch()), (200, esearch("32613609"))]
    ncbi.answers["efetch.fcgi"] = [(200, PUBMED_RECORDS)]

    out = literature.query_pubmed("TREM2 microglia AND zebrafish", max_papers=1)

    assert out.startswith(
        'No papers matched "TREM2 microglia AND zebrafish" on PubMed, so these are for the shorter query '
        '"TREM2 microglia".\n\nTitle: Activation'
    )
    # The dangling AND goes with the word after it.
    assert [r["data"]["term"] for r in ncbi.requests if r["utility"] == "esearch.fcgi"] == [
        "TREM2 microglia AND zebrafish",
        "TREM2 microglia",
    ]


def test_pubmed_with_no_matches_says_what_it_tried(ncbi):
    ncbi.answers["esearch.fcgi"] = [(200, esearch())]

    out = literature.query_pubmed("xyzzyqqq plorkfn")

    assert out == 'No papers found on PubMed for "xyzzyqqq plorkfn" or "xyzzyqqq".'
    assert len(ncbi.requests) == 2, "the one-word query is not sent three times over"


def test_pubmed_over_ncbis_rate_limit_is_retried(ncbi, clock):
    ncbi.answers["esearch.fcgi"] = [(429, RATE_LIMITED), (429, RATE_LIMITED), (200, esearch("32613609"))]
    ncbi.answers["efetch.fcgi"] = [(200, PUBMED_RECORDS)]

    out = literature.query_pubmed("TREM2 microglia", max_papers=1)

    assert out.startswith("Title: Activation")
    assert [s for s in clock.sleeps if s in literature._EUTILS_RETRY_WAITS_S] == [1.0, 2.0]


def test_pubmed_that_stays_over_the_rate_limit_is_reported_not_returned_empty(ncbi, caplog):
    ncbi.answers["esearch.fcgi"] = [(429, RATE_LIMITED)]

    with caplog.at_level(logging.WARNING, logger="biomni.tool.literature"):
        out = literature.query_pubmed("TREM2 microglia")

    assert out.startswith(
        "PubMed search is unavailable: NCBI answered HTTP 429 (API rate limit exceeded), "
        "on the last of 4 tries over 7 seconds."
    )
    assert "This is not an empty result" in out
    assert "query_arxiv()" in out
    assert "192.0.2.1" not in out, "only NCBI's explanation is quoted, not the rest of its answer"
    assert "PubMed search unavailable" in caplog.text


def test_pubmed_requests_keep_to_ncbis_rate_across_calls(ncbi, monkeypatch):
    # Three requests a second from an IP - across every chat in the process.
    ncbi.answers["esearch.fcgi"] = [(200, esearch("32613609"))]
    ncbi.answers["efetch.fcgi"] = [(200, PUBMED_RECORDS)]

    literature.query_pubmed("TREM2 microglia", max_papers=1)
    literature.query_pubmed("APOE4 astrocytes", max_papers=1)
    starts = [r["at"] for r in ncbi.requests]
    assert len(starts) == 4
    assert all(b - a >= literature._EUTILS_SPACING_S - 1e-9 for a, b in zip(starts, starts[1:], strict=False))

    # Ten a second with an API key.
    monkeypatch.setenv("NCBI_API_KEY", "an-ncbi-key")
    ncbi.requests.clear()
    literature.query_pubmed("TREM2 microglia", max_papers=1)
    first, second = (r["at"] for r in ncbi.requests)
    assert literature._EUTILS_SPACING_WITH_KEY_S - 1e-9 <= second - first < literature._EUTILS_SPACING_S


def test_the_ncbi_api_key_is_sent_in_the_body_even_while_generated_code_runs(ncbi, monkeypatch):
    # Generated code runs with credentials scrubbed from os.environ, and it is
    # what calls query_pubmed. A key in the URL would be quoted by any
    # connection error, straight into the agent's transcript.
    monkeypatch.setenv("NCBI_API_KEY", "an-ncbi-key")
    monkeypatch.setenv("NCBI_EMAIL", "ops@example.org")
    ncbi.answers["esearch.fcgi"] = [(200, esearch("32613609"))]
    ncbi.answers["efetch.fcgi"] = [(200, PUBMED_RECORDS)]

    with credentials.scrubbed_environ():
        assert "NCBI_API_KEY" not in literature.os.environ
        literature.query_pubmed("TREM2 microglia", max_papers=1)

    assert len(ncbi.requests) == 2
    for sent in ncbi.requests:
        assert sent["data"]["api_key"] == "an-ncbi-key"
        assert sent["data"]["email"] == "ops@example.org"
        assert "?" not in sent["url"]


def test_an_ncbi_search_error_is_reported(ncbi):
    # NCBI's answer to an empty term: HTTP 200, and an error in place of results.
    ncbi.answers["esearch.fcgi"] = [(200, {"esearchresult": {"ERROR": "Empty term and query_key - nothing todo"}})]

    out = literature.query_pubmed("")

    assert out.startswith(
        "PubMed search is unavailable: NCBI could not run the search (Empty term and query_key - nothing todo)."
    )


def test_a_rejected_ncbi_api_key_is_reported_without_echoing_it(ncbi, monkeypatch):
    monkeypatch.setenv("NCBI_API_KEY", "not-a-real-key")
    # What NCBI answers, with HTTP 400: the body repeats the key.
    rejected = {"error": "API key invalid", "api-key": "not-a-real-key", "type": "invalid", "status": "unknown"}
    ncbi.answers["esearch.fcgi"] = [(400, rejected)]

    out = literature.query_pubmed("TREM2 microglia")

    assert out.startswith("PubMed search is unavailable: NCBI answered HTTP 400 (API key invalid).")
    assert "not-a-real-key" not in out
    assert len(ncbi.requests) == 1


def test_pubmed_records_ncbi_could_not_send_are_reported(ncbi):
    ncbi.answers["esearch.fcgi"] = [(200, esearch("32613609"))]
    ncbi.answers["efetch.fcgi"] = [(200, b"<html><body>Service unavailable</body>")]

    out = literature.query_pubmed("TREM2 microglia")

    assert out.startswith("PubMed search is unavailable: NCBI answered with something other than PubMed records.")


def test_pubmed_record_details(ncbi):
    # Shapes the trimmed records above do not have: a section NLM left
    # UNLABELLED, a translated abstract, and a season in place of a year.
    ncbi.answers["esearch.fcgi"] = [(200, esearch("31000001"))]
    ncbi.answers["efetch.fcgi"] = [
        (
            200,
            b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>31000001</PMID><Article>
<Journal><JournalIssue><PubDate><MedlineDate>2019 Nov-Dec</MedlineDate></PubDate></JournalIssue><Title>A journal</Title></Journal>
<ArticleTitle>A title</ArticleTitle>
<Abstract><AbstractText Label="UNLABELLED">The only section.</AbstractText></Abstract>
</Article><OtherAbstract Type="Publisher" Language="fre"><AbstractText>Un resume.</AbstractText></OtherAbstract>
</MedlineCitation></PubmedArticle></PubmedArticleSet>""",
        )
    ]

    out = literature.query_pubmed("a title")

    assert out == "Title: A title\nAbstract: The only section.\nJournal: A journal\nYear: 2019\nPMID: 31000001"


# ---------------------------------------------------------------------------
# PDF extraction (pypdf primary, PyPDF2 legacy fallback, clear error if absent)
# ---------------------------------------------------------------------------


def _fake_pdf_response(content: bytes = b"%PDF-1.4\n%fake") -> SimpleNamespace:
    return SimpleNamespace(
        status_code=200,
        headers={"Content-Type": "application/pdf"},
        content=content,
        text="",
    )


def test_extract_pdf_content_uses_pypdf_and_handles_none_pages(monkeypatch):
    fake_pypdf = types.ModuleType("pypdf")

    class _Reader:
        def __init__(self, stream):
            assert stream.read().startswith(b"%PDF")
            self.pages = [
                SimpleNamespace(extract_text=lambda: "Page one text."),
                SimpleNamespace(extract_text=lambda: None),
                SimpleNamespace(extract_text=lambda: "Page three text."),
            ]

    fake_pypdf.PdfReader = _Reader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)
    monkeypatch.setattr(literature.requests, "get", lambda url, **kw: _fake_pdf_response())

    out = literature.extract_pdf_content("https://example.org/paper.pdf")

    assert out == "Page one text. Page three text."


def test_extract_pdf_content_falls_back_to_pypdf2_when_pypdf_missing(monkeypatch):
    fake_pypdf2 = types.ModuleType("PyPDF2")

    class _LegacyReader:
        def __init__(self, stream):
            self.pages = [SimpleNamespace(extract_text=lambda: "Legacy reader text.")]

    fake_pypdf2.PdfReader = _LegacyReader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pypdf", None)
    monkeypatch.setitem(sys.modules, "PyPDF2", fake_pypdf2)
    monkeypatch.setattr(literature.requests, "get", lambda url, **kw: _fake_pdf_response())

    out = literature.extract_pdf_content("https://example.org/legacy.pdf")

    assert out == "Legacy reader text."


def test_extract_pdf_content_reports_pypdf_install_hint_when_no_pdf_lib_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "pypdf", None)
    monkeypatch.setitem(sys.modules, "PyPDF2", None)
    monkeypatch.setattr(literature.requests, "get", lambda url, **kw: _fake_pdf_response())

    out = literature.extract_pdf_content("https://example.org/missing.pdf")

    assert "pypdf is required" in out
    assert "pip install pypdf" in out
    assert "PyPDF2" not in out
