import html
import logging
import os
import re
import threading
import time
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Callable
from io import BytesIO
from typing import Any
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from biomni import credentials
from biomni.tool.availability import resolve_web_search_backend

logger = logging.getLogger(__name__)


def _search_unavailable(source: str, why: str, instead: str) -> str:
    """What a search tool answers when it could not search: never an empty result.

    An empty string, or "no papers found", reads as "nothing exists on this",
    and the agent carried on as if it had searched. This says the search did
    not happen, why, and where to look instead - and logs it for the operator.
    """
    logger.warning("%s search unavailable: %s", source, why)
    return (
        f"{source} search is unavailable: {why}. "
        f"This is not an empty result: what {source} holds on this query is unknown. {instead}"
    )


def _get_with_retries(
    send: Callable[[], requests.Response],
    describe: Callable[[requests.Response], str],
    waits: tuple[float, ...],
    retry_statuses: frozenset[int],
) -> tuple[requests.Response | None, str, bool]:
    """``send()``, tried again after each of ``waits`` while it fails in a way that can pass.

    Returns the answer - the first 200, or the first refusal not worth retrying -
    and, unless it is a 200, why it holds no results. Once every try has failed,
    the answer is ``None`` and the last item is True.
    """
    why = ""
    for tries, wait in enumerate((0.0, *waits), start=1):
        time.sleep(wait)
        try:
            response = send()
        except requests.RequestException as e:
            why = f"the request failed ({type(e).__name__}: {e})"
            continue
        if response.status_code == requests.codes.ok:
            return response, "", False
        why = describe(response)
        if response.status_code not in retry_statuses:
            return response, _on_try(why, tries, waits), False
    return None, _on_try(why, len(waits) + 1, waits), True


def _on_try(why: str, tries: int, waits: tuple[float, ...]) -> str:
    """``why``, saying which try it came from when there were several."""
    if tries == 1:
        return why
    return f"{why}, on the last of {tries} tries over {sum(waits[: tries - 1]):.0f} seconds"


def fetch_supplementary_info_from_doi(doi: str, output_dir: str = "supplementary_info"):
    """Fetches supplementary information for a paper given its DOI and returns a research log.

    Args:
        doi: The paper DOI.
        output_dir: Directory to save supplementary files.

    Returns:
        dict: A dictionary containing a research log and the downloaded file paths.

    """
    research_log = []
    research_log.append(f"Starting process for DOI: {doi}")

    # CrossRef API to resolve DOI to a publisher page
    crossref_url = f"https://doi.org/{doi}"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(crossref_url, headers=headers, timeout=30)

    if response.status_code != 200:
        log_message = f"Failed to resolve DOI: {doi}. Status Code: {response.status_code}"
        research_log.append(log_message)
        return {"log": research_log, "files": []}

    publisher_url = response.url
    research_log.append(f"Resolved DOI to publisher page: {publisher_url}")

    # Fetch publisher page
    response = requests.get(publisher_url, headers=headers, timeout=30)
    if response.status_code != 200:
        log_message = f"Failed to access publisher page for DOI {doi}."
        research_log.append(log_message)
        return {"log": research_log, "files": []}

    # Parse page content
    soup = BeautifulSoup(response.content, "html.parser")
    supplementary_links = []

    # Look for supplementary materials by keywords or links
    for link in soup.find_all("a", href=True):
        href = link.get("href")
        text = link.get_text().lower()
        if "supplementary" in text or "supplemental" in text or "appendix" in text:
            full_url = urljoin(publisher_url, href)
            supplementary_links.append(full_url)
            research_log.append(f"Found supplementary material link: {full_url}")

    if not supplementary_links:
        log_message = f"No supplementary materials found for DOI {doi}."
        research_log.append(log_message)
        return research_log

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    research_log.append(f"Created output directory: {output_dir}")

    # Download supplementary materials
    downloaded_files = []
    for link in supplementary_links:
        file_name = os.path.join(output_dir, link.split("/")[-1])
        file_response = requests.get(link, headers=headers, timeout=30)
        if file_response.status_code == 200:
            with open(file_name, "wb") as f:
                f.write(file_response.content)
            downloaded_files.append(file_name)
            research_log.append(f"Downloaded file: {file_name}")
        else:
            research_log.append(f"Failed to download file from {link}")

    if downloaded_files:
        research_log.append(f"Successfully downloaded {len(downloaded_files)} file(s).")
    else:
        research_log.append(f"No files could be downloaded for DOI {doi}.")

    return "\n".join(research_log)


# arXiv's API terms: one request at a time, and at most one every three seconds
# (https://info.arxiv.org/help/api/tou.html). A client that goes faster is
# throttled, and export.arxiv.org answers a throttled request with HTTP 406, not
# 429. Every query_arxiv call in the process - every chat's - shares this lock
# and clock, so the pace holds across calls, where a client per call kept none.
_ARXIV_API = "https://export.arxiv.org/api/query"
_ARXIV_HEADERS = {
    "User-Agent": "Biomni-AD (+https://github.com/Kaimen-Inc/Biomni-AD)",
    "Accept": "application/atom+xml",
}
_ARXIV_SPACING_S = 3.0
_ARXIV_TIMEOUT_S = (10, 30)
# Waits before each retry of a throttled or failing request: arXiv lifts its
# throttling after a while, and an outage can be brief.
_ARXIV_RETRY_WAITS_S = (5.0, 10.0, 20.0)
_ARXIV_THROTTLED = frozenset({406, 429})
_ARXIV_RETRY_STATUSES = _ARXIV_THROTTLED | {500, 502, 503, 504}
# How long arXiv is left alone once a request still fails after every retry:
# each later call would otherwise wait out the retries again, for the same
# answer, and add to the traffic that keeps a throttle on.
_ARXIV_REST_S = 120.0
_arxiv_lock = threading.Lock()
_arxiv_last_request = 0.0  # time.monotonic() when the last request ended
_arxiv_resting_until = 0.0  # time.monotonic() before which arXiv is not asked


def _arxiv_request(params: dict) -> requests.Response:
    """One arXiv API request, spaced from the previous one as arXiv asks."""
    global _arxiv_last_request
    wait = _arxiv_last_request + _ARXIV_SPACING_S - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    try:
        return requests.get(_ARXIV_API, params=params, headers=_ARXIV_HEADERS, timeout=_ARXIV_TIMEOUT_S)
    finally:
        _arxiv_last_request = time.monotonic()


def _describe_arxiv(response: requests.Response) -> str:
    why = f"arXiv answered HTTP {response.status_code}"
    if response.status_code in _ARXIV_THROTTLED:
        why += ", which it sends to clients it is throttling"
    return why


def _fetch_arxiv(params: dict) -> tuple[requests.Response | None, str]:
    """arXiv's answer to ``params`` and why it holds no results, as :func:`_get_with_retries` gives them."""
    global _arxiv_resting_until
    with _arxiv_lock:
        rest = _arxiv_resting_until - time.monotonic()
        if rest > 0:
            ago = _ARXIV_REST_S - rest
            when = "moments ago" if ago < 5 else f"{ago:.0f} seconds ago"
            why = f"arXiv was still failing after every retry {when}, so it is not asked again for {rest:.0f} seconds"
            return None, why
        response, why, exhausted = _get_with_retries(
            lambda: _arxiv_request(params), _describe_arxiv, _ARXIV_RETRY_WAITS_S, _ARXIV_RETRY_STATUSES
        )
        if exhausted:
            _arxiv_resting_until = time.monotonic() + _ARXIV_REST_S
    return response, why


def query_arxiv(query: str, max_papers: int = 10) -> str:
    """Query arXiv for papers based on the provided search query.

    Parameters
    ----------
    - query (str): The search query string.
    - max_papers (int): The maximum number of papers to retrieve (default: 10).

    Returns
    -------
    - str: The formatted search results or an error message.

    """
    import feedparser

    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_papers,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    instead = "Search PubMed with query_pubmed() instead, or arXiv again later."
    response, why = _fetch_arxiv(params)
    if response is None:
        return _search_unavailable("arXiv", why, instead)
    entries = feedparser.parse(response.content).entries
    # arXiv explains a request it refuses, such as a query it cannot parse, in an
    # entry of its own: the fix is to the query, and waiting would not help.
    refusals = [entry.get("summary", "") for entry in entries if "arxiv.org/api/errors" in entry.get("id", "")]
    if refusals:
        return f"arXiv refused the query: {refusals[0].rstrip('.')}. Correct the query and search again."
    if response.status_code != requests.codes.ok:
        return _search_unavailable("arXiv", why, instead)
    papers = [
        f"Title: {' '.join(entry.get('title', '').split())}\nSummary: {entry.get('summary', '')}" for entry in entries
    ]
    return "\n\n".join(papers) if papers else "No papers found on arXiv."


_SCHOLARLY_USER_AGENT = "Biomni-AD (+https://github.com/Kaimen-Inc/Biomni-AD)"
_ACADEMIC_SOURCES = ("openalex", "europe_pmc", "semantic_scholar")
_ACADEMIC_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_ACADEMIC_RETRY_WAITS_S = (1.0, 2.0)
_ACADEMIC_TIMEOUT_S = (10, 30)
_HTML_STRIP_RE = re.compile(r"<[^>]+>")

_OPENALEX_API = "https://api.openalex.org/works"
_OPENALEX_SPACING_S = 0.12
_openalex_lock = threading.Lock()
_openalex_next_start = 0.0

_EPMC_API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_EPMC_SPACING_S = 0.15
_epmc_lock = threading.Lock()
_epmc_next_start = 0.0

_S2_API = "https://api.semanticscholar.org/graph/v1/paper/search"
_S2_SPACING_S = 1.05
_S2_REST_S = 120.0
_s2_lock = threading.Lock()
_s2_next_start = 0.0
_s2_resting_until = 0.0


def _scrub_secret(text: str, secret: str | None) -> str:
    if not secret:
        return text
    cleaned = text
    for variant in (secret, urllib.parse.quote(secret, safe=""), urllib.parse.quote_plus(secret)):
        if variant:
            cleaned = cleaned.replace(variant, "[REDACTED]")
    return cleaned


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_optional_year(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.isdigit():
            return int(cleaned)
    return None


def _strip_html_text(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(html.unescape(_HTML_STRIP_RE.sub("", text)).split())


def _reconstruct_openalex_abstract(inverted_index: Any) -> str:
    """Reconstruct plaintext abstract from an OpenAlex abstract_inverted_index dict."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    positioned: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and not isinstance(pos, bool) and pos >= 0:
                positioned.append((pos, str(word)))
    if not positioned:
        return ""
    positioned.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positioned)


def _normalize_doi(raw_doi: Any) -> str:
    if not isinstance(raw_doi, str):
        return ""
    doi = raw_doi.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
        if doi.lower().startswith(prefix):
            doi = doi[len(prefix) :].strip()
    return doi.lower()


def _normalize_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def _normalize_academic_sources(sources: list[str] | tuple[str, ...] | str | None) -> tuple[list[str], list[str]]:
    if sources is None:
        default = ["openalex", "europe_pmc"]
        if (credentials.getenv("SEMANTIC_SCHOLAR_API_KEY") or "").strip():
            default.append("semantic_scholar")
        return default, []
    raw: list[str] = []
    invalid: list[str] = []
    if isinstance(sources, str):
        raw = [part.strip().lower() for part in sources.split(",") if part.strip()]
    elif isinstance(sources, list | tuple | set):
        for part in sources:
            if not isinstance(part, str):
                invalid.append(repr(part))
            elif part.strip():
                raw.append(part.strip().lower())
    else:
        return [], [repr(sources)]
    aliases = {
        "epmc": "europe_pmc",
        "europepmc": "europe_pmc",
        "s2": "semantic_scholar",
        "semanticscholar": "semantic_scholar",
    }
    valid: list[str] = []
    for item in raw:
        norm = aliases.get(item, item)
        if norm in _ACADEMIC_SOURCES:
            if norm not in valid:
                valid.append(norm)
        else:
            invalid.append(item)
    return valid, invalid


def _search_openalex(
    query: str, limit: int, year_from: int | None, sort: str
) -> tuple[list[dict[str, Any]] | None, str]:
    global _openalex_next_start
    api_key = (credentials.getenv("OPENALEX_API_KEY") or "").strip()
    headers = {"User-Agent": _SCHOLARLY_USER_AGENT, "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    params: dict[str, Any] = {
        "search": query,
        "per-page": limit,
        "select": (
            "id,doi,title,publication_year,cited_by_count,primary_location,authorships,abstract_inverted_index,ids"
        ),
    }
    if year_from is not None:
        params["filter"] = f"from_publication_date:{year_from}-01-01"
    if sort == "citations":
        params["sort"] = "cited_by_count:desc"
    elif sort == "date":
        params["sort"] = "publication_date:desc"

    def send() -> requests.Response:
        global _openalex_next_start
        with _openalex_lock:
            now = time.monotonic()
            start = max(now, _openalex_next_start)
            _openalex_next_start = start + _OPENALEX_SPACING_S
        if start > now:
            time.sleep(start - now)
        return requests.get(_OPENALEX_API, params=params, headers=headers, timeout=_ACADEMIC_TIMEOUT_S)

    response, why, _ = _get_with_retries(
        send,
        lambda r: f"OpenAlex answered HTTP {r.status_code}",
        _ACADEMIC_RETRY_WAITS_S,
        _ACADEMIC_RETRY_STATUSES,
    )
    if response is None or response.status_code != requests.codes.ok:
        return None, _scrub_secret(why or "OpenAlex request failed", api_key)

    try:
        payload = response.json()
    except ValueError as exc:
        return None, f"OpenAlex returned invalid JSON ({exc})"
    if not isinstance(payload, dict):
        return None, "OpenAlex returned an unexpected JSON payload"
    raw_results = payload.get("results")
    if raw_results is None:
        raw_results = []
    if not isinstance(raw_results, list):
        return None, "OpenAlex returned a malformed results list"

    papers: list[dict[str, Any]] = []
    for work in raw_results:
        if not isinstance(work, dict):
            continue
        title = " ".join(str(work.get("title") or "").split())
        if not title:
            continue
        ids_obj = work.get("ids") if isinstance(work.get("ids"), dict) else {}
        doi = _normalize_doi(work.get("doi") or ids_obj.get("doi") or "")
        raw_pmid = str(ids_obj.get("pmid") or "").strip()
        pmid = raw_pmid.rstrip("/").rsplit("/", 1)[-1] if raw_pmid else ""
        if not pmid.isdigit():
            pmid = ""
        primary_loc = work.get("primary_location") if isinstance(work.get("primary_location"), dict) else {}
        source_obj = primary_loc.get("source") if isinstance(primary_loc.get("source"), dict) else {}
        venue = str(source_obj.get("display_name") or "")
        authors = []
        raw_authorships = work.get("authorships") if isinstance(work.get("authorships"), list) else []
        for authorship in raw_authorships[:6]:
            author = authorship.get("author") if isinstance(authorship, dict) else None
            if isinstance(author, dict) and author.get("display_name"):
                authors.append(str(author["display_name"]))
        url = f"https://doi.org/{doi}" if doi else str(primary_loc.get("landing_page_url") or work.get("id") or "")
        papers.append(
            {
                "title": title,
                "authors": authors,
                "year": _safe_optional_year(work.get("publication_year")),
                "venue": venue,
                "citations": _safe_int(work.get("cited_by_count"), 0),
                "doi": doi,
                "pmid": pmid,
                "url": url,
                "abstract": _reconstruct_openalex_abstract(work.get("abstract_inverted_index")),
                "sources": ["OpenAlex"],
            }
        )
    return papers, ""


def _search_europe_pmc(
    query: str, limit: int, year_from: int | None, sort: str
) -> tuple[list[dict[str, Any]] | None, str]:
    global _epmc_next_start
    epmc_query = query
    if year_from is not None:
        epmc_query = f"({query}) AND PUB_YEAR:[{year_from} TO 2100]"
    params: dict[str, Any] = {
        "query": epmc_query,
        "format": "json",
        "resultType": "core",
        "pageSize": limit,
    }
    if sort == "citations":
        params["sort"] = "CITED desc"
    elif sort == "date":
        params["sort"] = "P_PDATE_D desc"
    headers = {"User-Agent": _SCHOLARLY_USER_AGENT, "Accept": "application/json"}

    def send() -> requests.Response:
        global _epmc_next_start
        with _epmc_lock:
            now = time.monotonic()
            start = max(now, _epmc_next_start)
            _epmc_next_start = start + _EPMC_SPACING_S
        if start > now:
            time.sleep(start - now)
        return requests.get(_EPMC_API, params=params, headers=headers, timeout=_ACADEMIC_TIMEOUT_S)

    response, why, _ = _get_with_retries(
        send,
        lambda r: f"Europe PMC answered HTTP {r.status_code}",
        _ACADEMIC_RETRY_WAITS_S,
        _ACADEMIC_RETRY_STATUSES,
    )
    if response is None or response.status_code != requests.codes.ok:
        return None, why or "Europe PMC request failed"

    try:
        payload = response.json()
    except ValueError as exc:
        return None, f"Europe PMC returned invalid JSON ({exc})"
    if not isinstance(payload, dict):
        return None, "Europe PMC returned an unexpected JSON payload"
    result_list = payload.get("resultList")
    if result_list is None:
        raw_items: Any = []
    elif isinstance(result_list, dict):
        raw_items = result_list.get("result") or []
    else:
        return None, "Europe PMC returned a malformed resultList"
    if not isinstance(raw_items, list):
        return None, "Europe PMC returned a malformed result array"

    papers: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        title = _strip_html_text(str(item.get("title") or ""))
        if not title:
            continue
        doi = _normalize_doi(item.get("doi") or "")
        raw_pmid = str(item.get("pmid") or "").strip()
        pmid = raw_pmid if raw_pmid.isdigit() else ""
        year = _safe_optional_year(item.get("pubYear"))
        journal_info = item.get("journalInfo") if isinstance(item.get("journalInfo"), dict) else {}
        journal = journal_info.get("journal") if isinstance(journal_info.get("journal"), dict) else {}
        venue = str(
            item.get("journalTitle")
            or journal.get("title")
            or ("Preprint" if item.get("source") == "PPR" else "")
            or ""
        )
        author_str = str(item.get("authorString") or "").strip().rstrip(".")
        authors = [part.strip() for part in author_str.split(",") if part.strip()][:6]
        abstract = _strip_html_text(str(item.get("abstractText") or ""))
        if doi:
            url = f"https://doi.org/{doi}"
        elif pmid:
            url = f"https://europepmc.org/article/MED/{pmid}"
        elif item.get("source") and item.get("id"):
            url = f"https://europepmc.org/article/{item['source']}/{item['id']}"
        else:
            url = ""
        papers.append(
            {
                "title": title,
                "authors": authors,
                "year": year,
                "venue": venue,
                "citations": _safe_int(item.get("citedByCount"), 0),
                "doi": doi,
                "pmid": pmid,
                "url": url,
                "abstract": abstract,
                "sources": ["Europe PMC"],
            }
        )
    return papers, ""


def _search_semantic_scholar(query: str, limit: int, year_from: int | None) -> tuple[list[dict[str, Any]] | None, str]:
    global _s2_next_start, _s2_resting_until
    api_key = (credentials.getenv("SEMANTIC_SCHOLAR_API_KEY") or "").strip()
    headers = {"User-Agent": _SCHOLARLY_USER_AGENT, "Accept": "application/json"}
    if api_key:
        headers["x-api-key"] = api_key

    params: dict[str, Any] = {
        "query": query,
        "limit": limit,
        "fields": "title,abstract,year,venue,citationCount,externalIds,url,authors",
    }
    if year_from is not None:
        params["year"] = f"{year_from}-"

    with _s2_lock:
        rest = _s2_resting_until - time.monotonic()
        if rest > 0:
            return (
                None,
                f"Semantic Scholar was unavailable or rate-limited moments ago, so it is not asked again for {rest:.0f} seconds",
            )

    def send() -> requests.Response:
        global _s2_next_start
        with _s2_lock:
            now = time.monotonic()
            start = max(now, _s2_next_start)
            _s2_next_start = start + _S2_SPACING_S
        if start > now:
            time.sleep(start - now)
        return requests.get(_S2_API, params=params, headers=headers, timeout=_ACADEMIC_TIMEOUT_S)

    response, why, exhausted = _get_with_retries(
        send,
        lambda r: f"Semantic Scholar answered HTTP {r.status_code}",
        _ACADEMIC_RETRY_WAITS_S,
        _ACADEMIC_RETRY_STATUSES,
    )
    if exhausted:
        with _s2_lock:
            _s2_resting_until = max(_s2_resting_until, time.monotonic() + _S2_REST_S)

    if response is None or response.status_code != requests.codes.ok:
        return None, _scrub_secret(why or "Semantic Scholar request failed", api_key)

    try:
        payload = response.json()
    except ValueError as exc:
        return None, f"Semantic Scholar returned invalid JSON ({exc})"
    if not isinstance(payload, dict):
        return None, "Semantic Scholar returned an unexpected JSON payload"
    raw_items = payload.get("data")
    if raw_items is None:
        raw_items = []
    if not isinstance(raw_items, list):
        return None, "Semantic Scholar returned a malformed data array"

    papers: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        title = " ".join(str(item.get("title") or "").split())
        if not title:
            continue
        ext_ids = item.get("externalIds") if isinstance(item.get("externalIds"), dict) else {}
        doi = _normalize_doi(ext_ids.get("DOI") or "")
        raw_pmid = str(ext_ids.get("PubMed") or "").strip()
        pmid = raw_pmid if raw_pmid.isdigit() else ""
        raw_authors = item.get("authors") if isinstance(item.get("authors"), list) else []
        authors = [str(a.get("name")) for a in raw_authors[:6] if isinstance(a, dict) and a.get("name")]
        url = f"https://doi.org/{doi}" if doi else str(item.get("url") or "")
        papers.append(
            {
                "title": title,
                "authors": authors,
                "year": _safe_optional_year(item.get("year")),
                "venue": str(item.get("venue") or ""),
                "citations": _safe_int(item.get("citationCount"), 0),
                "doi": doi,
                "pmid": pmid,
                "url": url,
                "abstract": " ".join(str(item.get("abstract") or "").split()),
                "sources": ["Semantic Scholar"],
            }
        )
    return papers, ""


def _merge_academic_papers(per_source: list[list[dict[str, Any]]], max_papers: int, sort: str) -> list[dict[str, Any]]:
    # Interleave sources in relevance order so top results from each provider appear together.
    ordered: list[dict[str, Any]] = []
    max_len = max((len(bucket) for bucket in per_source), default=0)
    for idx in range(max_len):
        for bucket in per_source:
            if idx < len(bucket):
                ordered.append(bucket[idx])

    merged: list[dict[str, Any]] = []
    by_doi: dict[str, int] = {}
    by_pmid: dict[str, int] = {}
    by_title: dict[str, list[int]] = {}

    for paper in ordered:
        doi = paper.get("doi") or ""
        pmid = paper.get("pmid") or ""
        title_key = _normalize_title_key(paper.get("title") or "")

        existing_idx: int | None = None
        if doi and doi in by_doi:
            existing_idx = by_doi[doi]
        elif pmid and pmid in by_pmid:
            existing_idx = by_pmid[pmid]
        elif title_key and title_key in by_title:
            for candidate_idx in by_title[title_key]:
                candidate = merged[candidate_idx]
                existing_doi = candidate.get("doi") or ""
                existing_pmid = candidate.get("pmid") or ""
                if doi and existing_doi and doi != existing_doi:
                    continue
                if pmid and existing_pmid and pmid != existing_pmid:
                    continue
                existing_idx = candidate_idx
                break

        if existing_idx is None:
            new_idx = len(merged)
            rec = dict(paper)
            rec["sources"] = list(paper.get("sources") or [])
            merged.append(rec)
            if doi:
                by_doi[doi] = new_idx
            if pmid:
                by_pmid[pmid] = new_idx
            if title_key:
                by_title.setdefault(title_key, []).append(new_idx)
        else:
            existing = merged[existing_idx]
            for src in paper.get("sources") or []:
                if src not in existing["sources"]:
                    existing["sources"].append(src)
            if len(paper.get("abstract") or "") > len(existing.get("abstract") or ""):
                existing["abstract"] = paper["abstract"]
            if not existing.get("doi") and doi:
                existing["doi"] = doi
                by_doi[doi] = existing_idx
            if not existing.get("pmid") and pmid:
                existing["pmid"] = pmid
                by_pmid[pmid] = existing_idx
            if not existing.get("venue") and paper.get("venue"):
                existing["venue"] = paper["venue"]
            if not existing.get("authors") and paper.get("authors"):
                existing["authors"] = paper["authors"]
            if not existing.get("year") and paper.get("year"):
                existing["year"] = paper["year"]
            if not existing.get("url") and paper.get("url"):
                existing["url"] = paper["url"]
            existing["citations"] = max(_safe_int(existing.get("citations"), 0), _safe_int(paper.get("citations"), 0))

    if sort == "citations":
        merged.sort(key=lambda p: (-_safe_int(p.get("citations"), 0), -_safe_int(p.get("year"), 0)))
    elif sort == "date":
        merged.sort(key=lambda p: (-_safe_int(p.get("year"), 0), -_safe_int(p.get("citations"), 0)))

    return merged[:max_papers]


def query_academic_papers(
    query: str,
    max_papers: int = 10,
    sources: list[str] | tuple[str, ...] | str | None = None,
    year_from: int | None = None,
    sort: str = "relevance",
) -> str:
    """Search open scholarly literature APIs (OpenAlex CC0, Europe PMC, and Semantic Scholar).

    Replaces Google Scholar scraping with official, license-clean academic
    search APIs, deduplicating papers across sources by DOI, PMID, and title.

    Parameters
    ----------
    query : str
        The literature search query string.
    max_papers : int, optional
        Maximum number of deduplicated papers to return (default: 10, capped at 25).
    sources : list[str] | str | None, optional
        Subset of ``["openalex", "europe_pmc", "semantic_scholar"]``. Defaults
        to OpenAlex and Europe PMC (plus Semantic Scholar when
        ``SEMANTIC_SCHOLAR_API_KEY`` is configured).
    year_from : int | None, optional
        Only return papers published in or after this year (e.g., ``2022``).
    sort : str, optional
        Ranking order: ``"relevance"`` (default), ``"citations"``, or ``"date"``.

    Returns
    -------
    str
        Formatted paper summaries (title, authors, year, venue, citations,
        DOI/PMID, URL, source(s), and abstract), or an unavailability notice.
    """
    if not isinstance(query, str) or not query.strip():
        return "Academic paper search requires a non-empty query string."
    query_clean = query.strip()

    if not isinstance(sort, str):
        return "Unsupported sort option. Choose from: relevance, citations, date."
    sort_norm = (sort or "relevance").strip().lower()
    if sort_norm not in {"relevance", "citations", "date"}:
        return f"Unsupported sort option '{sort}'. Choose from: relevance, citations, date."

    if isinstance(max_papers, bool):
        return "Invalid max_papers: expected an integer."
    try:
        limit = max(1, min(int(max_papers), 25))
    except (TypeError, ValueError):
        return f"Invalid max_papers={max_papers!r}: expected an integer."

    year_val: int | None = None
    if year_from is not None:
        year_val = _safe_optional_year(year_from)
        if year_val is None or year_val < 1800 or year_val > 2100:
            return f"Invalid year_from={year_from!r}: expected a 4-digit publication year (e.g., 2022)."

    active_sources, invalid = _normalize_academic_sources(sources)
    if invalid:
        return f"Unsupported academic source(s): {', '.join(invalid)}. Choose from: {', '.join(_ACADEMIC_SOURCES)}."
    if not active_sources:
        active_sources = ["openalex", "europe_pmc"]

    per_source_limit = min(25, max(limit, 5))
    buckets: list[list[dict[str, Any]]] = []
    errors: list[str] = []

    for src in active_sources:
        if src == "openalex":
            hits, why = _search_openalex(query_clean, per_source_limit, year_val, sort_norm)
        elif src == "europe_pmc":
            hits, why = _search_europe_pmc(query_clean, per_source_limit, year_val, sort_norm)
        else:
            hits, why = _search_semantic_scholar(query_clean, per_source_limit, year_val)

        if hits is None:
            errors.append(f"{src}: {why}")
        else:
            buckets.append(hits)

    instead = "Search PubMed with query_pubmed() or arXiv with query_arxiv() instead."
    if not buckets:
        return _search_unavailable("Academic paper", "; ".join(errors), instead)

    papers = _merge_academic_papers(buckets, limit, sort_norm)
    if not papers:
        if errors:
            return _search_unavailable("Academic paper", "; ".join(errors), instead)
        return f'No academic papers found for "{query_clean}".'

    blocks: list[str] = []
    if errors:
        blocks.append("Note: some sources were unavailable (" + "; ".join(errors) + ").")

    for paper in papers:
        lines = [f"Title: {paper['title']}"]
        if paper.get("authors"):
            lines.append(f"Authors: {', '.join(paper['authors'])}")
        meta_parts = []
        if paper.get("year"):
            meta_parts.append(f"Year: {paper['year']}")
        if paper.get("venue"):
            meta_parts.append(f"Venue: {paper['venue']}")
        meta_parts.append(f"Citations: {paper.get('citations', 0)}")
        lines.append(" | ".join(meta_parts))
        id_parts = []
        if paper.get("doi"):
            id_parts.append(f"DOI: {paper['doi']}")
        if paper.get("pmid"):
            id_parts.append(f"PMID: {paper['pmid']}")
        id_parts.append(f"Sources: {', '.join(paper.get('sources') or [])}")
        lines.append(" | ".join(id_parts))
        if paper.get("url"):
            lines.append(f"URL: {paper['url']}")
        if paper.get("abstract"):
            lines.append(f"Abstract: {paper['abstract']}")
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def query_scholar(query: str) -> str:
    """Deprecated redirect shim for Google Scholar search.

    Google Scholar scraping is disabled due to Terms of Service restrictions;
    this shim forwards transparently to :func:`query_academic_papers`.
    """
    warnings.warn(
        "query_scholar() is deprecated because Google Scholar scraping is ToS-restricted; "
        "redirecting to query_academic_papers() (OpenAlex, Europe PMC, Semantic Scholar).",
        DeprecationWarning,
        stacklevel=2,
    )
    return query_academic_papers(query=query, max_papers=3)


# NCBI's E-utilities take at most three requests a second from an IP, or ten
# with an API key (https://www.ncbi.nlm.nih.gov/books/NBK25497/), and answer a
# faster client with HTTP 429. Every query_pubmed call in the process - every
# chat's - takes its start time from this one schedule, where a client per call
# kept none. Requests may overlap: the limit is on how often they start.
_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_EUTILS_SPACING_S = 0.34
_EUTILS_SPACING_WITH_KEY_S = 0.11
_EUTILS_TIMEOUT_S = (10, 60)
_EUTILS_RETRY_WAITS_S = (1.0, 2.0, 4.0)
_EUTILS_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_eutils_lock = threading.Lock()
_eutils_next_start = 0.0  # time.monotonic() before which no request may start


def _eutils_request(utility: str, params: dict) -> requests.Response:
    """One E-utilities request, started once NCBI's rate limit allows.

    It is a POST: a GET would carry ``NCBI_API_KEY`` in its URL, which a
    connection error quotes, and that message reaches the agent and the log.
    """
    global _eutils_next_start
    api_key = credentials.getenv("NCBI_API_KEY")
    identity = {"tool": "Biomni-AD", "email": os.environ.get("NCBI_EMAIL"), "api_key": api_key}
    with _eutils_lock:
        now = time.monotonic()
        start = max(now, _eutils_next_start)
        _eutils_next_start = start + (_EUTILS_SPACING_WITH_KEY_S if api_key else _EUTILS_SPACING_S)
    time.sleep(start - now)
    data = {**params, **{name: value for name, value in identity.items() if value}}
    return requests.post(f"{_EUTILS}/{utility}", data=data, timeout=_EUTILS_TIMEOUT_S)


def _describe_eutils(response: requests.Response) -> str:
    why = f"NCBI answered HTTP {response.status_code}"
    try:
        body = response.json()
    except ValueError:
        body = None
    # NCBI's own explanation, such as "API rate limit exceeded". Only that field:
    # the rest of an error body echoes the API key it was sent.
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, str) and error:
        why += f" ({error})"
    return why


def _eutils(utility: str, params: dict) -> tuple[requests.Response | None, str]:
    """NCBI's 200 answer to ``params``, or ``None`` and why there is none."""
    response, why, _ = _get_with_retries(
        lambda: _eutils_request(utility, params), _describe_eutils, _EUTILS_RETRY_WAITS_S, _EUTILS_RETRY_STATUSES
    )
    if response is not None and response.status_code != requests.codes.ok:
        return None, why
    return response, why


def _pubmed_search(term: str, max_papers: int) -> tuple[dict | None, str]:
    """PubMed's search result for ``term``, most relevant first, or ``None`` and why there is none."""
    params = {"db": "pubmed", "term": term, "retmax": max_papers, "sort": "relevance", "retmode": "json"}
    response, why = _eutils("esearch.fcgi", params)
    if response is None:
        return None, why
    try:
        result = response.json()["esearchresult"]
    except (ValueError, KeyError, TypeError):
        return None, "NCBI answered with something other than search results"
    if not isinstance(result, dict):
        return None, "NCBI answered with something other than search results"
    if result.get("ERROR"):
        return None, f"NCBI could not run the search ({result['ERROR']})"
    return result, ""


def _pubmed_records(pmids: list[str]) -> tuple[list[dict[str, str]] | None, str]:
    """The PubMed records of ``pmids``, in that order, or ``None`` and why there are none."""
    response, why = _eutils("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})
    if response is None:
        return None, why
    try:
        root = ET.fromstring(response.content)
    except ET.ParseError:
        return None, "NCBI answered with something other than PubMed records"
    records = [_pubmed_record(r) for r in root if r.tag in ("PubmedArticle", "PubmedBookArticle")]
    order = {pmid: i for i, pmid in enumerate(pmids)}
    return sorted(records, key=lambda r: order.get(r["pmid"], len(order))), ""


def _xml_text(element: ET.Element | None) -> str:
    """All of ``element``'s text, including what is inside markup such as ``<i>`` or ``<sub>``."""
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _pubmed_record(record: ET.Element) -> dict[str, str]:
    """A PubmedArticle, or a PubmedBookArticle such as a GeneReviews chapter, as query_pubmed shows it."""
    if record.tag == "PubmedBookArticle":
        doc = "BookDocument"
        book_title = _xml_text(record.find(f"{doc}/Book/BookTitle"))
        publisher = _xml_text(record.find(f"{doc}/Book/Publisher/PublisherName"))
        title = _xml_text(record.find(f"{doc}/ArticleTitle")) or book_title
        venue = f"{book_title} ({publisher})" if publisher else book_title
        dates: tuple[str, ...] = (f"{doc}/ContributionDate/Year", f"{doc}/Book/PubDate/Year")
        abstract = record.find(f"{doc}/Abstract")
        pmid = record.findtext(f"{doc}/PMID", "")
    else:
        article = "MedlineCitation/Article"
        title = _xml_text(record.find(f"{article}/ArticleTitle"))
        venue = _xml_text(record.find(f"{article}/Journal/Title"))
        issue_date = f"{article}/Journal/JournalIssue/PubDate"
        dates = (f"{issue_date}/Year", f"{issue_date}/MedlineDate", f"{article}/ArticleDate/Year")
        abstract = record.find(f"{article}/Abstract")
        pmid = record.findtext("MedlineCitation/PMID", "")
    year = next((m.group() for path in dates if (m := re.search(r"\d{4}", record.findtext(path, "")))), "")
    sections = []
    parts = abstract.findall("AbstractText") if abstract is not None else []
    for part in parts:
        text = _xml_text(part)
        label = part.get("Label")
        if text:
            sections.append(f"{label}: {text}" if label and label != "UNLABELLED" else text)
    return {"pmid": pmid, "title": title, "abstract": "\n".join(sections), "venue": venue, "year": year}


_BOOLEAN_OPERATORS = frozenset({"AND", "OR", "NOT"})


def _shorter_queries(query: str, max_shorter: int) -> list[str]:
    """``query``, then up to ``max_shorter`` distinct versions of it with the last words dropped."""
    words = query.split()
    queries = [query]
    for drop in range(1, max_shorter + 1):
        kept = words[:-drop]
        while kept and kept[-1].upper() in _BOOLEAN_OPERATORS:
            kept.pop()
        shorter = " ".join(kept)
        if shorter and shorter not in queries:
            queries.append(shorter)
    return queries


def _quoted(items: list[str], conjunction: str) -> str:
    quoted = [f'"{item}"' for item in items]
    return quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} {conjunction} {quoted[-1]}"


def query_pubmed(query: str, max_papers: int = 10, max_retries: int = 3) -> str:
    """Query PubMed for papers based on the provided search query, most relevant first.

    When nothing matches, the query is tried again, up to ``max_retries`` times,
    with its last words dropped; the answer then says which query found the papers.

    Parameters
    ----------
    - query (str): The search query string.
    - max_papers (int): The maximum number of papers to retrieve (default: 10).
    - max_retries (int): Maximum number of retries with a shorter query (default: 3).

    Returns
    -------
    - str: Title, abstract, journal, year and PMID of each paper, or why there are none.

    """
    instead = (
        "Search academic literature with query_academic_papers() or arXiv with query_arxiv() instead, "
        "or PubMed again later."
    )
    tried: list[str] = []
    for term in _shorter_queries(query, max_retries):
        found, why = _pubmed_search(term, max_papers)
        if found is None:
            return _search_unavailable("PubMed", why, instead)
        tried.append(term)
        if found.get("idlist"):
            break
    else:
        return f"No papers found on PubMed for {_quoted(tried, 'or')}."
    papers, why = _pubmed_records(found["idlist"])
    if papers is None:
        return _search_unavailable("PubMed", why, instead)
    if not papers:
        return _search_unavailable("PubMed", "NCBI listed matching papers but sent none of their records", instead)
    notes = []
    if term != query:
        notes.append(f'No papers matched "{query}" on PubMed, so these are for the shorter query "{term}".')
    # PubMed leaves out of a search the words it does not know, and says so only here.
    unknown = (found.get("errorlist") or {}).get("phrasesnotfound") or []
    if unknown:
        notes.append(
            f"PubMed does not recognise {_quoted(unknown, 'and')}, so it searched without "
            f"{'it' if len(unknown) == 1 else 'them'}."
        )
    results = [
        f"Title: {p['title']}\nAbstract: {p['abstract']}\nJournal: {p['venue']}\nYear: {p['year']}\nPMID: {p['pmid']}"
        for p in papers
    ]
    return "\n\n".join([" ".join(notes), *results] if notes else results)


_WEB_SEARCH_TIMEOUT_S = (10, 30)
_WEB_SEARCH_RETRY_WAITS_S = (1.0, 2.0)
_WEB_SEARCH_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


def _resolve_web_search_backend(provider: str | None = None) -> tuple[str | None, str | None, str | None]:
    """Return ``(provider_name, credential_or_url, error_message)`` for web search."""
    return resolve_web_search_backend(provider)


def _normalize_domains(
    include_domains: list[str] | tuple[str, ...] | str | None,
) -> tuple[list[str] | None, str | None]:
    if include_domains is None:
        return None, None
    if isinstance(include_domains, str):
        cleaned = [part.strip() for part in include_domains.split(",") if part.strip()]
        return (cleaned or None), None
    if isinstance(include_domains, list | tuple | set):
        cleaned = []
        for item in include_domains:
            if item is None:
                continue
            if not isinstance(item, str):
                return None, "include_domains entries must be strings"
            dom = item.strip()
            if dom:
                cleaned.append(dom)
        return (cleaned or None), None
    return None, "include_domains must be a string or list of domain strings"


def _web_search_tavily(
    query: str,
    num_results: int,
    api_key: str,
    topic: str,
    include_domains: list[str] | None,
) -> tuple[list[dict[str, str]] | None, str]:
    payload: dict[str, Any] = {
        "query": query,
        "max_results": num_results,
        "topic": topic if topic in {"general", "news", "finance"} else "general",
    }
    if include_domains:
        payload["include_domains"] = list(include_domains)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    response, why, _ = _get_with_retries(
        lambda: requests.post(
            "https://api.tavily.com/search", json=payload, headers=headers, timeout=_WEB_SEARCH_TIMEOUT_S
        ),
        lambda r: f"Tavily answered HTTP {r.status_code}",
        _WEB_SEARCH_RETRY_WAITS_S,
        _WEB_SEARCH_RETRY_STATUSES,
    )
    if response is None or response.status_code != requests.codes.ok:
        return None, _scrub_secret(why or "Tavily request failed", api_key)
    try:
        data = response.json()
    except ValueError as exc:
        return None, f"Tavily returned invalid JSON ({exc})"
    if not isinstance(data, dict):
        return None, "Tavily returned an unexpected JSON payload"
    raw_results = data.get("results")
    if raw_results is None:
        raw_results = []
    if not isinstance(raw_results, list):
        return None, "Tavily returned a malformed results list"
    results = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        results.append(
            {
                "title": str(item.get("title") or ""),
                "url": str(item.get("url") or ""),
                "snippet": " ".join(str(item.get("content") or "").split()),
            }
        )
    return results[:num_results], ""


def _web_search_brave(
    query: str,
    num_results: int,
    api_key: str,
    include_domains: list[str] | None,
) -> tuple[list[dict[str, str]] | None, str]:
    q = query
    if include_domains:
        site_clause = " OR ".join(f"site:{dom}" for dom in include_domains)
        if site_clause:
            q = f"{query} ({site_clause})"
    headers = {"X-Subscription-Token": api_key, "Accept": "application/json"}
    params = {"q": q, "count": num_results}
    response, why, _ = _get_with_retries(
        lambda: requests.get(
            "https://api.search.brave.com/res/v1/web/search",
            params=params,
            headers=headers,
            timeout=_WEB_SEARCH_TIMEOUT_S,
        ),
        lambda r: f"Brave Search answered HTTP {r.status_code}",
        _WEB_SEARCH_RETRY_WAITS_S,
        _WEB_SEARCH_RETRY_STATUSES,
    )
    if response is None or response.status_code != requests.codes.ok:
        return None, _scrub_secret(why or "Brave Search request failed", api_key)
    try:
        data = response.json()
    except ValueError as exc:
        return None, f"Brave Search returned invalid JSON ({exc})"
    if not isinstance(data, dict):
        return None, "Brave Search returned an unexpected JSON payload"
    web_obj = data.get("web")
    if web_obj is None:
        raw: Any = []
    elif isinstance(web_obj, dict):
        raw = web_obj.get("results") or []
    else:
        return None, "Brave Search returned a malformed web section"
    if not isinstance(raw, list):
        return None, "Brave Search returned a malformed results list"
    results = [
        {
            "title": str(item.get("title") or ""),
            "url": str(item.get("url") or ""),
            "snippet": " ".join(str(item.get("description") or "").split()),
        }
        for item in raw
        if isinstance(item, dict)
    ]
    return results[:num_results], ""


def _web_search_exa(
    query: str,
    num_results: int,
    api_key: str,
    include_domains: list[str] | None,
) -> tuple[list[dict[str, str]] | None, str]:
    payload: dict[str, Any] = {
        "query": query,
        "numResults": num_results,
        "contents": {"highlights": True},
    }
    if include_domains:
        payload["includeDomains"] = list(include_domains)
    headers = {"x-api-key": api_key, "Content-Type": "application/json", "Accept": "application/json"}
    response, why, _ = _get_with_retries(
        lambda: requests.post(
            "https://api.exa.ai/search", json=payload, headers=headers, timeout=_WEB_SEARCH_TIMEOUT_S
        ),
        lambda r: f"Exa answered HTTP {r.status_code}",
        _WEB_SEARCH_RETRY_WAITS_S,
        _WEB_SEARCH_RETRY_STATUSES,
    )
    if response is None or response.status_code != requests.codes.ok:
        return None, _scrub_secret(why or "Exa request failed", api_key)
    try:
        data = response.json()
    except ValueError as exc:
        return None, f"Exa returned invalid JSON ({exc})"
    if not isinstance(data, dict):
        return None, "Exa returned an unexpected JSON payload"
    raw_results = data.get("results")
    if raw_results is None:
        raw_results = []
    if not isinstance(raw_results, list):
        return None, "Exa returned a malformed results list"
    results = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        highlights = item.get("highlights")
        if isinstance(highlights, list) and highlights:
            snippet = " ".join(str(h) for h in highlights[:2])
        else:
            snippet = str(item.get("text") or "")[:500]
        results.append(
            {
                "title": str(item.get("title") or ""),
                "url": str(item.get("url") or ""),
                "snippet": " ".join(snippet.split()),
            }
        )
    return results[:num_results], ""


def _web_search_serper(
    query: str,
    num_results: int,
    api_key: str,
    include_domains: list[str] | None,
) -> tuple[list[dict[str, str]] | None, str]:
    q = query
    if include_domains:
        site_clause = " OR ".join(f"site:{dom}" for dom in include_domains)
        if site_clause:
            q = f"{query} ({site_clause})"
    payload = {"q": q, "num": num_results}
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json", "Accept": "application/json"}
    response, why, _ = _get_with_retries(
        lambda: requests.post(
            "https://google.serper.dev/search", json=payload, headers=headers, timeout=_WEB_SEARCH_TIMEOUT_S
        ),
        lambda r: f"Serper answered HTTP {r.status_code}",
        _WEB_SEARCH_RETRY_WAITS_S,
        _WEB_SEARCH_RETRY_STATUSES,
    )
    if response is None or response.status_code != requests.codes.ok:
        return None, _scrub_secret(why or "Serper request failed", api_key)
    try:
        data = response.json()
    except ValueError as exc:
        return None, f"Serper returned invalid JSON ({exc})"
    if not isinstance(data, dict):
        return None, "Serper returned an unexpected JSON payload"
    organic = data.get("organic")
    if organic is None:
        organic = []
    if not isinstance(organic, list):
        return None, "Serper returned a malformed organic results list"
    results = [
        {
            "title": str(item.get("title") or ""),
            "url": str(item.get("link") or ""),
            "snippet": " ".join(str(item.get("snippet") or "").split()),
        }
        for item in organic
        if isinstance(item, dict)
    ]
    return results[:num_results], ""


def _web_search_searxng(
    query: str,
    num_results: int,
    base_url: str,
    include_domains: list[str] | None,
) -> tuple[list[dict[str, str]] | None, str]:
    q = query
    if include_domains:
        site_clause = " OR ".join(f"site:{dom}" for dom in include_domains)
        if site_clause:
            q = f"{query} ({site_clause})"
    headers = {"User-Agent": _SCHOLARLY_USER_AGENT, "Accept": "application/json"}
    api_key = (credentials.getenv("SEARXNG_API_KEY") or "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    params = {"q": q, "format": "json"}
    endpoint = f"{base_url}/search"
    # Disable redirects so a compromised or misconfigured SearXNG endpoint
    # cannot bounce the request (or Authorization header) to link-local IMDS.
    response, why, _ = _get_with_retries(
        lambda: requests.get(
            endpoint,
            params=params,
            headers=headers,
            timeout=_WEB_SEARCH_TIMEOUT_S,
            allow_redirects=False,
        ),
        lambda r: f"SearXNG answered HTTP {r.status_code}",
        _WEB_SEARCH_RETRY_WAITS_S,
        _WEB_SEARCH_RETRY_STATUSES,
    )
    if response is None or response.status_code != requests.codes.ok:
        return None, _scrub_secret(why or "SearXNG request failed", api_key)
    try:
        data = response.json()
    except ValueError as exc:
        return None, f"SearXNG returned invalid JSON ({exc})"
    if not isinstance(data, dict):
        return None, "SearXNG returned an unexpected JSON payload"
    raw_results = data.get("results")
    if raw_results is None:
        raw_results = []
    if not isinstance(raw_results, list):
        return None, "SearXNG returned a malformed results list"
    results = [
        {
            "title": str(item.get("title") or ""),
            "url": str(item.get("url") or ""),
            "snippet": " ".join(str(item.get("content") or "").split()),
        }
        for item in raw_results
        if isinstance(item, dict)
    ]
    return results[:num_results], ""


def search_web(
    query: str,
    num_results: int = 5,
    provider: str | None = None,
    topic: str = "general",
    include_domains: list[str] | str | None = None,
) -> str:
    """Search the web via a configured, license-clean official search API.

    Supports Tavily (``TAVILY_API_KEY``), Brave Search (``BRAVE_API_KEY``),
    Exa (``EXA_API_KEY``), Serper (``SERPER_API_KEY``), or self-hosted SearXNG
    (``SEARXNG_URL``). Replaces Google HTML scraping.

    Parameters
    ----------
    query : str
        The web search query string.
    num_results : int, optional
        Number of results to return (default: 5, capped at 20).
    provider : str | None, optional
        Explicit backend (``"tavily"``, ``"brave"``, ``"exa"``, ``"serper"``,
        or ``"searxng"``). Defaults to ``BIOMNI_WEB_SEARCH_PROVIDER`` or the
        first configured backend.
    topic : str, optional
        Search topic hint for providers that support it (``"general"`` or ``"news"``).
    include_domains : list[str] | str | None, optional
        Optional domain allowlist (list or comma-separated string) to restrict
        search results.

    Returns
    -------
    str
        Formatted ``Title / URL / Snippet`` blocks, or an unavailability notice.
    """
    if not isinstance(query, str) or not query.strip():
        return "Web search requires a non-empty query string."
    query_clean = query.strip()

    if isinstance(num_results, bool):
        return "Invalid num_results: expected an integer."
    try:
        limit = max(1, min(int(num_results), 20))
    except (TypeError, ValueError):
        return f"Invalid num_results={num_results!r}: expected an integer."

    domains, domain_err = _normalize_domains(include_domains)
    if domain_err:
        return f"Invalid include_domains: {domain_err}."

    topic_clean = topic.strip().lower() if isinstance(topic, str) else "general"

    instead = "Search the literature with query_academic_papers(), query_pubmed(), or query_arxiv() instead."
    backend, cred_or_url, config_err = _resolve_web_search_backend(provider)
    if config_err or not backend or not cred_or_url:
        return _search_unavailable("Web", config_err or "no web search provider is configured", instead)

    if backend == "tavily":
        results, why = _web_search_tavily(query_clean, limit, cred_or_url, topic_clean, domains)
    elif backend == "brave":
        results, why = _web_search_brave(query_clean, limit, cred_or_url, domains)
    elif backend == "exa":
        results, why = _web_search_exa(query_clean, limit, cred_or_url, domains)
    elif backend == "serper":
        results, why = _web_search_serper(query_clean, limit, cred_or_url, domains)
    else:
        results, why = _web_search_searxng(query_clean, limit, cred_or_url, domains)

    if results is None:
        return _search_unavailable(f"Web ({backend})", why, instead)
    if not results:
        return f'No web results found via {backend} for "{query_clean}".'

    blocks = [f"Title: {item['title']}\nURL: {item['url']}\nSnippet: {item['snippet']}" for item in results]
    return "\n\n".join(blocks)


def search_google(query: str, num_results: int = 3, language: str = "en") -> str:
    """Deprecated redirect shim for web search.

    Google HTML scraping is disabled due to Terms of Service restrictions and
    automated request blocking; this shim forwards transparently to
    :func:`search_web`.
    """
    warnings.warn(
        "search_google() is deprecated because Google scraping is ToS-restricted; redirecting to search_web().",
        DeprecationWarning,
        stacklevel=2,
    )
    del language  # Retained for backwards-compatible signature.
    return search_web(query=query, num_results=num_results)


def advanced_web_search_claude(
    query: str,
    max_searches: int = 1,
    max_retries: int = 3,
) -> str:
    """
    Initiate an advanced web search by launching a specialized agent to collect relevant information and citations through multiple rounds of web searches for a given query.
    Craft the query carefully for the search agent to find the most relevant information.

    Parameters
    ----------
    query : str
        The search phrase you want Claude to look up.
    max_searches : int, optional
        Upper-bound on searches Claude may issue inside this request.
    max_retries : int, optional
        Maximum number of retry attempts with exponential backoff.

    Returns
    -------
    full_text : str
        A formatted string containing the full text response from Claude and the citations.
    """
    import random

    import anthropic

    from biomni.config import default_config
    from biomni.tool.availability import claude_web_search_problem

    # Checked here as well as when the tool list is built, because generated
    # code can import the function whether or not it was advertised - and
    # behind the LLM proxy a direct call to Anthropic must never be made.
    problem = claude_web_search_problem()
    if problem:
        raise RuntimeError(problem)

    # ANTHROPIC_API_KEY only. default_config.api_key belongs to a custom model
    # endpoint, and sending it to api.anthropic.com would hand that endpoint's
    # credential to a third party.
    client = anthropic.Anthropic(api_key=credentials.getenv("ANTHROPIC_API_KEY"))
    model = default_config.llm
    tool_def = {
        "type": "web_search_20250305",
        "name": "web_search",
        "max_uses": max_searches,
    }

    delay = random.randint(1, 10)
    error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=4096,
                messages=[{"role": "user", "content": query}],
                tools=[tool_def],
            )

            paragraphs, citations = [], []
            response.content = response.content
            formatted_response = ""
            for blk in response.content:
                if blk.type == "text":
                    paragraphs.append(blk.text)
                    formatted_response += blk.text

                    if blk.citations:
                        for cite in blk.citations:
                            citations.append({"url": cite.url, "title": cite.title, "cited_text": cite.cited_text})
                            formatted_response += f"(Citation: {cite.title} - {cite.url})"
            return formatted_response

        except Exception as e:
            error = e
            if attempt < max_retries:
                time.sleep(delay)
                delay *= 2
    print(f"Error performing web search after {max_retries} attempts: {error}")
    return f"Error performing web search after {max_retries} attempts: {error}"


def extract_url_content(url: str) -> str:
    """Extract the text content of a webpage using requests and BeautifulSoup.

    Args:
        url: Webpage URL to extract content from

    Returns:
        Text content of the webpage

    """
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)

    # Check if the response is in text format
    if "text/plain" in response.headers.get("Content-Type", "") or "application/json" in response.headers.get(
        "Content-Type", ""
    ):
        return response.text.strip()  # Return plain text or JSON response directly

    # If it's HTML, use BeautifulSoup to parse
    soup = BeautifulSoup(response.text, "html.parser")

    # Try to find main content first, fallback to body
    content = soup.find("main") or soup.find("article") or soup.body

    # Remove unwanted elements
    for element in content(["script", "style", "nav", "header", "footer", "aside", "iframe"]):
        element.decompose()

    # Extract text with better formatting
    paragraphs = content.find_all(["p", "h1", "h2", "h3", "h4", "h5", "h6"])
    cleaned_text = []

    for p in paragraphs:
        text = p.get_text().strip()
        if text:  # Only add non-empty paragraphs
            cleaned_text.append(text)

    return "\n\n".join(cleaned_text)


def extract_pdf_content(url: str) -> str:
    """Extract the text content of a PDF file given its URL.

    Args:
        url: URL of the PDF file to extract text from

    Returns:
        The extracted text content from the PDF

    """
    try:
        # Check if the URL ends with .pdf
        if not url.lower().endswith(".pdf"):
            # If not, try to find a PDF link on the page
            response = requests.get(url, timeout=30)
            if response.status_code == 200:
                # Look for PDF links in the HTML content
                pdf_links = re.findall(r'href=[\'"]([^\'"]+\.pdf)[\'"]', response.text)
                if pdf_links:
                    # Use the first PDF link found
                    if not pdf_links[0].startswith("http"):
                        # Handle relative URLs
                        base_url = "/".join(url.split("/")[:3])
                        url = base_url + pdf_links[0] if pdf_links[0].startswith("/") else base_url + "/" + pdf_links[0]
                    else:
                        url = pdf_links[0]
                else:
                    return f"No PDF file found at {url}. Please provide a direct link to a PDF file."

        # Download the PDF
        response = requests.get(url, timeout=30)

        # Check if we actually got a PDF file (by checking content type or magic bytes)
        content_type = response.headers.get("Content-Type", "").lower()
        if "application/pdf" not in content_type and not response.content.startswith(b"%PDF"):
            return f"The URL did not return a valid PDF file. Content type: {content_type}"

        pdf_file = BytesIO(response.content)

        # Prefer pypdf (BSD-3-Clause); fall back to legacy PyPDF2 if a caller
        # environment has not migrated yet.
        try:
            import pypdf as _pdf_lib
        except ImportError:
            try:
                import PyPDF2 as _pdf_lib  # type: ignore[no-redef]
            except ImportError as exc:
                raise ImportError("pypdf is required for PDF text extraction. Install with: pip install pypdf") from exc

        text = ""
        try:
            pdf_reader = _pdf_lib.PdfReader(pdf_file)
            for page in pdf_reader.pages:
                text += (page.extract_text() or "") + "\n\n"
        except Exception as e:
            print(f"Error extracting text from PDF: {str(e)}")

        # Clean up the text
        text = re.sub(r"\s+", " ", text).strip()

        if not text:
            return "The PDF file did not contain any extractable text. It may be an image-based PDF requiring OCR."

        return text

    except requests.exceptions.RequestException as e:
        return f"Error downloading PDF: {str(e)}"
    except Exception as e:
        return f"Error extracting text from PDF: {str(e)}"
