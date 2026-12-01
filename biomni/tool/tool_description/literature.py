description = [
    {
        "description": "Fetches supplementary information for a paper given its DOI "
        "and saves it to a specified directory.",
        "name": "fetch_supplementary_info_from_doi",
        "optional_parameters": [
            {
                "default": "supplementary_info",
                "description": "Directory to save supplementary files",
                "name": "output_dir",
                "type": "str",
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "The paper DOI",
                "name": "doi",
                "type": "str",
            }
        ],
    },
    {
        "description": "Query arXiv for papers based on the provided search query.",
        "name": "query_arxiv",
        "optional_parameters": [
            {
                "default": 10,
                "description": "The maximum number of papers to retrieve.",
                "name": "max_papers",
                "type": "int",
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "The search query string.",
                "name": "query",
                "type": "str",
            }
        ],
    },
    {
        "description": "Search open scholarly literature APIs (OpenAlex CC0, Europe PMC including bioRxiv/medRxiv, and Semantic Scholar) with DOI/PMID deduplication and citation metadata.",
        "name": "query_academic_papers",
        "optional_parameters": [
            {
                "default": 10,
                "description": "Maximum number of deduplicated papers to return (up to 25).",
                "name": "max_papers",
                "type": "int",
            },
            {
                "default": None,
                "description": "Subset of ['openalex', 'europe_pmc', 'semantic_scholar'] to query.",
                "name": "sources",
                "type": "List[str]",
            },
            {
                "default": None,
                "description": "Minimum publication year filter (e.g., 2022).",
                "name": "year_from",
                "type": "int",
            },
            {
                "default": "relevance",
                "description": "Ranking order: 'relevance', 'citations', or 'date'.",
                "name": "sort",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "The scholarly literature search query string.",
                "name": "query",
                "type": "str",
            }
        ],
    },
    {
        "description": "Query PubMed for papers based on the provided search query, most relevant first, "
        "and return each paper's title, abstract, journal, year and PMID.",
        "name": "query_pubmed",
        "optional_parameters": [
            {
                "default": 10,
                "description": "The maximum number of papers to retrieve.",
                "name": "max_papers",
                "type": "int",
            },
            {
                "default": 3,
                "description": "When nothing matches, how many times to search again, each time with one more "
                "word dropped from the end of the query.",
                "name": "max_retries",
                "type": "int",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "The search query string.",
                "name": "query",
                "type": "str",
            }
        ],
    },
    {
        "description": "Search the web via a configured official search API (Tavily, Brave Search, Exa, Serper, or self-hosted SearXNG) and return formatted Title / URL / Snippet results.",
        "name": "search_web",
        "optional_parameters": [
            {
                "default": 5,
                "description": "Number of results to return (up to 20).",
                "name": "num_results",
                "type": "int",
            },
            {
                "default": None,
                "description": "Explicit provider ('tavily', 'brave', 'exa', 'serper', or 'searxng').",
                "name": "provider",
                "type": "str",
            },
            {
                "default": "general",
                "description": "Topic hint ('general' or 'news').",
                "name": "topic",
                "type": "str",
            },
            {
                "default": None,
                "description": "Optional list of domains to restrict results to.",
                "name": "include_domains",
                "type": "List[str]",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": 'The web search query (e.g., "protocol text or biomedical question")',
                "name": "query",
                "type": "str",
            }
        ],
    },
    {
        "description": "Extract the text content of a webpage using requests and BeautifulSoup.",
        "name": "extract_url_content",
        "optional_parameters": [],
        "required_parameters": [
            {
                "default": None,
                "description": "Webpage URL to extract content from",
                "name": "url",
                "type": "str",
            }
        ],
    },
    {
        "description": "Extract text content from a PDF file.",
        "name": "extract_pdf_content",
        "optional_parameters": [],
        "required_parameters": [
            {
                "default": None,
                "description": "URL of the PDF file",
                "name": "url",
                "type": "str",
            }
        ],
    },
    {
        "description": "Initiate an advanced web search by launching a specialized agent to collect relevant information and citations through multiple rounds of web searches for a given query.",
        "name": "advanced_web_search_claude",
        "optional_parameters": [
            {
                "default": 1,
                "description": "Maximum number of searches",
                "name": "max_searches",
                "type": "int",
            },
            {
                "default": 3,
                "description": "Maximum number of retry attempts with modified queries.",
                "name": "max_retries",
                "type": "int",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "The search query string.",
                "name": "query",
                "type": "str",
            }
        ],
    },
]
