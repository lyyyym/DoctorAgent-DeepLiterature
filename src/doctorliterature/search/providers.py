from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List

import requests


@dataclass
class SearchResult:
    title: str
    snippet: str
    url: str
    source: str

    def to_dict(self) -> dict:
        return asdict(self)


class PubMedProvider:
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def search(self, query: str, max_results: int) -> List[SearchResult]:
        search_response = requests.get(
            f"{self.base_url}/esearch.fcgi",
            params={
                "db": "pubmed",
                "retmode": "json",
                "retmax": max_results,
                "term": query,
            },
            timeout=60,
        )
        search_response.raise_for_status()
        ids = search_response.json().get("esearchresult", {}).get("idlist", [])
        if not ids:
            return []

        summary_response = requests.get(
            f"{self.base_url}/esummary.fcgi",
            params={
                "db": "pubmed",
                "retmode": "json",
                "id": ",".join(ids),
            },
            timeout=60,
        )
        summary_response.raise_for_status()
        summary_data = summary_response.json().get("result", {})

        results: List[SearchResult] = []
        for pmid in ids:
            item = summary_data.get(pmid, {})
            title = item.get("title", "").strip()
            pubdate = item.get("pubdate", "").strip()
            source = item.get("source", "PubMed").strip()
            authors = ", ".join(author.get("name", "") for author in item.get("authors", [])[:3])
            snippet_parts = [part for part in [source, pubdate, authors] if part]
            results.append(
                SearchResult(
                    title=title or f"PubMed {pmid}",
                    snippet=" | ".join(snippet_parts),
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    source="pubmed",
                )
            )
        return results


class SerpAPIProvider:
    def __init__(self, api_url: str, api_key: str, gl: str, hl: str):
        self.api_url = api_url
        self.api_key = api_key
        self.gl = gl
        self.hl = hl

    def search(self, query: str, max_results: int) -> List[SearchResult]:
        if not self.api_key:
            return []
        response = requests.get(
            self.api_url,
            params={
                "q": query,
                "api_key": self.api_key,
                "engine": "google",
                "gl": self.gl,
                "hl": self.hl,
                "num": max_results,
            },
            timeout=60,
        )
        response.raise_for_status()
        organic_results = response.json().get("organic_results", [])[:max_results]
        results: List[SearchResult] = []
        for item in organic_results:
            results.append(
                SearchResult(
                    title=(item.get("title") or "").strip(),
                    snippet=(item.get("snippet") or "").strip(),
                    url=(item.get("link") or "").strip(),
                    source="serpapi",
                )
            )
        return results
