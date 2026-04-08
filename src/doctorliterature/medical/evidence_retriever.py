from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

from doctorliterature.config import Settings
from doctorliterature.medical.contracts import EvidenceBundle, EvidenceItem
from doctorliterature.search.providers import PubMedProvider, SearchResult, SerpAPIProvider

AUTHORITY_ORDER = {
    "guideline": 0,
    "review": 1,
    "trial": 2,
    "drug_label": 3,
    "web": 4,
}


class EvidenceRetriever:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.config = settings.evidence
        self.available_providers = {}

        for name in self.config.providers:
            normalized = name.lower()
            if normalized == "pubmed":
                self.available_providers["pubmed"] = PubMedProvider()
            elif normalized == "serpapi":
                self.available_providers["serpapi"] = SerpAPIProvider(
                    api_url=self.config.serpapi.api_url,
                    api_key=self.config.serpapi.api_key,
                    gl=self.config.serpapi.gl,
                    hl=self.config.serpapi.hl,
                )

    def retrieve(self, plan: Dict | None = None) -> Dict:
        bundle = EvidenceBundle(
            clinical_questions=list((plan or {}).get("clinical_questions") or []),
            queries=list((plan or {}).get("queries") or []),
        )
        query_specs = list((plan or {}).get("queries") or [])
        if not query_specs:
            return bundle.to_dict()

        collected: List[EvidenceItem] = []
        for spec in query_specs:
            query = str(spec.get("query", "")).strip()
            intent = str(spec.get("intent", "web")).strip().lower() or "web"
            providers = [str(item).lower() for item in spec.get("providers", []) if str(item).lower() in self.available_providers]
            if not query or not providers:
                continue
            for provider_name in providers:
                provider = self.available_providers.get(provider_name)
                if provider is None:
                    continue
                try:
                    results: List[SearchResult] = provider.search(query, self.config.max_results_per_provider)
                except Exception:
                    continue
                for result in results:
                    item = EvidenceItem(
                        title=result.title,
                        snippet=result.snippet,
                        url=result.url,
                        source=provider_name,
                        evidence_type=self._classify_evidence_type(intent, result),
                        query=query,
                        query_intent=intent,
                    )
                    if item.title or item.snippet or item.url:
                        collected.append(item)

        deduped = self._deduplicate(collected)
        grouped = self._group_by_type(deduped)
        selected = self._select_evidence(deduped)

        bundle.guideline_evidence = grouped["guideline"]
        bundle.review_evidence = grouped["review"]
        bundle.trial_evidence = grouped["trial"]
        bundle.drug_label_evidence = grouped["drug_label"]
        bundle.web_evidence = grouped["web"]
        bundle.selected_evidence = selected
        bundle.evidence_gaps = self._build_gaps(bundle)
        bundle.adequacy = self._judge_adequacy(bundle)
        bundle.citations = [
            {
                "title": item.title,
                "source": item.source,
                "url": item.url,
                "evidence_type": item.evidence_type,
            }
            for item in selected
        ]
        bundle.summary = self._build_summary(bundle)
        return bundle.to_dict()

    def _deduplicate(self, items: Iterable[EvidenceItem]) -> List[EvidenceItem]:
        seen = set()
        unique: List[EvidenceItem] = []
        for item in items:
            key = ((item.title or "").strip().lower(), (item.url or "").strip().lower())
            if key in seen:
                continue
            seen.add(key)
            unique.append(item)
        return unique

    def _classify_evidence_type(self, intent: str, result: SearchResult) -> str:
        text = f"{result.title} {result.snippet} {result.url}".lower()
        if "guideline" in text or "consensus" in text or intent == "guideline":
            return "guideline"
        if "systematic review" in text or "meta-analysis" in text or intent == "review":
            return "review"
        if "randomized" in text or "trial" in text or intent == "trial":
            return "trial"
        if "prescribing information" in text or "label" in text or "fda" in text or intent == "drug_label":
            return "drug_label"
        return "web"

    def _group_by_type(self, items: List[EvidenceItem]) -> Dict[str, List[EvidenceItem]]:
        grouped: Dict[str, List[EvidenceItem]] = {
            "guideline": [],
            "review": [],
            "trial": [],
            "drug_label": [],
            "web": [],
        }
        for item in items:
            grouped.setdefault(item.evidence_type, grouped["web"]).append(item)
        return grouped

    def _select_evidence(self, items: List[EvidenceItem]) -> List[EvidenceItem]:
        ranked = sorted(
            items,
            key=lambda item: (
                AUTHORITY_ORDER.get(item.evidence_type, 99),
                0 if item.source == "pubmed" else 1,
                len(item.snippet or ""),
            ),
        )
        selected: List[EvidenceItem] = []
        for item in ranked[:6]:
            item.selected = True
            selected.append(item)
        return selected

    def _build_gaps(self, bundle: EvidenceBundle) -> List[str]:
        gaps: List[str] = []
        if not bundle.guideline_evidence:
            gaps.append("No guideline-level evidence retrieved.")
        if not bundle.review_evidence:
            gaps.append("No review-level evidence retrieved.")
        if not bundle.selected_evidence:
            gaps.append("No high-priority evidence selected.")
        return gaps[:4]

    def _judge_adequacy(self, bundle: EvidenceBundle) -> str:
        if not bundle.selected_evidence:
            return "none"
        if bundle.guideline_evidence or len(bundle.review_evidence) >= 2:
            return "literature-supported"
        if len(bundle.selected_evidence) >= 3:
            return "basic"
        return "limited"

    def _build_summary(self, bundle: EvidenceBundle) -> str:
        selected = bundle.selected_evidence[:4]
        if not selected:
            return ""
        title = "Evidence summary:" if self.settings.app.language == "en" else "证据摘要:"
        lines = [title]
        for item in selected:
            snippet = item.snippet or item.title
            lines.append(f"- [{item.evidence_type}/{item.source}] {item.title}: {snippet}".strip())
        return "\n".join(lines)
