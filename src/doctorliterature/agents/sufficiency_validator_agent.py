from __future__ import annotations

from typing import Dict, List

from doctorliterature.agents.base_agent import BaseAgent


class SufficiencyValidatorAgent(BaseAgent):
    def __init__(self, settings):
        super().__init__(settings=settings, name="SufficiencyValidatorAgent", backend_group="coordinator")

    def validate(self, evidence_bundle: Dict, diagnosis_result: Dict[str, str], session: Dict, search_plan: Dict) -> Dict:
        items: List[Dict] = list(evidence_bundle.get("items") or [])
        compact_items = []
        for idx, item in enumerate(items[:8]):
            compact_items.append(
                {
                    "index": idx,
                    "title": item.get("title", ""),
                    "source": item.get("source", ""),
                    "snippet": item.get("snippet", "")[:280],
                }
            )

        default_adequacy = self._fallback_adequacy(items)
        result = self.generate_json(
            messages=self._build_messages(compact_items, diagnosis_result, session, search_plan),
            default={
                "adequacy": default_adequacy,
                "needs_more_search": default_adequacy in {"none", "limited"},
                "summary": evidence_bundle.get("summary", ""),
                "rationale": "",
                "missing_evidence": [],
            },
            temperature=0.1,
            max_tokens=384,
        )

        adequacy = result.get("adequacy", default_adequacy)
        if adequacy not in {"none", "limited", "basic", "literature-supported"}:
            adequacy = default_adequacy

        missing_evidence = result.get("missing_evidence", [])
        if not isinstance(missing_evidence, list):
            missing_evidence = []

        needs_more_search = bool(result.get("needs_more_search", adequacy in {"none", "limited"}))
        if not self.settings.evidence.enabled:
            needs_more_search = False

        judged_bundle = dict(evidence_bundle)
        judged_bundle["adequacy"] = adequacy
        judged_bundle["summary"] = result.get("summary", evidence_bundle.get("summary", "")).strip()

        return {
            "agent": "SufficiencyValidatorAgent",
            "adequacy": adequacy,
            "needs_more_search": needs_more_search,
            "summary": judged_bundle["summary"],
            "rationale": result.get("rationale", "").strip(),
            "missing_evidence": [str(item).strip() for item in missing_evidence if str(item).strip()][:6],
            "bundle": judged_bundle,
            "raw_response": result.get("_raw", ""),
        }

    def _build_messages(
        self,
        compact_items: List[Dict],
        diagnosis_result: Dict[str, str],
        session: Dict,
        search_plan: Dict,
    ) -> List[Dict[str, str]]:
        system = """You are the SufficiencyValidatorAgent in a DeepLiterature-style medical workflow.

Return strict JSON only.

Schema:
{
  "adequacy": "none" | "limited" | "basic" | "literature-supported",
  "needs_more_search": boolean,
  "summary": string,
  "rationale": string,
  "missing_evidence": [string]
}

Rules:
- literature-supported requires clearly relevant literature support, preferably PubMed or authoritative guidance.
- If evidence is sparse or weak, set needs_more_search=true.
- summary should be directly usable in the final report.
"""
        user = (
            f"Diagnosis result:\n{diagnosis_result}\n\n"
            f"Chief complaint:\n{session.get('initial_message', '')}\n\n"
            f"Search plan:\n{search_plan}\n\n"
            f"Selected evidence items:\n{compact_items}"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    @staticmethod
    def _fallback_adequacy(items: List[Dict]) -> str:
        if not items:
            return "none"
        pubmed_count = len([item for item in items if item.get("source") == "pubmed"])
        if pubmed_count >= 2:
            return "literature-supported"
        if len(items) >= 2:
            return "basic"
        return "limited"
