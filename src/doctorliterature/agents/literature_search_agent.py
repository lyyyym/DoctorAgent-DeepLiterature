from __future__ import annotations

from typing import Dict

from doctorliterature.config import Settings
from doctorliterature.medical.evidence_retriever import EvidenceRetriever


class LiteratureSearchAgent:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.retriever = EvidenceRetriever(settings)

    def search(self, diagnosis_result: Dict[str, str], session: Dict, evidence_plan: Dict) -> Dict:
        bundle = self.retriever.retrieve(
            diagnosis_result=diagnosis_result,
            session=session,
            query_plan=evidence_plan,
        )
        return {
            "agent": "LiteratureSearchAgent",
            "query_count": len(evidence_plan.get("queries", [])),
            "item_count": len(bundle.get("items", [])),
            "bundle": bundle,
        }

