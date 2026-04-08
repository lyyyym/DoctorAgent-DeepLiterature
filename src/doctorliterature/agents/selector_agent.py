from __future__ import annotations

from typing import Dict, List

from doctorliterature.agents.base_agent import BaseAgent


class SelectorAgent(BaseAgent):
    def __init__(self, settings):
        super().__init__(settings=settings, name="SelectorAgent", backend_group="coordinator")

    def select(self, evidence_bundle: Dict, diagnosis_result: Dict[str, str], session: Dict, search_plan: Dict) -> Dict:
        items: List[Dict] = list(evidence_bundle.get("items") or [])
        compact_items = []
        for idx, item in enumerate(items[:12]):
            compact_items.append(
                {
                    "index": idx,
                    "title": item.get("title", ""),
                    "source": item.get("source", ""),
                    "snippet": item.get("snippet", "")[:280],
                    "url": item.get("url", ""),
                }
            )

        default_indices = self._default_indices(compact_items)
        result = self.generate_json(
            messages=self._build_messages(compact_items, diagnosis_result, session, search_plan),
            default={
                "selected_indices": default_indices,
                "rationale": "",
            },
            temperature=0.1,
            max_tokens=320,
        )

        selected_indices = result.get("selected_indices", default_indices)
        if not isinstance(selected_indices, list):
            selected_indices = default_indices

        normalized_indices: List[int] = []
        for value in selected_indices:
            try:
                index = int(value)
            except Exception:
                continue
            if 0 <= index < len(items) and index not in normalized_indices:
                normalized_indices.append(index)
        if not normalized_indices:
            normalized_indices = default_indices

        selected_items = [items[index] for index in normalized_indices]
        selected_bundle = dict(evidence_bundle)
        selected_bundle["items"] = selected_items

        return {
            "agent": "SelectorAgent",
            "selected_indices": normalized_indices,
            "selected_count": len(selected_items),
            "rationale": result.get("rationale", "").strip(),
            "bundle": selected_bundle,
            "raw_response": result.get("_raw", ""),
        }

    def _build_messages(
        self,
        compact_items: List[Dict],
        diagnosis_result: Dict[str, str],
        session: Dict,
        search_plan: Dict,
    ) -> List[Dict[str, str]]:
        system = """You are the SelectorAgent in a DeepLiterature-style medical workflow.

Return strict JSON only.

Schema:
{
  "selected_indices": [integer],
  "rationale": string
}

Rules:
- Select the most relevant evidence items for supporting or challenging the current diagnosis.
- Prefer guideline pages, review articles, and PubMed records when useful.
- Select at most 5 items.
"""
        user = (
            f"Diagnosis result:\n{diagnosis_result}\n\n"
            f"Chief complaint:\n{session.get('initial_message', '')}\n\n"
            f"Search plan:\n{search_plan}\n\n"
            f"Candidate evidence items:\n{compact_items}"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    @staticmethod
    def _default_indices(compact_items: List[Dict]) -> List[int]:
        if not compact_items:
            return []
        pubmed_indices = [item["index"] for item in compact_items if item.get("source") == "pubmed"]
        fallback_indices = [item["index"] for item in compact_items if item.get("source") != "pubmed"]
        return (pubmed_indices + fallback_indices)[:5]
