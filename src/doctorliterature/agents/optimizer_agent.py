from __future__ import annotations

from typing import Dict, List

from doctorliterature.agents.base_agent import BaseAgent


class OptimizerAgent(BaseAgent):
    def __init__(self, settings):
        super().__init__(settings=settings, name="OptimizerAgent", backend_group="coordinator")

    def optimize(self, diagnosis_result: Dict[str, str], session: Dict, orchestration: Dict | None = None) -> Dict:
        providers = list(self.settings.evidence.providers)
        diagnosis = (diagnosis_result.get("diagnosis") or "").strip()
        complaint = (session.get("initial_message") or "").strip()
        search_focus = ((orchestration or {}).get("search_focus") or "").strip()
        default_queries = self._fallback_queries(diagnosis, complaint)
        default = {
            "queries": default_queries,
            "providers": providers,
            "search_focus": search_focus or "Verify diagnosis and differential diagnosis with literature evidence.",
            "search_process": [
                "Search authoritative guidance for the leading diagnosis.",
                "Search differential diagnosis evidence related to the chief complaint.",
                "Search management or follow-up recommendations.",
            ],
            "rationale": "",
        }
        result = self.generate_json(
            messages=self._build_messages(diagnosis_result, session, orchestration or {}, providers),
            default=default,
            temperature=0.1,
            max_tokens=384,
        )

        queries = result.get("queries", default_queries)
        if not isinstance(queries, list):
            queries = default_queries
        queries = self._normalize_queries(queries)
        if not queries:
            queries = default_queries

        selected_providers = result.get("providers", providers)
        if not isinstance(selected_providers, list):
            selected_providers = providers
        selected_providers = [provider for provider in [str(item).lower() for item in selected_providers] if provider in providers]
        if not selected_providers:
            selected_providers = providers

        search_process = result.get("search_process", default["search_process"])
        if not isinstance(search_process, list):
            search_process = default["search_process"]
        search_process = [str(item).strip() for item in search_process if str(item).strip()][:5]
        if not search_process:
            search_process = default["search_process"]

        return {
            "agent": "OptimizerAgent",
            "queries": queries,
            "providers": selected_providers,
            "search_focus": result.get("search_focus", default["search_focus"]).strip(),
            "search_process": search_process,
            "rationale": result.get("rationale", "").strip(),
            "raw_response": result.get("_raw", ""),
        }

    def _build_messages(
        self,
        diagnosis_result: Dict[str, str],
        session: Dict,
        orchestration: Dict,
        providers: List[str],
    ) -> List[Dict[str, str]]:
        system = """You are the OptimizerAgent in a DeepLiterature-style medical workflow.

Return strict JSON only.

Schema:
{
  "queries": [string],
  "providers": [string],
  "search_focus": string,
  "search_process": [string],
  "rationale": string
}

Rules:
- Generate 2 to 4 high-value medical literature queries.
- Prefer diagnosis, guideline, differential diagnosis, red flags, and management.
- Providers must come from the allowed provider list.
- search_process should be a short ordered plan.
"""
        user = (
            f"Diagnosis result:\n{diagnosis_result}\n\n"
            f"Chief complaint:\n{session.get('initial_message', '')}\n\n"
            f"Orchestrator output:\n{orchestration}\n\n"
            f"Allowed providers:\n{providers}"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    @staticmethod
    def _normalize_queries(queries: List[str]) -> List[str]:
        normalized: List[str] = []
        for query in queries:
            candidate = str(query).strip()
            if candidate and candidate not in normalized:
                normalized.append(candidate)
        return normalized[:4]

    @staticmethod
    def _fallback_queries(diagnosis: str, complaint: str) -> List[str]:
        base = " ".join(part for part in [diagnosis, complaint] if part).strip()
        if not base:
            return []
        candidates = [
            f"{base} guideline",
            f"{base} differential diagnosis",
            f"{base} management",
        ]
        return OptimizerAgent._normalize_queries(candidates)
