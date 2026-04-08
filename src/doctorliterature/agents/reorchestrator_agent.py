from __future__ import annotations

from typing import Dict, List

from doctorliterature.agents.base_agent import BaseAgent


class ReorchestratorAgent(BaseAgent):
    def __init__(self, settings):
        super().__init__(settings=settings, name="ReorchestratorAgent", backend_group="coordinator")

    def replan(
        self,
        diagnosis_result: Dict[str, str],
        session: Dict,
        current_plan: Dict,
        validation_result: Dict,
        seen_queries: List[str],
        round_index: int,
    ) -> Dict:
        providers = list(current_plan.get("providers") or self.settings.evidence.providers)
        default_queries = self._fallback_queries(diagnosis_result, session, validation_result)
        default_queries = [query for query in default_queries if query not in seen_queries]
        default = {
            "should_continue": bool(default_queries),
            "queries": default_queries,
            "providers": providers,
            "search_focus": current_plan.get("search_focus", ""),
            "search_process": current_plan.get("search_process", []),
            "rationale": "",
        }
        result = self.generate_json(
            messages=self._build_messages(diagnosis_result, session, current_plan, validation_result, seen_queries, round_index, providers),
            default=default,
            temperature=0.1,
            max_tokens=384,
        )

        should_continue = bool(result.get("should_continue", False))
        queries = result.get("queries", default_queries)
        if not isinstance(queries, list):
            queries = default_queries
        normalized_queries: List[str] = []
        for value in queries:
            query = str(value).strip()
            if query and query not in seen_queries and query not in normalized_queries:
                normalized_queries.append(query)
        if not normalized_queries:
            normalized_queries = default_queries

        selected_providers = result.get("providers", providers)
        if not isinstance(selected_providers, list):
            selected_providers = providers
        selected_providers = [provider for provider in [str(item).lower() for item in selected_providers] if provider in providers]
        if not selected_providers:
            selected_providers = providers

        search_process = result.get("search_process", current_plan.get("search_process", []))
        if not isinstance(search_process, list):
            search_process = current_plan.get("search_process", [])
        search_process = [str(item).strip() for item in search_process if str(item).strip()][:5]

        should_continue = should_continue and bool(normalized_queries) and self.settings.evidence.enabled
        return {
            "agent": "ReorchestratorAgent",
            "should_continue": should_continue,
            "queries": normalized_queries,
            "providers": selected_providers,
            "search_focus": result.get("search_focus", current_plan.get("search_focus", "")).strip(),
            "search_process": search_process or list(current_plan.get("search_process", [])),
            "rationale": result.get("rationale", "").strip(),
            "raw_response": result.get("_raw", ""),
        }

    def _build_messages(
        self,
        diagnosis_result: Dict[str, str],
        session: Dict,
        current_plan: Dict,
        validation_result: Dict,
        seen_queries: List[str],
        round_index: int,
        providers: List[str],
    ) -> List[Dict[str, str]]:
        system = """You are the ReorchestratorAgent in a DeepLiterature-style medical workflow.

Return strict JSON only.

Schema:
{
  "should_continue": boolean,
  "queries": [string],
  "providers": [string],
  "search_focus": string,
  "search_process": [string],
  "rationale": string
}

Rules:
- Only continue when the previous evidence is insufficient and a better search angle exists.
- Generate 1 to 3 new queries that are different from the previous ones.
- search_process should remain concise.
"""
        user = (
            f"Diagnosis result:\n{diagnosis_result}\n\n"
            f"Chief complaint:\n{session.get('initial_message', '')}\n\n"
            f"Current search plan:\n{current_plan}\n\n"
            f"Validation result:\n{validation_result}\n\n"
            f"Seen queries:\n{seen_queries}\n\n"
            f"Current evidence round:\n{round_index}\n\n"
            f"Allowed providers:\n{providers}"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    @staticmethod
    def _fallback_queries(diagnosis_result: Dict[str, str], session: Dict, validation_result: Dict) -> List[str]:
        diagnosis = (diagnosis_result.get("diagnosis") or "").strip()
        complaint = (session.get("initial_message") or "").strip()
        missing = validation_result.get("missing_evidence", []) or []
        candidates: List[str] = []
        base = " ".join(part for part in [diagnosis, complaint] if part).strip()
        for item in missing:
            candidate = " ".join(part for part in [base, str(item).strip()] if part).strip()
            if candidate:
                candidates.append(candidate)
        if base:
            candidates.extend(
                [
                    f"{base} review article",
                    f"{base} guideline pdf",
                    f"{base} risk factors red flags",
                ]
            )
        deduped: List[str] = []
        for candidate in candidates:
            if candidate and candidate not in deduped:
                deduped.append(candidate)
        return deduped[:3]
