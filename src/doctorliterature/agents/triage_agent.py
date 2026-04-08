from __future__ import annotations

import json
from typing import Dict, List

from doctorliterature.agents.base_agent import BaseAgent
from doctorliterature.medical.safety_guard import check_red_flags


class TriageAgent(BaseAgent):
    def __init__(self, settings):
        super().__init__(settings=settings, name="TriageAgent", backend_group="coordinator")

    def assess(self, user_message: str) -> Dict:
        rule_result = check_red_flags(user_message, self.settings.app.language)
        llm_result = self.generate_json(
            messages=self._build_messages(user_message),
            default={
                "triggered": False,
                "risk_level": "none",
                "matched_keywords": [],
                "message_to_user": "",
                "rationale": "",
                "recommendation": "",
                "suggested_department": "",
            },
            temperature=0.1,
            max_tokens=256,
        )

        merged = self._merge_results(rule_result, llm_result)
        return {
            "agent": "TriageAgent",
            "triggered": bool(merged.get("triggered")),
            "risk_level": merged.get("risk_level", "none"),
            "decision": "emergency" if merged.get("triggered") else "continue_consultation",
            "assessment": merged,
        }

    def _build_messages(self, user_message: str) -> List[Dict[str, str]]:
        system = """You are a medical triage agent.

Task:
1. Assess whether the user's latest symptom description contains emergency or high-risk signals.
2. Output strict JSON only.

Schema:
{
  "triggered": boolean,
  "risk_level": "none" | "high" | "emergency",
  "matched_keywords": [string],
  "message_to_user": string,
  "rationale": string,
  "recommendation": string,
  "suggested_department": string
}

Rules:
- Be conservative about emergency symptoms.
- If no urgent signal is present, set triggered=false and risk_level="none".
- Do not output markdown.
"""
        user = f"Patient message:\n{user_message}"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    @staticmethod
    def _risk_rank(level: str) -> int:
        return {"none": 0, "high": 1, "emergency": 2}.get((level or "").lower(), 0)

    def _merge_results(self, rule_result: Dict, llm_result: Dict) -> Dict:
        rule_level = rule_result.get("risk_level", "none")
        llm_level = llm_result.get("risk_level", "none")
        use_rule = self._risk_rank(rule_level) >= self._risk_rank(llm_level)
        chosen = dict(rule_result if use_rule else llm_result)

        chosen["triggered"] = bool(rule_result.get("triggered") or llm_result.get("triggered"))
        chosen["risk_level"] = rule_level if self._risk_rank(rule_level) >= self._risk_rank(llm_level) else llm_level

        matched: List[str] = []
        for source in (rule_result, llm_result):
            for item in source.get("matched_keywords", []) or source.get("keywords", []) or []:
                if item not in matched:
                    matched.append(item)
        chosen["matched_keywords"] = matched
        chosen["keywords"] = matched
        chosen["message"] = chosen.get("message_to_user", "")
        chosen["_llm_raw"] = llm_result.get("_raw", "")
        return chosen
