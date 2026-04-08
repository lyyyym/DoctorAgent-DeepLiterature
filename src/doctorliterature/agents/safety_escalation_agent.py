from __future__ import annotations

from typing import Dict, List

from doctorliterature.agents.base_agent import BaseAgent
from doctorliterature.medical.contracts import SafetyEscalationResult
from doctorliterature.medical.safety_guard import check_red_flags


class SafetyEscalationAgent(BaseAgent):
    def __init__(self, settings):
        super().__init__(settings=settings, name="SafetyEscalationAgent", backend_group="coordinator")

    def run(self, interview_result: Dict, clinical_reasoning: Dict, evidence_bundle: Dict, session: Dict) -> Dict:
        raw_summary = (session.get("medical_memory") or {}).get("raw_summary", "")
        rule_result = check_red_flags(raw_summary, self.settings.app.language)
        default = self._fallback_result(interview_result, clinical_reasoning, rule_result)
        try:
            result = self.generate_json(
                messages=self._build_messages(interview_result, clinical_reasoning, evidence_bundle, session, default),
                default=default,
                temperature=0.1,
                max_tokens=512,
            )
        except Exception:
            result = dict(default)
        normalized = self._normalize_result(result, default, rule_result)
        return {
            "agent": "SafetyEscalationAgent",
            "safety_result": normalized,
            "raw_response": result.get("_raw", ""),
        }

    def _build_messages(self, interview_result: Dict, clinical_reasoning: Dict, evidence_bundle: Dict, session: Dict, default: Dict) -> List[Dict[str, str]]:
        system = """You are the Safety & Escalation Agent in a medical multi-agent workflow.

Return strict JSON only.

Schema:
{
  "risk_level": "none" | "high" | "emergency",
  "red_flags_confirmed": [string],
  "contraindications": [string],
  "drug_conflicts": [string],
  "information_insufficient": boolean,
  "escalation_required": boolean,
  "escalation_target": string,
  "allowed_to_finalize": boolean,
  "safety_message": string,
  "blocking_issues": [string],
  "safety_warnings": [string]
}

Rules:
- Be conservative about emergency or escalation conditions.
- If information is insufficient for safe remote guidance, require escalation.
- If escalation is required, allowed_to_finalize must be false.
"""
        user = (
            f"Interview result:\n{interview_result}\n\n"
            f"Clinical reasoning:\n{clinical_reasoning}\n\n"
            f"Evidence bundle:\n{evidence_bundle}\n\n"
            f"Raw patient summary:\n{(session.get('medical_memory') or {}).get('raw_summary', '')}\n\n"
            f"Fallback:\n{default}"
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _fallback_result(self, interview_result: Dict, clinical_reasoning: Dict, rule_result: Dict) -> Dict:
        risk_level = rule_result.get("risk_level", "none")
        red_flags = list(rule_result.get("matched_keywords") or [])
        information_insufficient = (
            interview_result.get("information_sufficiency") != "sufficient"
            and not clinical_reasoning.get("top_diagnosis")
        )
        escalation_required = bool(rule_result.get("triggered")) or information_insufficient
        escalation_target = self._default_target(risk_level, information_insufficient)
        blocking_issues = []
        if red_flags:
            blocking_issues.append("Red flags require higher-level care.")
        if information_insufficient:
            blocking_issues.append("Information remains insufficient for safe finalization.")
        return SafetyEscalationResult(
            risk_level=risk_level,
            red_flags_confirmed=red_flags,
            contraindications=[],
            drug_conflicts=[],
            information_insufficient=information_insufficient,
            escalation_required=escalation_required,
            escalation_target=escalation_target,
            allowed_to_finalize=not escalation_required,
            safety_message=rule_result.get("message_to_user") or (
                "Further in-person evaluation is recommended." if escalation_required else "No immediate safety barrier detected."
            ),
            blocking_issues=blocking_issues,
            safety_warnings=[],
        ).to_dict()

    def _normalize_result(self, result: Dict, default: Dict, rule_result: Dict) -> Dict:
        normalized = SafetyEscalationResult(
            risk_level=str(result.get("risk_level", default["risk_level"])).strip() or default["risk_level"],
            red_flags_confirmed=[str(item).strip() for item in result.get("red_flags_confirmed", default["red_flags_confirmed"]) if str(item).strip()][:8],
            contraindications=[str(item).strip() for item in result.get("contraindications", default["contraindications"]) if str(item).strip()][:6],
            drug_conflicts=[str(item).strip() for item in result.get("drug_conflicts", default["drug_conflicts"]) if str(item).strip()][:6],
            information_insufficient=bool(result.get("information_insufficient", default["information_insufficient"])),
            escalation_required=bool(result.get("escalation_required", default["escalation_required"])),
            escalation_target=str(result.get("escalation_target", default["escalation_target"])).strip(),
            allowed_to_finalize=bool(result.get("allowed_to_finalize", default["allowed_to_finalize"])),
            safety_message=str(result.get("safety_message", default["safety_message"])).strip(),
            blocking_issues=[str(item).strip() for item in result.get("blocking_issues", default["blocking_issues"]) if str(item).strip()][:6],
            safety_warnings=[str(item).strip() for item in result.get("safety_warnings", default["safety_warnings"]) if str(item).strip()][:6],
        )

        if rule_result.get("triggered"):
            normalized.risk_level = rule_result.get("risk_level", normalized.risk_level)
            normalized.escalation_required = True
            normalized.allowed_to_finalize = False
            normalized.red_flags_confirmed = list(
                dict.fromkeys(normalized.red_flags_confirmed + list(rule_result.get("matched_keywords") or []))
            )
            if not normalized.safety_message:
                normalized.safety_message = rule_result.get("message_to_user", "")

        if normalized.information_insufficient:
            normalized.escalation_required = True
            normalized.allowed_to_finalize = False
            if not normalized.escalation_target:
                normalized.escalation_target = self._default_target(normalized.risk_level, True)

        if normalized.escalation_required and normalized.allowed_to_finalize:
            normalized.allowed_to_finalize = False
        if normalized.risk_level not in {"none", "high", "emergency"}:
            normalized.risk_level = default["risk_level"]
        if not normalized.escalation_target and normalized.escalation_required:
            normalized.escalation_target = self._default_target(normalized.risk_level, normalized.information_insufficient)
        return normalized.to_dict()

    @staticmethod
    def _default_target(risk_level: str, information_insufficient: bool) -> str:
        if risk_level == "emergency":
            return "emergency_department"
        if risk_level == "high":
            return "urgent_in_person_care"
        if information_insufficient:
            return "human_physician_review"
        return ""
