from __future__ import annotations

from typing import Dict


def build_consultation_metrics(session: Dict, result: Dict) -> Dict:
    evidence_bundle = session.get("evidence_bundle") or {}
    safety_assessment = session.get("safety_assessment") or {}
    documentation = session.get("documentation") or {}
    interview_result = session.get("interview_result") or {}
    clinical_reasoning = session.get("clinical_reasoning") or {}
    return {
        "turn_count": session.get("turn_count", 0),
        "status": session.get("status", ""),
        "workflow_state": session.get("workflow_state", ""),
        "interview_transitioned": bool(interview_result.get("should_transition_to_reasoning")),
        "has_evidence": bool(evidence_bundle.get("selected_evidence")),
        "evidence_adequacy": evidence_bundle.get("adequacy", "none"),
        "risk_level": safety_assessment.get("risk_level", "none"),
        "escalation_required": bool(safety_assessment.get("escalation_required")),
        "has_clinical_reasoning": bool(clinical_reasoning.get("top_diagnosis")),
        "has_documentation": bool(documentation.get("final_display_text")),
        "display_text_length": len(result.get("display_text", "")),
    }
