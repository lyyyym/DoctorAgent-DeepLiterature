from __future__ import annotations

from typing import Dict, List

from doctorliterature.agents.base_agent import BaseAgent
from doctorliterature.medical.contracts import DocumentationResult
from doctorliterature.medical.report_builder import (
    build_doctor_summary,
    build_final_display_text,
    build_patient_explanation,
)
from doctorliterature.medical.response_parser import sanitize_generated_text


class CommunicationDocumentationAgent(BaseAgent):
    def __init__(self, settings):
        super().__init__(settings=settings, name="CommunicationDocumentationAgent", backend_group="coordinator")

    def run(self, interview_result: Dict, clinical_reasoning: Dict, safety_result: Dict, evidence_bundle: Dict, session: Dict) -> Dict:
        citations = list(evidence_bundle.get("citations") or [])
        default = DocumentationResult(
            patient_explanation=build_patient_explanation(clinical_reasoning, safety_result, evidence_bundle, self.settings.app.language),
            doctor_summary=build_doctor_summary(interview_result, clinical_reasoning, safety_result, evidence_bundle, self.settings.app.language),
            evidence_citations=citations,
            final_display_text="",
        ).to_dict()
        default["final_display_text"] = build_final_display_text(
            default["patient_explanation"],
            default["doctor_summary"],
            citations,
            self.settings.app.language,
        )

        try:
            result = self.generate_json(
                messages=self._build_messages(interview_result, clinical_reasoning, safety_result, evidence_bundle, session, default),
                default=default,
                temperature=0.2,
                max_tokens=768,
            )
        except Exception:
            result = dict(default)
        normalized = self._normalize_result(result, default)
        return {
            "agent": "CommunicationDocumentationAgent",
            "documentation_result": normalized,
            "raw_response": result.get("_raw", ""),
        }

    def _build_messages(self, interview_result: Dict, clinical_reasoning: Dict, safety_result: Dict, evidence_bundle: Dict, session: Dict, default: Dict) -> List[Dict[str, str]]:
        system = """You are the Communication & Documentation Agent in a medical multi-agent workflow.

Return strict JSON only.

Schema:
{
  "patient_explanation": string,
  "doctor_summary": string,
  "evidence_citations": [object],
  "final_display_text": string,
  "soap_note": string,
  "referral_summary": string
}

Rules:
- Keep patient explanation simple and safe.
- Keep doctor summary concise and structured.
- Preserve evidence citations.
- If escalation is required, the patient explanation must prioritize safety instructions.
"""
        user = (
            f"Chief complaint:\n{session.get('initial_message', '')}\n\n"
            f"Interview result:\n{interview_result}\n\n"
            f"Clinical reasoning:\n{clinical_reasoning}\n\n"
            f"Safety result:\n{safety_result}\n\n"
            f"Evidence bundle:\n{evidence_bundle}\n\n"
            f"Fallback documentation:\n{default}"
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _normalize_result(self, result: Dict, default: Dict) -> Dict:
        citations = result.get("evidence_citations", default["evidence_citations"])
        if not isinstance(citations, list):
            citations = default["evidence_citations"]
        normalized = DocumentationResult(
            patient_explanation=sanitize_generated_text(str(result.get("patient_explanation", default["patient_explanation"])), keep_newlines=True) or default["patient_explanation"],
            doctor_summary=sanitize_generated_text(str(result.get("doctor_summary", default["doctor_summary"])), keep_newlines=True) or default["doctor_summary"],
            evidence_citations=[item for item in citations if isinstance(item, dict)] or default["evidence_citations"],
            final_display_text=sanitize_generated_text(str(result.get("final_display_text", default["final_display_text"])), keep_newlines=True) or default["final_display_text"],
            soap_note=sanitize_generated_text(str(result.get("soap_note", "")), keep_newlines=True),
            referral_summary=sanitize_generated_text(str(result.get("referral_summary", "")), keep_newlines=True),
        )
        if not normalized.final_display_text:
            normalized.final_display_text = build_final_display_text(
                normalized.patient_explanation,
                normalized.doctor_summary,
                normalized.evidence_citations,
                self.settings.app.language,
            )
        return normalized.to_dict()
