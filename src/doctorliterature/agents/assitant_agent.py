from __future__ import annotations

from typing import Dict, List

from doctorliterature.agents.base_agent import BaseAgent
from doctorliterature.medical.report_builder import build_final_report, build_structured_report
from doctorliterature.medical.response_parser import sanitize_field_text, sanitize_generated_text


class AssitantAgent(BaseAgent):
    def __init__(self, settings):
        super().__init__(settings=settings, name="AssitantAgent", backend_group="coordinator")

    def build(self, parsed_response: Dict, session: Dict, workflow_summary: Dict | None = None) -> Dict:
        structured_report = build_structured_report(parsed_response, session, self.settings.app.language)
        result = self.generate_json(
            messages=self._build_messages(structured_report, session, workflow_summary or {}),
            default={
                "patient_friendly_explanation": structured_report.get("patient_friendly_explanation", ""),
                "final_display_text": build_final_report(parsed_response, session, self.settings.app.language),
            },
            temperature=0.2,
            max_tokens=512,
        )

        patient_friendly_explanation = sanitize_field_text(result.get("patient_friendly_explanation", ""))
        if patient_friendly_explanation:
            structured_report["patient_friendly_explanation"] = patient_friendly_explanation

        display_text = sanitize_generated_text(result.get("final_display_text", ""), keep_newlines=True).strip()
        if not display_text:
            display_text = build_final_report(parsed_response, session, self.settings.app.language)

        return {
            "agent": "AssitantAgent",
            "structured_report": structured_report,
            "display_text": display_text,
            "llm_raw": result.get("_raw", ""),
        }

    def _build_messages(self, structured_report: Dict, session: Dict, workflow_summary: Dict) -> List[Dict[str, str]]:
        system = """You are the AssitantAgent in a DeepLiterature-style medical workflow.

Return strict JSON only.

Schema:
{
  "patient_friendly_explanation": string,
  "final_display_text": string
}

Rules:
- Keep the patient-facing explanation easy to understand.
- Keep the final report clear, structured, and clinically cautious.
- Use the evidence summary when available.
- Do not overstate certainty.
- Do not include role markers like Human:, Assistant:, User:, System:, or XML tags.
"""
        user = (
            f"Language: {self.settings.app.language}\n\n"
            f"Structured report draft:\n{structured_report}\n\n"
            f"Workflow summary:\n{workflow_summary}\n\n"
            f"Dialogue turns:\n{session.get('turn_count', 0)}"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
