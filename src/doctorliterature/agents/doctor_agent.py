from __future__ import annotations

from typing import Dict

from doctorliterature.agents.base_agent import BaseAgent
from doctorliterature.medical.contracts import DoctorDecision
from doctorliterature.medical.prompt_builder import build_consultation_messages
from doctorliterature.medical.response_parser import parse_doctor_response, render_doctor_response


class DoctorAgent(BaseAgent):
    def __init__(self, settings):
        super().__init__(settings=settings, name="DoctorAgent", backend_group="doctor")

    @staticmethod
    def _build_decision(parsed_response: Dict[str, str]) -> Dict:
        return DoctorDecision(
            decision_type=parsed_response.get("type", "invalid"),
            question=parsed_response.get("question", ""),
            diagnosis=parsed_response.get("diagnosis", ""),
            recommendation=parsed_response.get("recommendation", ""),
            raw_text=parsed_response.get("raw_text", ""),
            answer_block=parsed_response.get("answer_block", ""),
            needs_evidence=parsed_response.get("type") == "diagnosis",
        ).to_dict()

    def generate_consultation(
        self,
        latest_patient_message: str,
        session: Dict,
        planner_context: Dict | None = None,
        force_final: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Dict:
        messages = build_consultation_messages(
            session=session,
            latest_patient_message=latest_patient_message,
            planner_context=planner_context or {},
            force_final=force_final,
        )
        raw_response = self.generate_text(messages=messages, temperature=temperature, max_tokens=max_tokens)
        parsed_response = parse_doctor_response(raw_response)
        answer_text = render_doctor_response(parsed_response, self.settings.app.language)
        return {
            "raw_response": raw_response,
            "parsed_response": parsed_response,
            "decision": self._build_decision(parsed_response),
            "answer_text": answer_text,
            "reasoning_content": "",
            "show_reasoning": self.config.show_reasoning,
        }

    def generate_decision(
        self,
        latest_patient_message: str,
        session: Dict,
        planner_context: Dict | None = None,
        force_final: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Dict:
        return self.generate_consultation(
            latest_patient_message=latest_patient_message,
            session=session,
            planner_context=planner_context,
            force_final=force_final,
            temperature=temperature,
            max_tokens=max_tokens,
        )["decision"]
