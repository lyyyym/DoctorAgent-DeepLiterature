from __future__ import annotations

from typing import Dict

from doctorliterature.agents.doctor_agent import DoctorAgent


class DoctorConsultAgent:
    def __init__(self, settings, doctor_agent: DoctorAgent):
        self.settings = settings
        self.doctor_agent = doctor_agent

    def run(
        self,
        latest_patient_message: str,
        session: Dict,
        orchestration: Dict,
        force_final: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Dict:
        planner_context = {
            "next_stage": orchestration.get("consultation_stage", "collect_information"),
            "focus": orchestration.get("search_focus", ""),
            "missing_slots": orchestration.get("missing_slots", []),
            "reasoning": orchestration.get("reasoning", ""),
            "enforce_question_only": orchestration.get("consultation_stage") == "collect_information" and not force_final,
        }
        result = self.doctor_agent.generate_consultation(
            latest_patient_message=latest_patient_message,
            session=session,
            planner_context=planner_context,
            force_final=force_final,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        result["agent"] = "DoctorConsultAgent"
        result["orchestration"] = orchestration
        result["planner_context"] = planner_context
        return result
