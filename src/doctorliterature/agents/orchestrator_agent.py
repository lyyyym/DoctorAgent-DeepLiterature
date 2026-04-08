from __future__ import annotations

from typing import Dict


class OrchestratorAgent:
    def __init__(self, settings):
        self.settings = settings

    def begin_turn(self, session: Dict) -> Dict:
        current_state = session.get("workflow_state") or "diagnostic_interview"
        return {
            "current_state": current_state,
            "turn_count": int(session.get("turn_count", 0)),
            "max_turns": int(session.get("max_turns", self.settings.doctor_agent.max_turns)),
        }

    def after_interview(self, session: Dict, interview_result: Dict) -> Dict:
        turn_count = int(session.get("turn_count", 0))
        max_turns = int(session.get("max_turns", self.settings.doctor_agent.max_turns))
        transition = bool(interview_result.get("should_transition_to_reasoning")) or turn_count >= max_turns
        if transition:
            return {
                "next_state": "evidence_retrieval",
                "reason": "Interview is sufficient or turn budget has been exhausted.",
            }
        return {
            "next_state": "diagnostic_interview",
            "reason": "Continue diagnostic interview to fill critical gaps.",
        }

    @staticmethod
    def after_safety(safety_result: Dict) -> Dict:
        if safety_result.get("escalation_required"):
            return {
                "next_state": "escalated",
                "reason": "Safety gate blocked finalization.",
            }
        return {
            "next_state": "documentation",
            "reason": "Safety gate allowed final documentation.",
        }
