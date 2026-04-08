from __future__ import annotations

from typing import Dict, List, Optional

from doctorliterature.agents import (
    ClinicalReasoningAgent,
    CommunicationDocumentationAgent,
    DiagnosticInterviewAgent,
    DoctorAgent,
    EvidenceRetrievalAgent,
    OrchestratorAgent,
    SafetyEscalationAgent,
)
from doctorliterature.config import Settings
from doctorliterature.medical.eval_metrics import build_consultation_metrics
from doctorliterature.medical.memory_extractor import merge_medical_memory
from doctorliterature.medical.session_manager import ConsultationSessionManager, get_session_manager


class ConsultationService:
    def __init__(
        self,
        agent: DoctorAgent,
        settings: Settings,
        session_manager: Optional[ConsultationSessionManager] = None,
    ):
        self.settings = settings
        self.doctor_agent = agent
        self.session_manager = session_manager or get_session_manager()
        self.orchestrator_agent = OrchestratorAgent(settings)
        self.interview_agent = DiagnosticInterviewAgent(settings, agent)
        self.evidence_agent = EvidenceRetrievalAgent(settings) if settings.evidence.enabled else None
        self.reasoning_agent = ClinicalReasoningAgent(settings)
        self.safety_agent = SafetyEscalationAgent(settings)
        self.documentation_agent = CommunicationDocumentationAgent(settings)

    def _trace(self, trace: List[Dict], agent_name: str, payload: Dict) -> None:
        trace.append({"agent": agent_name, "payload": payload})

    def _build_public_session(self, session: Dict) -> Dict:
        evidence_bundle = session.get("evidence_bundle") or {}
        safety_assessment = session.get("safety_assessment") or {}
        return {
            "session_id": session["session_id"],
            "status": session["status"],
            "workflow_state": session.get("workflow_state", ""),
            "turn_count": session["turn_count"],
            "max_turns": session["max_turns"],
            "evidence_adequacy": evidence_bundle.get("adequacy", "none"),
            "risk_level": safety_assessment.get("risk_level", "none"),
            "escalation_required": bool(safety_assessment.get("escalation_required")),
        }

    @staticmethod
    def _empty_evidence_bundle() -> Dict:
        return {
            "clinical_questions": [],
            "queries": [],
            "guideline_evidence": [],
            "review_evidence": [],
            "trial_evidence": [],
            "drug_label_evidence": [],
            "web_evidence": [],
            "selected_evidence": [],
            "evidence_gaps": [],
            "citations": [],
            "adequacy": "none",
            "summary": "",
        }

    @staticmethod
    def _empty_documentation() -> Dict:
        return {
            "patient_explanation": "",
            "doctor_summary": "",
            "evidence_citations": [],
            "final_display_text": "",
            "soap_note": "",
            "referral_summary": "",
        }

    def process_turn(self, user_message: str, session_id: Optional[str] = None) -> Dict:
        session = self.session_manager.get_session(session_id)
        created_new = False
        normalized_message = (user_message or "").strip()
        agent_trace: List[Dict] = []

        if not session or session.get("status") in {"completed", "escalated"}:
            session = self.session_manager.create_session(
                lang=self.settings.app.language,
                max_turns=self.settings.doctor_agent.max_turns,
                initial_message=normalized_message,
            )
            created_new = True

        self._trace(agent_trace, "OrchestratorAgent", self.orchestrator_agent.begin_turn(session))

        session["turn_count"] = int(session.get("turn_count", 0)) + 1
        session["workflow_state"] = "diagnostic_interview"
        session["status"] = "diagnostic_interview"
        session["medical_memory"] = merge_medical_memory(session.get("medical_memory"), normalized_message)
        session["dialogue_history"].append({"role": "patient", "content": normalized_message})

        interview_run = self.interview_agent.run(normalized_message, session)
        interview_result = interview_run["interview_result"]
        session["interview_result"] = interview_result
        self._trace(
            agent_trace,
            "DiagnosticInterviewAgent",
            {
                "missing_slots": interview_result.get("missing_slots", []),
                "filled_slots": interview_result.get("filled_slots", {}),
                "red_flag_findings": interview_result.get("red_flag_findings", []),
                "candidate_hypotheses": interview_result.get("candidate_hypotheses", []),
                "raw_candidate_hypotheses": (interview_run.get("trace_meta") or {}).get("raw_candidate_hypotheses", []),
                "information_sufficiency": interview_result.get("information_sufficiency", ""),
                "should_transition_to_reasoning": interview_result.get("should_transition_to_reasoning", False),
                "next_question": (interview_run.get("trace_meta") or {}).get("next_question", ""),
                "question_reuse_detected": bool((interview_run.get("trace_meta") or {}).get("question_reuse_detected")),
            },
        )

        interview_route = self.orchestrator_agent.after_interview(session, interview_result)
        self._trace(agent_trace, "OrchestratorAgent", interview_route)

        if interview_route["next_state"] == "diagnostic_interview":
            display_text = interview_run.get("display_text") or interview_result.get("next_question") or (
                "请继续补充更详细的症状信息。" if self.settings.app.language == "zh" else "Please share more clinical details."
            )
            session["dialogue_history"].append({"role": "doctor", "content": display_text})
            session["agent_trace"] = agent_trace
            saved_session = self.session_manager.save_session(session)
            result = {
                "session": self._build_public_session(saved_session),
                "raw_session": saved_session,
                "workflow_state": saved_session.get("workflow_state", ""),
                "interview_result": saved_session.get("interview_result", {}),
                "evidence_bundle": saved_session.get("evidence_bundle", {}),
                "clinical_reasoning": saved_session.get("clinical_reasoning", {}),
                "safety_assessment": saved_session.get("safety_assessment", {}),
                "documentation": saved_session.get("documentation", {}),
                "display_text": display_text,
                "created_new": created_new,
                "agent_trace": agent_trace,
            }
            result["metrics"] = build_consultation_metrics(saved_session, result)
            return result

        session["workflow_state"] = "evidence_retrieval"
        if self.evidence_agent is not None:
            evidence_run = self.evidence_agent.run(interview_result, session)
            evidence_bundle = evidence_run["bundle"]
            self._trace(
                agent_trace,
                "EvidenceRetrievalAgent",
                {
                    "topic": evidence_run.get("plan", {}).get("topic", ""),
                    "source_topic": evidence_run.get("plan", {}).get("source_topic", ""),
                    "raw_clinical_questions": evidence_run.get("plan", {}).get("raw_clinical_questions", []),
                    "clinical_questions": evidence_bundle.get("clinical_questions", []),
                    "raw_queries": evidence_run.get("plan", {}).get("raw_queries", []),
                    "normalized_queries": evidence_bundle.get("queries", []),
                    "query_count": len(evidence_bundle.get("queries", [])),
                    "selected_count": len(evidence_bundle.get("selected_evidence", [])),
                    "evidence_counts": {
                        "guideline": len(evidence_bundle.get("guideline_evidence", [])),
                        "review": len(evidence_bundle.get("review_evidence", [])),
                        "trial": len(evidence_bundle.get("trial_evidence", [])),
                        "drug_label": len(evidence_bundle.get("drug_label_evidence", [])),
                        "web": len(evidence_bundle.get("web_evidence", [])),
                    },
                    "adequacy": evidence_bundle.get("adequacy", "none"),
                    "empty_reason": evidence_bundle.get("evidence_gaps", []),
                },
            )
        else:
            evidence_bundle = self._empty_evidence_bundle()
            self._trace(agent_trace, "EvidenceRetrievalAgent", {"disabled": True})
        session["evidence_bundle"] = evidence_bundle

        session["workflow_state"] = "clinical_reasoning"
        reasoning_run = self.reasoning_agent.run(interview_result, evidence_bundle, session)
        clinical_reasoning = reasoning_run["reasoning_result"]
        session["clinical_reasoning"] = clinical_reasoning
        self._trace(
            agent_trace,
            "ClinicalReasoningAgent",
            {
                "raw_top_diagnosis": (reasoning_run.get("trace_meta") or {}).get("raw_top_diagnosis", ""),
                "top_diagnosis": clinical_reasoning.get("top_diagnosis", ""),
                "ranked_diagnoses": clinical_reasoning.get("ranked_diagnoses", []),
                "differential_count": (reasoning_run.get("trace_meta") or {}).get("differential_count", 0),
                "evidence_used_count": (reasoning_run.get("trace_meta") or {}).get("evidence_used_count", 0),
                "recommended_tests": clinical_reasoning.get("recommended_tests", []),
                "uncertainties": clinical_reasoning.get("uncertainties", []),
            },
        )

        session["workflow_state"] = "safety_review"
        safety_run = self.safety_agent.run(interview_result, clinical_reasoning, evidence_bundle, session)
        safety_result = safety_run["safety_result"]
        session["safety_assessment"] = safety_result
        self._trace(
            agent_trace,
            "SafetyEscalationAgent",
            {
                "risk_level": safety_result.get("risk_level", ""),
                "escalation_required": safety_result.get("escalation_required", False),
                "escalation_target": safety_result.get("escalation_target", ""),
                "allowed_to_finalize": safety_result.get("allowed_to_finalize", True),
            },
        )

        safety_route = self.orchestrator_agent.after_safety(safety_result)
        self._trace(agent_trace, "OrchestratorAgent", safety_route)
        session["workflow_state"] = safety_route["next_state"]

        documentation_run = self.documentation_agent.run(interview_result, clinical_reasoning, safety_result, evidence_bundle, session)
        documentation = documentation_run["documentation_result"]
        session["documentation"] = documentation
        self._trace(
            agent_trace,
            "CommunicationDocumentationAgent",
            {
                "has_patient_explanation": bool(documentation.get("patient_explanation")),
                "has_doctor_summary": bool(documentation.get("doctor_summary")),
                "citation_count": len(documentation.get("evidence_citations", [])),
            },
        )

        display_text = documentation.get("final_display_text") or documentation.get("patient_explanation") or (
            "暂时无法生成最终结果。" if self.settings.app.language == "zh" else "Unable to generate a final result."
        )
        session["dialogue_history"].append({"role": "doctor", "content": display_text})
        session["status"] = "escalated" if safety_result.get("escalation_required") else "completed"
        session["agent_trace"] = agent_trace

        saved_session = self.session_manager.save_session(session)
        result = {
            "session": self._build_public_session(saved_session),
            "raw_session": saved_session,
            "workflow_state": saved_session.get("workflow_state", ""),
            "interview_result": saved_session.get("interview_result", {}),
            "evidence_bundle": saved_session.get("evidence_bundle", {}),
            "clinical_reasoning": saved_session.get("clinical_reasoning", {}),
            "safety_assessment": saved_session.get("safety_assessment", {}),
            "documentation": saved_session.get("documentation", self._empty_documentation()),
            "display_text": display_text,
            "created_new": created_new,
            "agent_trace": agent_trace,
        }
        result["metrics"] = build_consultation_metrics(saved_session, result)
        return result
