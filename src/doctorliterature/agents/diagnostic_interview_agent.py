from __future__ import annotations

import re
from typing import Dict, List

from doctorliterature.agents.doctor_agent import DoctorAgent
from doctorliterature.medical.contracts import InterviewHypothesis, InterviewResult
from doctorliterature.medical.memory_extractor import infer_filled_slots, infer_missing_slots
from doctorliterature.medical.response_parser import render_doctor_response
from doctorliterature.medical.safety_guard import check_red_flags


class DiagnosticInterviewAgent:
    def __init__(self, settings, doctor_agent: DoctorAgent):
        self.settings = settings
        self.doctor_agent = doctor_agent

    def run(self, latest_patient_message: str, session: Dict) -> Dict:
        memory = session.get("medical_memory") or {}
        current_round = int(session.get("turn_count", 0))
        max_turns = int(session.get("max_turns", self.settings.doctor_agent.max_turns))
        missing_slots = infer_missing_slots(memory)
        filled_slots = infer_filled_slots(memory)

        force_candidate = current_round >= max_turns
        primary_result = self.doctor_agent.generate_consultation(
            latest_patient_message=latest_patient_message,
            session=session,
            planner_context={
                "next_stage": "diagnostic_interview",
                "focus": "Fill the highest-value missing diagnostic information.",
                "missing_slots": missing_slots,
                "enforce_question_only": not force_candidate,
            },
            force_final=force_candidate,
        )
        parsed = primary_result.get("parsed_response", {})

        heuristically_sufficient = (len(missing_slots) == 0 and current_round >= 2) or (
            current_round >= min(max_turns, 3) and len(missing_slots) <= 1 and bool(filled_slots)
        )
        should_transition = bool(force_candidate or parsed.get("type") == "diagnosis" or heuristically_sufficient)
        candidate_hypotheses = self._build_hypotheses(parsed)
        raw_outputs: List[str] = [primary_result.get("raw_response", "")]

        if should_transition and not candidate_hypotheses:
            forced_result = self.doctor_agent.generate_consultation(
                latest_patient_message=latest_patient_message,
                session=session,
                planner_context={
                    "next_stage": "clinical_reasoning",
                    "focus": "Provide the most likely working diagnosis for downstream reasoning.",
                    "missing_slots": missing_slots,
                    "enforce_question_only": False,
                },
                force_final=True,
                temperature=0.0,
            )
            raw_outputs.append(forced_result.get("raw_response", ""))
            candidate_hypotheses = self._build_hypotheses(forced_result.get("parsed_response", {}))

        combined_text = "\n".join(statement for statement in (memory.get("patient_statements") or []) if statement)
        red_flags = check_red_flags(f"{combined_text}\n{latest_patient_message}".strip(), self.settings.app.language)
        red_flag_findings = list(red_flags.get("matched_keywords") or [])

        next_question = ""
        question_reuse_detected = False
        if not should_transition and parsed.get("type") == "question":
            next_question = parsed.get("question", "").strip()
            if self._is_repeated_question(next_question, session):
                question_reuse_detected = True
                alternative_question = self._build_fallback_question(missing_slots)
                if alternative_question and alternative_question != next_question:
                    next_question = alternative_question
                else:
                    should_transition = True
                    next_question = ""

        information_sufficiency = "sufficient" if should_transition else ("partial" if filled_slots else "insufficient")

        interview_result = InterviewResult(
            next_question=next_question,
            filled_slots={key: str(value) for key, value in filled_slots.items()},
            missing_slots=missing_slots[:6],
            red_flag_findings=red_flag_findings,
            candidate_hypotheses=candidate_hypotheses,
            interview_summary=self._build_summary(session, filled_slots, candidate_hypotheses, red_flag_findings),
            information_sufficiency=information_sufficiency,
            should_transition_to_reasoning=should_transition,
            raw_doctoragent_output="\n\n".join(part for part in raw_outputs if part),
        ).to_dict()

        return {
            "agent": "DiagnosticInterviewAgent",
            "interview_result": interview_result,
            "parsed_response": parsed,
            "display_text": self._render_next_question(next_question) if next_question else "",
            "raw_response": interview_result["raw_doctoragent_output"],
            "trace_meta": {
                "next_question": next_question,
                "question_reuse_detected": question_reuse_detected,
                "raw_candidate_hypotheses": [
                    {
                        "raw_diagnosis": item.raw_diagnosis,
                        "normalized_diagnosis": item.normalized_diagnosis or item.diagnosis,
                        "confidence": item.confidence,
                    }
                    for item in candidate_hypotheses
                ],
            },
        }

    @staticmethod
    def _build_hypotheses(parsed_response: Dict) -> List[InterviewHypothesis]:
        diagnosis = (parsed_response.get("diagnosis") or "").strip()
        recommendation = (parsed_response.get("recommendation") or "").strip()
        if not diagnosis:
            return []
        normalized_diagnosis = DiagnosticInterviewAgent._normalize_diagnosis_label(diagnosis)
        return [
            InterviewHypothesis(
                diagnosis=normalized_diagnosis or diagnosis,
                normalized_diagnosis=normalized_diagnosis or diagnosis,
                raw_diagnosis=diagnosis,
                rationale=recommendation,
                confidence="moderate",
                source="doctoragent",
            )
        ]

    @staticmethod
    def _normalize_diagnosis_label(text: str) -> str:
        candidate = (text or "").strip()
        if not candidate:
            return ""

        lower = candidate.lower()
        patterns = [
            r"(?:likely|most likely|probably|possible|consistent with|suggestive of|concerning for)\s+([^.;:\n]+)",
            r"(?:suffering from|have|has|with)\s+([^.;:\n]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, lower, flags=re.IGNORECASE)
            if match:
                start = match.start(1)
                end = match.end(1)
                candidate = candidate[start:end].strip()
                break

        zh_patterns = [
            r"(?:考虑|可能是|提示|符合|倾向于)([^。；;：:\n]+)",
        ]
        for pattern in zh_patterns:
            match = re.search(pattern, candidate)
            if match:
                candidate = match.group(1).strip()
                break

        candidate = re.split(r"[.。!！?？\n]", candidate, maxsplit=1)[0].strip()
        candidate = re.sub(
            r"^(?:based on your symptoms and history[, ]*|according to your symptoms[, ]*|the most likely diagnosis is\s*)",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip()
        candidate = re.sub(
            r"^(?:you (?:may|might|likely)? ?(?:have|are experiencing|are suffering from)\s+)",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip()
        candidate = re.sub(
            r"^(?:suffering from|having|with)\s+",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip()
        candidate = re.sub(
            r"^(?:a case of|an episode of|diagnosis[:：]?)\s*",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip()
        candidate = re.sub(r"^(?:a|an|the)\s+", "", candidate, flags=re.IGNORECASE).strip()
        candidate = re.sub(r"\b(?:that|which)\b.*$", "", candidate, flags=re.IGNORECASE).strip(" ,;:.-")
        if len(candidate.split()) > 10:
            candidate = " ".join(candidate.split()[:10]).strip(" ,;:.-")
        if candidate and candidate[:1].isascii() and candidate[:1].islower():
            candidate = candidate[:1].upper() + candidate[1:]
        return candidate

    @staticmethod
    def _build_summary(session: Dict, filled_slots: Dict, candidate_hypotheses: List[InterviewHypothesis], red_flags: List[str]) -> str:
        statements = list((session.get("medical_memory") or {}).get("patient_statements") or [])
        summary_parts = []
        if session.get("initial_message"):
            summary_parts.append(f"Chief complaint: {session['initial_message']}")
        if statements:
            summary_parts.append(f"Patient statements: {' | '.join(statements[-3:])}")
        if filled_slots:
            slot_text = ", ".join(f"{key}={value}" for key, value in filled_slots.items())
            summary_parts.append(f"Filled slots: {slot_text}")
        if candidate_hypotheses:
            summary_parts.append(
                "Candidate hypotheses: "
                + ", ".join(hypothesis.diagnosis for hypothesis in candidate_hypotheses if hypothesis.diagnosis)
            )
        if red_flags:
            summary_parts.append("Red flags: " + ", ".join(red_flags))
        return "\n".join(summary_parts)

    @staticmethod
    def _normalize_question(text: str) -> str:
        lowered = (text or "").lower()
        lowered = re.sub(r"[^\w\u4e00-\u9fff]+", "", lowered)
        return lowered

    def _is_repeated_question(self, next_question: str, session: Dict) -> bool:
        normalized = self._normalize_question(next_question)
        if not normalized:
            return False
        history = session.get("dialogue_history") or []
        recent_doctor_turns = [
            item.get("content", "")
            for item in history[-6:]
            if item.get("role") == "doctor"
        ]
        for question in recent_doctor_turns:
            previous = self._normalize_question(question)
            if not previous:
                continue
            if normalized == previous:
                return True
            if normalized in previous or previous in normalized:
                return True
        return False

    def _build_fallback_question(self, missing_slots: List[str]) -> str:
        if not missing_slots:
            return ""
        lang = self.settings.app.language
        slot = missing_slots[0]
        if lang == "zh":
            mapping = {
                "triggers_relievers": "有没有什么明显诱因，或者什么情况下会加重、缓解？",
                "past_history": "以前有过类似情况吗？有没有相关既往病史？",
                "age": "请问您的年龄是多大？",
                "symptom_duration": "这些症状持续多久了？",
                "symptom_characteristics": "请再描述一下症状的具体特点。",
                "medications_allergies": "目前有在吃什么药吗？有没有药物过敏？",
            }
            return mapping.get(slot, "请继续补充对诊断最关键的病史信息。")
        mapping = {
            "triggers_relievers": "Were there any triggers, or anything that makes the symptoms worse or better?",
            "past_history": "Have you had similar symptoms before, or any related past medical history?",
            "age": "How old are you?",
            "symptom_duration": "How long have these symptoms been present?",
            "symptom_characteristics": "Could you describe the symptom characteristics in more detail?",
            "medications_allergies": "Are you taking any medications, and do you have any drug allergies?",
        }
        return mapping.get(slot, "Please add the most important missing clinical details.")

    def _render_next_question(self, question: str) -> str:
        parsed = {"type": "question", "question": question}
        return render_doctor_response(parsed, self.settings.app.language)
