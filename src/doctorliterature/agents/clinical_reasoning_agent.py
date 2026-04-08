from __future__ import annotations

import re
from typing import Dict, List

from doctorliterature.agents.base_agent import BaseAgent
from doctorliterature.medical.contracts import ClinicalReasoningResult, DifferentialDiagnosis


class ClinicalReasoningAgent(BaseAgent):
    def __init__(self, settings):
        super().__init__(settings=settings, name="ClinicalReasoningAgent", backend_group="coordinator")

    def run(self, interview_result: Dict, evidence_bundle: Dict, session: Dict) -> Dict:
        default = self._fallback_result(interview_result, session)
        try:
            result = self.generate_json(
                messages=self._build_messages(interview_result, evidence_bundle, session, default),
                default=default,
                temperature=0.1,
                max_tokens=1024,
            )
        except Exception:
            result = dict(default)
        normalized = self._normalize_result(result, default)
        return {
            "agent": "ClinicalReasoningAgent",
            "reasoning_result": normalized,
            "raw_response": result.get("_raw", ""),
            "trace_meta": {
                "raw_top_diagnosis": str(result.get("top_diagnosis", "")).strip(),
                "normalized_top_diagnosis": normalized.get("top_diagnosis", ""),
                "differential_count": len(normalized.get("differential_diagnoses", [])),
                "evidence_used_count": len(normalized.get("evidence_links", [])),
            },
        }

    def _build_messages(self, interview_result: Dict, evidence_bundle: Dict, session: Dict, default: Dict) -> List[Dict[str, str]]:
        system = """You are the Clinical Reasoning Agent in a medical multi-agent workflow.

Return strict JSON only.

Schema:
{
  "problem_representation": string,
  "differential_diagnoses": [
    {
      "diagnosis": string,
      "likelihood": string,
      "supporting_points": [string],
      "opposing_points": [string],
      "evidence_support": [string]
    }
  ],
  "ranked_diagnoses": [string],
  "top_diagnosis": string,
  "supporting_findings": [string],
  "opposing_findings": [string],
  "recommended_tests": [string],
  "initial_management": [string],
  "uncertainties": [string],
  "evidence_links": [string]
}

Rules:
- Always produce structured differential diagnoses, not a single unsupported answer.
- Distinguish supportive and opposing findings.
- Remain clinically cautious when evidence is weak.
"""
        user = (
            f"Chief complaint:\n{session.get('initial_message', '')}\n\n"
            f"Interview result:\n{interview_result}\n\n"
            f"Evidence bundle:\n{evidence_bundle}\n\n"
            f"Fallback:\n{default}"
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _fallback_result(self, interview_result: Dict, session: Dict) -> Dict:
        chief_complaint = (session.get("initial_message") or "").strip() or "undifferentiated complaint"
        hypotheses = self._extract_hypotheses(interview_result)
        top = hypotheses[0] if hypotheses else self._chief_complaint_fallback(chief_complaint)
        differential_names = self._expand_differential_names(top, chief_complaint, hypotheses)
        differential = [
            DifferentialDiagnosis(
                diagnosis=name,
                likelihood="moderate" if idx == 0 else "possible",
                supporting_points=self._supporting_points(chief_complaint, idx == 0),
                opposing_points=[] if idx == 0 else ["Presentation is not yet specific enough to confirm this diagnosis."],
                evidence_support=[],
            ).to_dict()
            for idx, name in enumerate(differential_names)
        ]
        return ClinicalReasoningResult(
            problem_representation=f"Patient with {chief_complaint} after diagnostic interview.",
            differential_diagnoses=[DifferentialDiagnosis(**item) for item in differential],
            ranked_diagnoses=differential_names,
            top_diagnosis=top,
            supporting_findings=[chief_complaint],
            opposing_findings=[],
            recommended_tests=["Basic physical examination", "Targeted laboratory tests"],
            initial_management=["Provide symptom-based care", "Escalate if red flags emerge"],
            uncertainties=["Evidence remains limited."],
            evidence_links=[],
        ).to_dict()

    def _normalize_result(self, result: Dict, default: Dict) -> Dict:
        differential_items = result.get("differential_diagnoses", default["differential_diagnoses"])
        if not isinstance(differential_items, list):
            differential_items = default["differential_diagnoses"]
        normalized_differential: List[Dict[str, object]] = []
        for item in differential_items[:5]:
            if not isinstance(item, dict):
                continue
            diagnosis = self._normalize_diagnosis_label(str(item.get("diagnosis", "")).strip())
            if not diagnosis:
                continue
            normalized_differential.append(
                DifferentialDiagnosis(
                    diagnosis=diagnosis,
                    likelihood=str(item.get("likelihood", "possible")).strip() or "possible",
                    supporting_points=[str(point).strip() for point in item.get("supporting_points", []) if str(point).strip()][:5],
                    opposing_points=[str(point).strip() for point in item.get("opposing_points", []) if str(point).strip()][:5],
                    evidence_support=[str(point).strip() for point in item.get("evidence_support", []) if str(point).strip()][:5],
                ).to_dict()
            )
        if not normalized_differential:
            normalized_differential = default["differential_diagnoses"]

        ranked = result.get("ranked_diagnoses", default["ranked_diagnoses"])
        if not isinstance(ranked, list):
            ranked = default["ranked_diagnoses"]
        ranked = [self._normalize_diagnosis_label(str(item).strip()) for item in ranked if str(item).strip()]
        ranked = [item for item in ranked if item][:5]
        if not ranked:
            ranked = [item["diagnosis"] for item in normalized_differential][:5] or default["ranked_diagnoses"]

        seen = set()
        deduped_differential: List[Dict[str, object]] = []
        for item in normalized_differential:
            diagnosis = item.get("diagnosis", "")
            if not diagnosis or diagnosis in seen:
                continue
            seen.add(diagnosis)
            deduped_differential.append(item)
        normalized_differential = deduped_differential[:5] or default["differential_diagnoses"]

        if not ranked:
            ranked = [item["diagnosis"] for item in normalized_differential][:5]

        top = self._normalize_diagnosis_label(
            str(result.get("top_diagnosis", ranked[0] if ranked else default["top_diagnosis"])).strip()
        ) or (ranked[0] if ranked else default["top_diagnosis"])
        if top and top not in ranked:
            ranked = [top] + [item for item in ranked if item != top]

        for item in normalized_differential:
            if item["diagnosis"] not in ranked:
                ranked.append(item["diagnosis"])
        ranked = ranked[:5]
        if not any(item["diagnosis"] == top for item in normalized_differential):
            normalized_differential.insert(
                0,
                DifferentialDiagnosis(
                    diagnosis=top,
                    likelihood="moderate",
                    supporting_points=default["supporting_findings"][:3],
                    opposing_points=[],
                    evidence_support=[],
                ).to_dict(),
            )
        normalized_differential = normalized_differential[:5]

        normalized = ClinicalReasoningResult(
            problem_representation=str(result.get("problem_representation", default["problem_representation"])).strip(),
            differential_diagnoses=[DifferentialDiagnosis(**item) for item in normalized_differential],
            ranked_diagnoses=ranked,
            top_diagnosis=top,
            supporting_findings=[str(item).strip() for item in result.get("supporting_findings", default["supporting_findings"]) if str(item).strip()][:8],
            opposing_findings=[str(item).strip() for item in result.get("opposing_findings", default["opposing_findings"]) if str(item).strip()][:8],
            recommended_tests=[str(item).strip() for item in result.get("recommended_tests", default["recommended_tests"]) if str(item).strip()][:6],
            initial_management=[str(item).strip() for item in result.get("initial_management", default["initial_management"]) if str(item).strip()][:6],
            uncertainties=[str(item).strip() for item in result.get("uncertainties", default["uncertainties"]) if str(item).strip()][:6],
            evidence_links=[str(item).strip() for item in result.get("evidence_links", default["evidence_links"]) if str(item).strip()][:8],
        )
        return normalized.to_dict()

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
                candidate = candidate[match.start(1):match.end(1)].strip()
                break
        zh_match = re.search(r"(?:考虑|可能是|提示|符合|倾向于)([^。；;：:\n]+)", candidate)
        if zh_match:
            candidate = zh_match.group(1).strip()
        candidate = re.split(r"[.。!！?？\n]", candidate, maxsplit=1)[0].strip()
        candidate = re.sub(r"^(?:diagnosis[:：]|possible diagnosis[:：])\s*", "", candidate, flags=re.IGNORECASE).strip()
        candidate = re.sub(r"\b(?:based on your symptoms and history|according to your symptoms)\b", "", candidate, flags=re.IGNORECASE).strip(" ,;:.-")
        candidate = re.sub(r"^(?:suffering from|having|with)\s+", "", candidate, flags=re.IGNORECASE).strip()
        candidate = re.sub(r"^(?:a|an|the)\s+", "", candidate, flags=re.IGNORECASE).strip()
        if len(candidate.split()) > 10:
            candidate = " ".join(candidate.split()[:10]).strip(" ,;:.-")
        if candidate and candidate[:1].isascii() and candidate[:1].islower():
            candidate = candidate[:1].upper() + candidate[1:]
        return candidate

    def _extract_hypotheses(self, interview_result: Dict) -> List[str]:
        hypotheses: List[str] = []
        for item in interview_result.get("candidate_hypotheses", []):
            if not isinstance(item, dict):
                continue
            diagnosis = self._normalize_diagnosis_label(
                str(item.get("normalized_diagnosis") or item.get("diagnosis") or item.get("raw_diagnosis") or "").strip()
            )
            if diagnosis and diagnosis not in hypotheses:
                hypotheses.append(diagnosis)
        return hypotheses

    @staticmethod
    def _supporting_points(chief_complaint: str, is_top: bool) -> List[str]:
        points = [chief_complaint] if chief_complaint else ["Diagnostic interview identified a symptomatic presentation."]
        if is_top:
            points.append("This diagnosis best matches the currently available history.")
        return points[:4]

    def _chief_complaint_fallback(self, chief_complaint: str) -> str:
        lower = chief_complaint.lower()
        if any(token in lower for token in ["fever", "cough", "sore throat", "咳", "发烧", "发热", "喉咙", "咽痛"]):
            return "Viral upper respiratory infection"
        if any(token in lower for token in ["abdominal pain", "腹痛", "nausea", "vomit", "呕吐", "diarrhea", "腹泻"]):
            return "Acute gastrointestinal illness"
        if any(token in lower for token in ["headache", "头痛", "migraine"]):
            return "Primary headache disorder"
        if any(token in lower for token in ["chest pain", "胸痛"]):
            return "Undifferentiated chest pain syndrome"
        if any(token in lower for token in ["dysuria", "尿痛", "urinary", "尿频"]):
            return "Urinary tract infection"
        return f"Undifferentiated presentation related to {chief_complaint}"

    def _expand_differential_names(self, top: str, chief_complaint: str, hypotheses: List[str]) -> List[str]:
        names: List[str] = []
        for item in hypotheses:
            normalized = self._normalize_diagnosis_label(item)
            if normalized and normalized not in names:
                names.append(normalized)

        lower = chief_complaint.lower()
        heuristic_options: List[str] = []
        if any(token in lower for token in ["fever", "cough", "sore throat", "咳", "发烧", "发热", "喉咙", "咽痛"]):
            heuristic_options = [
                "Viral upper respiratory infection",
                "Influenza or COVID-19",
                "Streptococcal pharyngitis",
                "Community-acquired pneumonia",
            ]
        elif any(token in lower for token in ["abdominal pain", "腹痛", "nausea", "vomit", "呕吐", "diarrhea", "腹泻"]):
            heuristic_options = [
                "Acute gastroenteritis",
                "Food-borne illness",
                "Appendicitis",
                "Biliary or pancreatobiliary disease",
            ]
        elif any(token in lower for token in ["headache", "头痛", "migraine"]):
            heuristic_options = [
                "Migraine",
                "Tension-type headache",
                "Upper respiratory infection with headache",
                "Secondary headache requiring exclusion",
            ]
        elif any(token in lower for token in ["dysuria", "尿痛", "urinary", "尿频"]):
            heuristic_options = [
                "Urinary tract infection",
                "Pyelonephritis",
                "Sexually transmitted urethritis",
                "Nephrolithiasis",
            ]
        else:
            heuristic_options = [
                top,
                f"Alternative diagnosis related to {chief_complaint}",
                "Condition requiring targeted physical exam and testing",
            ]

        for item in [top] + heuristic_options:
            normalized = self._normalize_diagnosis_label(item)
            if normalized and normalized not in names:
                names.append(normalized)
        return names[:4]
