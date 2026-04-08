from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


def _serialize_list(items: List[Any]) -> List[Any]:
    serialized: List[Any] = []
    for item in items:
        if hasattr(item, "to_dict"):
            serialized.append(item.to_dict())
        else:
            serialized.append(item)
    return serialized


@dataclass
class DoctorDecision:
    decision_type: str = "invalid"
    question: str = ""
    diagnosis: str = ""
    recommendation: str = ""
    raw_text: str = ""
    answer_block: str = ""
    needs_evidence: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InterviewHypothesis:
    diagnosis: str = ""
    normalized_diagnosis: str = ""
    raw_diagnosis: str = ""
    rationale: str = ""
    confidence: str = "low"
    source: str = "doctoragent"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InterviewResult:
    next_question: str = ""
    filled_slots: Dict[str, str] = field(default_factory=dict)
    missing_slots: List[str] = field(default_factory=list)
    red_flag_findings: List[str] = field(default_factory=list)
    candidate_hypotheses: List[InterviewHypothesis] = field(default_factory=list)
    interview_summary: str = ""
    information_sufficiency: str = "insufficient"
    should_transition_to_reasoning: bool = False
    raw_doctoragent_output: str = ""

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["candidate_hypotheses"] = _serialize_list(self.candidate_hypotheses)
        return payload


@dataclass
class EvidenceItem:
    title: str = ""
    snippet: str = ""
    url: str = ""
    source: str = ""
    evidence_type: str = "web"
    query: str = ""
    query_intent: str = ""
    selected: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceBundle:
    clinical_questions: List[str] = field(default_factory=list)
    queries: List[Dict[str, Any]] = field(default_factory=list)
    guideline_evidence: List[EvidenceItem] = field(default_factory=list)
    review_evidence: List[EvidenceItem] = field(default_factory=list)
    trial_evidence: List[EvidenceItem] = field(default_factory=list)
    drug_label_evidence: List[EvidenceItem] = field(default_factory=list)
    web_evidence: List[EvidenceItem] = field(default_factory=list)
    selected_evidence: List[EvidenceItem] = field(default_factory=list)
    evidence_gaps: List[str] = field(default_factory=list)
    citations: List[Dict[str, str]] = field(default_factory=list)
    adequacy: str = "none"
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        for key in [
            "guideline_evidence",
            "review_evidence",
            "trial_evidence",
            "drug_label_evidence",
            "web_evidence",
            "selected_evidence",
        ]:
            payload[key] = _serialize_list(getattr(self, key))
        return payload


@dataclass
class DifferentialDiagnosis:
    diagnosis: str = ""
    likelihood: str = "unclear"
    supporting_points: List[str] = field(default_factory=list)
    opposing_points: List[str] = field(default_factory=list)
    evidence_support: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClinicalReasoningResult:
    problem_representation: str = ""
    differential_diagnoses: List[DifferentialDiagnosis] = field(default_factory=list)
    ranked_diagnoses: List[str] = field(default_factory=list)
    top_diagnosis: str = ""
    supporting_findings: List[str] = field(default_factory=list)
    opposing_findings: List[str] = field(default_factory=list)
    recommended_tests: List[str] = field(default_factory=list)
    initial_management: List[str] = field(default_factory=list)
    uncertainties: List[str] = field(default_factory=list)
    evidence_links: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["differential_diagnoses"] = _serialize_list(self.differential_diagnoses)
        return payload


@dataclass
class SafetyEscalationResult:
    risk_level: str = "none"
    red_flags_confirmed: List[str] = field(default_factory=list)
    contraindications: List[str] = field(default_factory=list)
    drug_conflicts: List[str] = field(default_factory=list)
    information_insufficient: bool = False
    escalation_required: bool = False
    escalation_target: str = ""
    allowed_to_finalize: bool = True
    safety_message: str = ""
    blocking_issues: List[str] = field(default_factory=list)
    safety_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentationResult:
    patient_explanation: str = ""
    doctor_summary: str = ""
    evidence_citations: List[Dict[str, str]] = field(default_factory=list)
    final_display_text: str = ""
    soap_note: str = ""
    referral_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
