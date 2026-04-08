from __future__ import annotations

from typing import Dict, List


def build_patient_explanation(
    reasoning_result: Dict,
    safety_result: Dict,
    evidence_bundle: Dict,
    lang: str,
) -> str:
    if safety_result.get("escalation_required"):
        message = safety_result.get("safety_message") or safety_result.get("blocking_issues", [""])
        if isinstance(message, list):
            message = "；".join(item for item in message if item) if lang == "zh" else "; ".join(item for item in message if item)
        if lang == "zh":
            return f"目前更重要的是先保证安全。{message or '建议尽快线下就医或急诊处理。'}"
        return f"Safety comes first. {message or 'Please seek urgent in-person care.'}"

    diagnosis = reasoning_result.get("top_diagnosis") or ("暂未明确" if lang == "zh" else "not yet clear")
    tests = reasoning_result.get("recommended_tests") or []
    management = reasoning_result.get("initial_management") or []
    evidence_summary = (evidence_bundle.get("summary") or "").strip()
    if lang == "zh":
        parts = [
            f"根据目前问诊和证据信息，优先考虑的是：{diagnosis}。",
            f"建议下一步检查：{'、'.join(tests) if tests else '线下进一步评估'}。",
            f"初步处理建议：{'；'.join(management) if management else '根据症状变化及时就医'}。",
        ]
        if evidence_summary:
            parts.append(f"证据支持：{evidence_summary}")
        return "\n".join(parts)

    parts = [
        f"Based on the interview and available evidence, the leading impression is: {diagnosis}.",
        f"Suggested next tests: {', '.join(tests) if tests else 'in-person evaluation as needed'}.",
        f"Initial management: {'; '.join(management) if management else 'seek care if symptoms worsen'}.",
    ]
    if evidence_summary:
        parts.append(f"Evidence support: {evidence_summary}")
    return "\n".join(parts)


def build_doctor_summary(
    interview_result: Dict,
    reasoning_result: Dict,
    safety_result: Dict,
    evidence_bundle: Dict,
    lang: str,
) -> str:
    problem_representation = reasoning_result.get("problem_representation") or interview_result.get("interview_summary") or ""
    top_diagnosis = reasoning_result.get("top_diagnosis") or ""
    differential = reasoning_result.get("ranked_diagnoses") or []
    uncertainties = reasoning_result.get("uncertainties") or []
    tests = reasoning_result.get("recommended_tests") or []
    risk = safety_result.get("risk_level", "none")
    adequacy = evidence_bundle.get("adequacy", "none")
    if lang == "zh":
        parts = [
            f"病例摘要: {problem_representation or '暂无'}",
            f"首要诊断: {top_diagnosis or '暂未明确'}",
            f"鉴别诊断排序: {'、'.join(differential) if differential else '暂无'}",
            f"建议检查: {'、'.join(tests) if tests else '暂无'}",
            f"安全等级: {risk}",
            f"证据充分性: {adequacy}",
        ]
        if uncertainties:
            parts.append(f"不确定点: {'；'.join(uncertainties)}")
        return "\n".join(parts)

    parts = [
        f"Problem representation: {problem_representation or 'N/A'}",
        f"Top diagnosis: {top_diagnosis or 'Unclear'}",
        f"Ranked differentials: {', '.join(differential) if differential else 'N/A'}",
        f"Recommended tests: {', '.join(tests) if tests else 'N/A'}",
        f"Safety risk: {risk}",
        f"Evidence adequacy: {adequacy}",
    ]
    if uncertainties:
        parts.append(f"Uncertainties: {'; '.join(uncertainties)}")
    return "\n".join(parts)


def build_final_display_text(
    patient_explanation: str,
    doctor_summary: str,
    evidence_citations: List[Dict[str, str]],
    lang: str,
) -> str:
    citation_lines = []
    for citation in evidence_citations[:5]:
        title = citation.get("title") or "Untitled"
        source = citation.get("source") or "unknown"
        evidence_type = citation.get("evidence_type") or "web"
        citation_lines.append(f"- [{evidence_type}/{source}] {title}")

    citation_title = "证据引用" if lang == "zh" else "Evidence citations"
    doctor_title = "医生摘要" if lang == "zh" else "Clinician summary"
    patient_title = "面向患者说明" if lang == "zh" else "Patient explanation"

    parts = [
        f"{patient_title}\n{patient_explanation.strip()}",
        f"{doctor_title}\n{doctor_summary.strip()}",
    ]
    if citation_lines:
        parts.append(f"{citation_title}\n" + "\n".join(citation_lines))
    return "\n\n".join(part for part in parts if part.strip())
