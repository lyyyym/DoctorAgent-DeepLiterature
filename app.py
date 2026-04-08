from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from doctorliterature.agents import DoctorAgent
from doctorliterature.config import Settings, get_settings
from doctorliterature.medical.consultation_service import ConsultationService


def _ensure_state(settings: Settings) -> None:
    if "messages" not in st.session_state:
        greeting = "请输入你的症状或病情描述。我会先使用 doctoragent 做诊断导向问诊，再进入证据检索、临床推理、安全审查和最终说明。"
        st.session_state.messages = [{"role": "assistant", "content": greeting, "meta": {}}]

    defaults = {
        "consultation_session_id": None,
        "consultation_active": False,
        "turn_count": 0,
        "max_turns": settings.doctor_agent.max_turns,
        "latest_result": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


@st.cache_resource
def _build_service() -> ConsultationService:
    settings = get_settings()
    agent = DoctorAgent(settings)
    return ConsultationService(agent=agent, settings=settings)


def _render_sidebar(settings: Settings) -> None:
    with st.sidebar:
        st.header("项目配置")
        st.write(f"语言: `{settings.app.language}`")
        st.write(f"轮次: `{st.session_state.turn_count}/{st.session_state.max_turns}`")

        latest_result = st.session_state.get("latest_result") or {}
        latest_session = latest_result.get("session") or {}
        st.write(f"工作流状态: `{latest_session.get('workflow_state', 'diagnostic_interview')}`")
        st.write(f"会话状态: `{latest_session.get('status', 'diagnostic_interview')}`")

        st.subheader("Diagnostic Interview")
        st.write(f"doctoragent 后端: `{settings.doctor_agent.backend}`")
        st.write(f"模型: `{settings.doctor_agent.model_path or settings.doctor_agent.openai_compatible.model_name or '未配置'}`")

        st.subheader("Coordinator Agents")
        st.write(f"后端: `{settings.coordinator_agent.backend}`")
        st.write(f"模型: `{settings.coordinator_agent.openai_compatible.model_name or settings.coordinator_agent.model_path or '未配置'}`")

        providers = ", ".join(settings.evidence.providers) if settings.evidence.providers else "none"
        st.write(f"证据源: `{providers}`")

        if st.button("重置会话", use_container_width=True):
            st.session_state.consultation_session_id = None
            st.session_state.consultation_active = False
            st.session_state.turn_count = 0
            st.session_state.max_turns = settings.doctor_agent.max_turns
            st.session_state.latest_result = None
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "请输入你的症状或病情描述。我会先使用 doctoragent 做诊断导向问诊，再进入证据检索、临床推理、安全审查和最终说明。",
                    "meta": {},
                }
            ]
            st.rerun()


def _render_interview(meta: Dict) -> None:
    interview = meta.get("interview_result") or {}
    if not interview:
        return
    with st.expander("问诊结果", expanded=False):
        if interview.get("interview_summary"):
            st.write(interview["interview_summary"])
        if interview.get("filled_slots"):
            st.json({"filled_slots": interview["filled_slots"], "missing_slots": interview.get("missing_slots", [])})
        hypotheses = interview.get("candidate_hypotheses") or []
        if hypotheses:
            st.json({"candidate_hypotheses": hypotheses})


def _render_evidence(meta: Dict) -> None:
    evidence_bundle = meta.get("evidence_bundle") or {}
    items: List[Dict] = evidence_bundle.get("selected_evidence") or []
    if not items and not evidence_bundle.get("summary"):
        return

    with st.expander("证据摘要", expanded=True):
        if evidence_bundle.get("summary"):
            st.markdown(evidence_bundle["summary"])
        if evidence_bundle.get("adequacy"):
            st.caption(f"证据充分性: {evidence_bundle['adequacy']}")
        for idx, item in enumerate(items, start=1):
            title = item.get("title") or f"证据 {idx}"
            source = item.get("source") or "unknown"
            evidence_type = item.get("evidence_type") or "web"
            snippet = item.get("snippet") or ""
            url = item.get("url") or ""
            st.markdown(f"**{idx}. {title}**")
            st.caption(f"{evidence_type} / {source}")
            if snippet:
                st.write(snippet)
            if url:
                st.markdown(f"[查看链接]({url})")


def _render_reasoning(meta: Dict) -> None:
    reasoning = meta.get("clinical_reasoning") or {}
    if not reasoning:
        return
    with st.expander("临床推理", expanded=False):
        st.write(reasoning.get("problem_representation") or "暂无")
        st.json(
            {
                "top_diagnosis": reasoning.get("top_diagnosis", ""),
                "ranked_diagnoses": reasoning.get("ranked_diagnoses", []),
                "recommended_tests": reasoning.get("recommended_tests", []),
                "initial_management": reasoning.get("initial_management", []),
                "uncertainties": reasoning.get("uncertainties", []),
            }
        )


def _render_safety(meta: Dict) -> None:
    safety = meta.get("safety_assessment") or {}
    if not safety:
        return
    with st.expander("安全审查", expanded=False):
        st.json(
            {
                "risk_level": safety.get("risk_level", "none"),
                "escalation_required": safety.get("escalation_required", False),
                "escalation_target": safety.get("escalation_target", ""),
                "allowed_to_finalize": safety.get("allowed_to_finalize", True),
                "blocking_issues": safety.get("blocking_issues", []),
                "safety_message": safety.get("safety_message", ""),
            }
        )


def _render_documentation(meta: Dict) -> None:
    documentation = meta.get("documentation") or {}
    if not documentation:
        return

    with st.expander("沟通与文书", expanded=True):
        if documentation.get("patient_explanation"):
            st.markdown("**患者说明**")
            st.write(documentation["patient_explanation"])
        if documentation.get("doctor_summary"):
            st.markdown("**医生摘要**")
            st.code(documentation["doctor_summary"], language="text")
        citations = documentation.get("evidence_citations") or []
        if citations:
            st.markdown("**证据引用**")
            for idx, citation in enumerate(citations, start=1):
                label = citation.get("title") or f"引用 {idx}"
                source = citation.get("source") or "unknown"
                evidence_type = citation.get("evidence_type") or "web"
                url = citation.get("url") or ""
                st.write(f"{idx}. [{evidence_type}/{source}] {label}")
                if url:
                    st.markdown(f"[查看链接]({url})")


def _render_agent_trace(meta: Dict) -> None:
    agent_trace: List[Dict] = meta.get("agent_trace") or []
    if not agent_trace:
        return
    with st.expander("Agent Trace", expanded=False):
        for idx, step in enumerate(agent_trace, start=1):
            st.markdown(f"**{idx}. {step.get('agent', 'UnknownAgent')}**")
            st.json(step.get("payload", {}))


def _render_messages() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            meta = message.get("meta") or {}
            _render_interview(meta)
            _render_evidence(meta)
            _render_reasoning(meta)
            _render_safety(meta)
            _render_documentation(meta)
            _render_agent_trace(meta)


def main() -> None:
    settings = get_settings()
    service = _build_service()

    st.set_page_config(page_title=settings.app.title, page_icon="🩺", layout="wide")
    st.title(settings.app.title)
    st.caption("Diagnostic Interview + Evidence Retrieval + Clinical Reasoning + Safety Review")

    _ensure_state(settings)
    _render_sidebar(settings)
    _render_messages()

    placeholder = "继续补充症状、病史或检查结果" if st.session_state.consultation_active else "请输入你的首条症状描述"
    user_input = st.chat_input(placeholder)
    if not user_input:
        return

    st.session_state.messages.append({"role": "user", "content": user_input, "meta": {}})
    with st.chat_message("user"):
        st.write(user_input)

    result = service.process_turn(
        user_message=user_input,
        session_id=st.session_state.consultation_session_id,
    )

    public_session = result["session"]
    st.session_state.consultation_session_id = public_session["session_id"]
    st.session_state.consultation_active = public_session["status"] == "diagnostic_interview"
    st.session_state.turn_count = public_session["turn_count"]
    st.session_state.max_turns = public_session["max_turns"]
    st.session_state.latest_result = result

    assistant_message = {
        "role": "assistant",
        "content": result["display_text"],
        "meta": {
            "interview_result": result.get("interview_result", {}),
            "evidence_bundle": result.get("evidence_bundle", {}),
            "clinical_reasoning": result.get("clinical_reasoning", {}),
            "safety_assessment": result.get("safety_assessment", {}),
            "documentation": result.get("documentation", {}),
            "metrics": result.get("metrics", {}),
            "agent_trace": result.get("agent_trace", []),
        },
    }
    st.session_state.messages.append(assistant_message)

    with st.chat_message("assistant"):
        st.write(result["display_text"])
        _render_interview(assistant_message["meta"])
        _render_evidence(assistant_message["meta"])
        _render_reasoning(assistant_message["meta"])
        _render_safety(assistant_message["meta"])
        _render_documentation(assistant_message["meta"])
        _render_agent_trace(assistant_message["meta"])


if __name__ == "__main__":
    main()
