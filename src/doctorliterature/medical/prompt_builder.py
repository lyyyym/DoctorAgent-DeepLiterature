from __future__ import annotations

from typing import Dict, List


DOCTOR_SYSTEM_PROMPT = """You are an experienced doctor running a multi-turn clinical consultation.

Objectives:
1. Ask one high-value follow-up question at a time when information is insufficient.
2. Avoid repeating a previously asked question.
3. When information is sufficient, provide the most likely diagnosis and the next-step recommendation.

Rules:
1. Return exactly one of the two answer formats below.
2. Do not ask a question and give a diagnosis in the same turn.
3. Keep the answer concise and clinically useful.

Format A:
<think>brief reasoning</think>
<answer>
Question: one follow-up question only
</answer>

Format B:
<think>brief reasoning</think>
<answer>
Diagnosis: most likely disease or condition
Recommendation: next-step advice
</answer>
"""


FINAL_DIAGNOSIS_SYSTEM_PROMPT = """You are an experienced doctor who must provide the final diagnosis and recommendation based on the existing consultation history.

The maximum questioning rounds have been reached, so you must not ask another question.

Respond only in the following format:
<think>brief reasoning</think>
<answer>
Diagnosis: most likely disease or condition
Recommendation: next-step advice
</answer>
"""


def _format_history(dialogue_history: List[Dict[str, str]]) -> str:
    if not dialogue_history:
        return "No prior consultation history."
    lines = []
    for item in dialogue_history:
        role = item.get("role", "patient")
        label = "Patient" if role == "patient" else "Doctor"
        lines.append(f"{label}: {item.get('content', '').strip()}")
    return "\n".join(lines)


def _format_planner_context(planner_context: Dict) -> str:
    if not planner_context:
        return "No planner guidance."
    missing_slots = ", ".join(planner_context.get("missing_slots", [])) or "none"
    enforcement = "yes" if planner_context.get("enforce_question_only") else "no"
    return (
        f"Planner next stage: {planner_context.get('next_stage', 'unknown')}\n"
        f"Planner focus: {planner_context.get('focus', '')}\n"
        f"Missing information: {missing_slots}\n"
        f"Must ask a follow-up question only this turn: {enforcement}"
    )


def build_consultation_messages(
    session: Dict,
    latest_patient_message: str,
    planner_context: Dict | None = None,
    force_final: bool = False,
) -> List[Dict[str, str]]:
    system_prompt = FINAL_DIAGNOSIS_SYSTEM_PROMPT if force_final else DOCTOR_SYSTEM_PROMPT
    initial_message = (session.get("initial_message") or latest_patient_message or "").strip()
    dialogue_history = _format_history(session.get("dialogue_history", []))
    memory = session.get("medical_memory") or {}
    memory_text = memory.get("raw_summary", "").strip() or "No extracted medical memory yet."
    planner_text = _format_planner_context(planner_context or {})
    turn_count = int(session.get("turn_count", 0))
    max_turns = int(session.get("max_turns", 1))

    user_prompt = (
        f"Chief complaint:\n{initial_message}\n\n"
        f"Extracted patient memory:\n{memory_text}\n\n"
        f"Consultation history:\n{dialogue_history}\n\n"
        f"Planner guidance:\n{planner_text}\n\n"
        f"Current round: {turn_count + 1}/{max_turns}\n"
        "Use the required format only."
    )
    if planner_context and planner_context.get("enforce_question_only") and not force_final:
        user_prompt += "\nYou must return Format A only. Do not provide a diagnosis or recommendation in this turn."
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
