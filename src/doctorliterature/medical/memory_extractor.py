from __future__ import annotations

import re
from typing import Dict, List, Optional

AGE_PATTERN = re.compile(r"(\d{1,3})\s*(?:years old|year-old|yo|岁)", re.IGNORECASE)
DURATION_PATTERN = re.compile(
    r"(\d+\s*(?:day|days|week|weeks|month|months|year|years|天|周|星期|个月|月|年))",
    re.IGNORECASE,
)
TEMP_PATTERN = re.compile(r"(\d{2,3}(?:\.\d)?)\s*(?:f|c|°f|°c|度)", re.IGNORECASE)

SEX_KEYWORDS = {
    "male": ["male", "man", "boy", "男"],
    "female": ["female", "woman", "girl", "女"],
}

POSITIVE_PAST_HISTORY_KEYWORDS = [
    "diabetes",
    "hypertension",
    "asthma",
    "copd",
    "cancer",
    "pregnant",
    "糖尿病",
    "高血压",
    "哮喘",
    "慢阻肺",
    "肿瘤",
    "怀孕",
]
PAST_HISTORY_ANSWER_KEYWORDS = [
    "以前有过",
    "之前有过",
    "以前没有",
    "之前没有",
    "从来没有",
    "第一次",
    "类似情况",
    "类似症状",
    "before",
    "never had",
    "no previous",
    "similar episode",
    "first time",
]
ALLERGY_KEYWORDS = ["allergic", "allergy", "penicillin", "过敏", "青霉素"]
MEDICATION_KEYWORDS = ["taking", "medication", "medicine", "drug", "服用", "用药", "药物"]
TRIGGER_KEYWORDS = [
    "after",
    "worse",
    "better",
    "trigger",
    "relieve",
    "加重",
    "缓解",
    "诱因",
    "受凉",
    "着凉",
    "没盖好被子",
    "盖被子",
    "熬夜",
    "cold exposure",
]
SYMPTOM_KEYWORDS = [
    "pain",
    "fever",
    "cough",
    "nausea",
    "vomiting",
    "diarrhea",
    "headache",
    "dizziness",
    "rash",
    "疼",
    "痛",
    "发烧",
    "发热",
    "咳",
    "恶心",
    "呕吐",
    "腹泻",
    "头痛",
    "头晕",
    "皮疹",
    "喉咙痛",
]


def extract_medical_memory(text: str) -> Dict[str, object]:
    content = (text or "").strip()
    normalized = content.lower()
    age_match = AGE_PATTERN.search(content)
    duration_match = DURATION_PATTERN.search(content)
    temp_match = TEMP_PATTERN.search(content)

    sex = ""
    for label, keywords in SEX_KEYWORDS.items():
        if any(keyword.lower() in normalized for keyword in keywords):
            sex = label
            break

    has_past_history_answer = any(keyword.lower() in normalized for keyword in PAST_HISTORY_ANSWER_KEYWORDS)
    has_positive_past_history = any(keyword.lower() in normalized for keyword in POSITIVE_PAST_HISTORY_KEYWORDS)

    return {
        "age": age_match.group(1) if age_match else "",
        "sex": sex,
        "duration": duration_match.group(1) if duration_match else "",
        "temperature": temp_match.group(1) if temp_match else "",
        "has_past_history": has_positive_past_history,
        "has_past_history_answer": has_past_history_answer or has_positive_past_history,
        "has_allergy_info": any(keyword.lower() in normalized for keyword in ALLERGY_KEYWORDS),
        "has_medication_info": any(keyword.lower() in normalized for keyword in MEDICATION_KEYWORDS),
        "has_trigger_info": any(keyword.lower() in normalized for keyword in TRIGGER_KEYWORDS),
        "has_symptom_description": any(keyword.lower() in normalized for keyword in SYMPTOM_KEYWORDS),
        "latest_summary": content,
        "raw_summary": content,
    }


def merge_medical_memory(existing: Optional[Dict], text: str) -> Dict[str, object]:
    previous = dict(existing or {})
    current = extract_medical_memory(text)
    patient_statements: List[str] = list(previous.get("patient_statements", []))
    stripped = (text or "").strip()
    if stripped:
        patient_statements.append(stripped)

    raw_summary = previous.get("raw_summary", "")
    if stripped:
        raw_summary = f"{raw_summary}\n{stripped}".strip() if raw_summary else stripped

    merged = {
        "age": current["age"] or previous.get("age", ""),
        "sex": current["sex"] or previous.get("sex", ""),
        "duration": current["duration"] or previous.get("duration", ""),
        "temperature": current["temperature"] or previous.get("temperature", ""),
        "has_past_history": bool(current["has_past_history"] or previous.get("has_past_history")),
        "has_past_history_answer": bool(current["has_past_history_answer"] or previous.get("has_past_history_answer")),
        "has_allergy_info": bool(current["has_allergy_info"] or previous.get("has_allergy_info")),
        "has_medication_info": bool(current["has_medication_info"] or previous.get("has_medication_info")),
        "has_trigger_info": bool(current["has_trigger_info"] or previous.get("has_trigger_info")),
        "has_symptom_description": bool(current["has_symptom_description"] or previous.get("has_symptom_description")),
        "latest_summary": current["latest_summary"],
        "raw_summary": raw_summary,
        "patient_statements": patient_statements,
    }
    merged["filled_slots"] = infer_filled_slots(merged)
    merged["missing_slots"] = infer_missing_slots(merged)
    return merged


def infer_filled_slots(memory: Dict[str, object]) -> Dict[str, str]:
    filled: Dict[str, str] = {}
    if memory.get("age"):
        filled["age"] = str(memory["age"])
    if memory.get("sex"):
        filled["sex"] = str(memory["sex"])
    if memory.get("duration"):
        filled["symptom_duration"] = str(memory["duration"])
    if memory.get("temperature"):
        filled["temperature"] = str(memory["temperature"])
    if memory.get("has_symptom_description"):
        filled["symptom_characteristics"] = "present"
    if memory.get("has_trigger_info"):
        filled["triggers_relievers"] = "present"
    if memory.get("has_past_history_answer"):
        filled["past_history"] = "present"
    if memory.get("has_medication_info"):
        filled["medications"] = "present"
    if memory.get("has_allergy_info"):
        filled["allergies"] = "present"
    return filled


def infer_missing_slots(memory: Dict[str, object]) -> List[str]:
    expected = {
        "age": memory.get("age"),
        "symptom_duration": memory.get("duration"),
        "symptom_characteristics": memory.get("has_symptom_description"),
        "triggers_relievers": memory.get("has_trigger_info"),
        "past_history": memory.get("has_past_history_answer"),
        "medications_allergies": bool(memory.get("has_medication_info") or memory.get("has_allergy_info")),
    }
    missing: List[str] = []
    for label, value in expected.items():
        if value:
            continue
        missing.append(label)
    return missing
