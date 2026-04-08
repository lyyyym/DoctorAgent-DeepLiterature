from __future__ import annotations

import re
from typing import Dict, List

RED_FLAG_RULES = {
    "zh": [
        {
            "keywords": ["胸痛", "呼吸困难", "喘不过气"],
            "risk_level": "emergency",
            "message_to_user": "检测到高风险心肺症状，建议立即前往急诊。",
            "suggested_department": "急诊科",
            "recommendation": "需要尽快进行线下急诊评估。",
            "rationale": "可能存在急性心肺系统危险情况。",
        },
        {
            "keywords": ["昏迷", "抽搐", "中风", "意识丧失"],
            "risk_level": "emergency",
            "message_to_user": "检测到神经系统红旗症状，建议立即前往急诊。",
            "suggested_department": "急诊科",
            "recommendation": "需要尽快进行神经系统急诊评估。",
            "rationale": "可能存在急性神经系统危险情况。",
        },
        {
            "keywords": ["便血", "黑便", "大出血"],
            "risk_level": "high",
            "message_to_user": "可能存在活动性出血，建议尽快线下就医。",
            "suggested_department": "急诊科",
            "recommendation": "建议尽快进行止血和相关检查。",
            "rationale": "可能存在消化道或全身性出血风险。",
        },
    ],
    "en": [
        {
            "keywords": ["chest pain", "shortness of breath", "difficulty breathing"],
            "risk_level": "emergency",
            "message_to_user": "High-risk cardiopulmonary symptoms detected. Please seek emergency care now.",
            "suggested_department": "Emergency Department",
            "recommendation": "Immediate in-person emergency evaluation is recommended.",
            "rationale": "Possible acute cardiopulmonary emergency.",
        },
        {
            "keywords": ["loss of consciousness", "seizure", "stroke"],
            "risk_level": "emergency",
            "message_to_user": "Neurologic red-flag symptoms detected. Please seek emergency care now.",
            "suggested_department": "Emergency Department",
            "recommendation": "Immediate neurologic assessment is recommended.",
            "rationale": "Possible acute neurologic emergency.",
        },
    ],
}

NEGATION_PATTERNS = {
    "zh": ["没有", "无", "并无", "否认", "不是"],
    "en": ["no", "not", "denies", "without"],
}


def _is_negated(text: str, keyword: str, lang: str) -> bool:
    lower_text = text.lower()
    lower_keyword = keyword.lower()
    start = lower_text.find(lower_keyword)
    if start == -1:
        return False
    window = lower_text[max(0, start - 8) : start]
    for neg in NEGATION_PATTERNS.get(lang, []):
        if neg in window:
            return True
    if lang == "en":
        pattern = rf"(no|not|denies|without)\s+[\w\s]{{0,20}}{re.escape(lower_keyword)}"
        return re.search(pattern, lower_text) is not None
    return False


def check_red_flags(text: str, lang: str) -> Dict:
    normalized = (text or "").lower()
    matched_keywords: List[str] = []
    selected_rule = None

    for rule in RED_FLAG_RULES.get(lang, []):
        matched = []
        for keyword in rule["keywords"]:
            if keyword.lower() not in normalized:
                continue
            if _is_negated(normalized, keyword, lang):
                continue
            matched.append(keyword)
        if not matched:
            continue
        matched_keywords.extend(matched)
        selected_rule = rule
        if rule["risk_level"] == "emergency":
            break

    if not matched_keywords or selected_rule is None:
        return {
            "triggered": False,
            "risk_level": "none",
            "matched_keywords": [],
            "message_to_user": "",
            "rationale": "",
            "recommendation": "",
            "suggested_department": "",
        }

    payload = {
        "triggered": True,
        "risk_level": selected_rule["risk_level"],
        "matched_keywords": matched_keywords,
        "message_to_user": selected_rule["message_to_user"],
        "rationale": selected_rule["rationale"],
        "recommendation": selected_rule["recommendation"],
        "suggested_department": selected_rule["suggested_department"],
    }
    payload["message"] = payload["message_to_user"]
    payload["keywords"] = payload["matched_keywords"]
    return payload
