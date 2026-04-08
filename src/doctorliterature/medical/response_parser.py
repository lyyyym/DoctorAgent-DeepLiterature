from __future__ import annotations

import re
from typing import Dict

QUESTION_PATTERN = re.compile(r"Question\s*:\s*(.+)", re.IGNORECASE | re.DOTALL)
DIAGNOSIS_PATTERN = re.compile(r"Diagnosis\s*:\s*(.*?)(?:Recommendation\s*:|$)", re.IGNORECASE | re.DOTALL)
RECOMMENDATION_PATTERN = re.compile(r"Recommendation\s*:\s*(.+)", re.IGNORECASE | re.DOTALL)
ROLE_LEAK_PATTERN = re.compile(r"(?:</answer>|<\\/answer>|</think>|<\\/think>|<\|.*?\|>|(?:^|\n)\s*(?:Human|Assistant|User|System)\s*:)", re.IGNORECASE)
TRAILING_ROLE_WORDS_PATTERN = re.compile(r"(?:(?:Human|Assistant|User|System)\s*){2,}$", re.IGNORECASE)
THINK_BLOCK_PATTERN = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
ANSWER_BLOCK_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)


def sanitize_generated_text(text: str, keep_newlines: bool = True) -> str:
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = THINK_BLOCK_PATTERN.sub("", cleaned)

    answer_match = ANSWER_BLOCK_PATTERN.search(cleaned)
    if answer_match:
        cleaned = answer_match.group(1)
    elif "</answer>" in cleaned.lower():
        closing_match = re.search(r"</answer>", cleaned, flags=re.IGNORECASE)
        if closing_match:
            cleaned = cleaned[: closing_match.start()]

    leak_match = ROLE_LEAK_PATTERN.search(cleaned)
    if leak_match:
        cleaned = cleaned[: leak_match.start()]

    cleaned = re.sub(r"</?answer>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)
    cleaned = TRAILING_ROLE_WORDS_PATTERN.sub("", cleaned)
    cleaned = cleaned.strip(" \n\t`'\"")

    if not keep_newlines:
        cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def sanitize_field_text(text: str) -> str:
    cleaned = sanitize_generated_text(text, keep_newlines=False)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(" ，,;；")


def extract_answer_block(text: str) -> str:
    return sanitize_generated_text(text or "", keep_newlines=True)


def parse_doctor_response(text: str) -> Dict[str, str]:
    raw_text = text or ""
    answer_block = extract_answer_block(raw_text)

    question_match = QUESTION_PATTERN.search(answer_block)
    if question_match:
        return {
            "type": "question",
            "question": sanitize_field_text(question_match.group(1)),
            "raw_text": raw_text,
            "answer_block": answer_block,
        }

    diagnosis_match = DIAGNOSIS_PATTERN.search(answer_block)
    recommendation_match = RECOMMENDATION_PATTERN.search(answer_block)
    diagnosis = sanitize_field_text(diagnosis_match.group(1)) if diagnosis_match else ""
    recommendation = sanitize_field_text(recommendation_match.group(1)) if recommendation_match else ""
    if diagnosis or recommendation:
        return {
            "type": "diagnosis",
            "diagnosis": diagnosis,
            "recommendation": recommendation,
            "raw_text": raw_text,
            "answer_block": answer_block,
        }

    return {
        "type": "invalid",
        "content": sanitize_generated_text(answer_block, keep_newlines=True),
        "raw_text": raw_text,
        "answer_block": answer_block,
    }


def render_doctor_response(parsed_response: Dict[str, str], lang: str) -> str:
    response_type = parsed_response.get("type")
    if response_type == "question":
        question = sanitize_field_text(parsed_response.get("question", ""))
        return f"继续补充一下: {question}" if lang == "zh" else f"Follow-up question: {question}"

    if response_type == "diagnosis":
        diagnosis = sanitize_field_text(parsed_response.get("diagnosis", "")) or ("暂时无法明确诊断" if lang == "zh" else "No clear diagnosis yet")
        recommendation = sanitize_field_text(parsed_response.get("recommendation", "")) or (
            "建议尽快线下就医进一步评估" if lang == "zh" else "Please seek in-person evaluation."
        )
        if lang == "zh":
            return f"初步诊断: {diagnosis}\n建议: {recommendation}"
        return f"Diagnosis: {diagnosis}\nRecommendation: {recommendation}"

    return "模型输出暂时无法解析，请补充更具体的症状。" if lang == "zh" else "The consultation response could not be parsed."
