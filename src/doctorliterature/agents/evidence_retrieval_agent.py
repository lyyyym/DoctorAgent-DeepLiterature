from __future__ import annotations

import re
from typing import Dict, List

from doctorliterature.agents.base_agent import BaseAgent
from doctorliterature.medical.evidence_retriever import EvidenceRetriever


class EvidenceRetrievalAgent(BaseAgent):
    def __init__(self, settings):
        super().__init__(settings=settings, name="EvidenceRetrievalAgent", backend_group="coordinator")
        self.retriever = EvidenceRetriever(settings)

    def run(self, interview_result: Dict, session: Dict) -> Dict:
        plan = self._build_plan(interview_result, session)
        bundle = self.retriever.retrieve(plan)
        return {
            "agent": "EvidenceRetrievalAgent",
            "plan": plan,
            "bundle": bundle,
        }

    def _build_plan(self, interview_result: Dict, session: Dict) -> Dict:
        chief_complaint = (session.get("initial_message") or "").strip()
        candidate_hypotheses = interview_result.get("candidate_hypotheses") or []
        hypothesis_names = self._extract_hypothesis_names(candidate_hypotheses)
        default = self._fallback_plan(chief_complaint, hypothesis_names)
        try:
            result = self.generate_json(
                messages=self._build_messages(interview_result, session, default),
                default=default,
                temperature=0.1,
                max_tokens=640,
            )
        except Exception:
            result = dict(default)

        raw_clinical_questions = result.get("clinical_questions", default["clinical_questions"])
        clinical_questions = raw_clinical_questions
        if not isinstance(clinical_questions, list):
            clinical_questions = default["clinical_questions"]
        clinical_questions = [
            self._normalize_clinical_question(str(item), default["topic"], chief_complaint)
            for item in clinical_questions
            if str(item).strip()
        ][:5]

        raw_query_specs = result.get("queries", default["queries"])
        query_specs = raw_query_specs
        if not isinstance(query_specs, list):
            query_specs = default["queries"]

        normalized_queries: List[Dict[str, object]] = []
        for item in query_specs:
            if not isinstance(item, dict):
                continue
            query = str(item.get("query", "")).strip()
            intent = str(item.get("intent", "web")).strip().lower() or "web"
            providers = [str(provider).lower() for provider in item.get("providers", []) if str(provider).lower()]
            if not query:
                continue
            normalized_queries.append(
                {
                    "query": self._normalize_query(query, default["topic"], chief_complaint),
                    "intent": intent,
                    "providers": providers or self._default_providers(intent),
                }
            )

        if not normalized_queries:
            normalized_queries = default["queries"]

        return {
            "clinical_questions": clinical_questions or default["clinical_questions"],
            "queries": normalized_queries[:5],
            "topic": default["topic"],
            "source_topic": default["source_topic"],
            "raw_clinical_questions": raw_clinical_questions if isinstance(raw_clinical_questions, list) else default["clinical_questions"],
            "raw_queries": raw_query_specs if isinstance(raw_query_specs, list) else default["queries"],
        }

    def _build_messages(self, interview_result: Dict, session: Dict, default: Dict) -> List[Dict[str, str]]:
        system = """You are the Evidence Retrieval Agent in a medical multi-agent workflow.

Return strict JSON only.

Schema:
{
  "clinical_questions": [string],
  "queries": [
    {
      "query": string,
      "intent": "guideline" | "review" | "trial" | "drug_label" | "web",
      "providers": [string]
    }
  ]
}

Rules:
- Prefer guideline-first evidence strategy.
- Use 3 to 5 targeted queries.
- Use pubmed for review/trial when appropriate.
- Use serpapi for guideline, drug label, and general web evidence when appropriate.
"""
        user = (
            f"Chief complaint:\n{session.get('initial_message', '')}\n\n"
            f"Interview result:\n{interview_result}\n\n"
            f"Fallback plan:\n{default}"
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _fallback_plan(self, chief_complaint: str, hypothesis_names: List[str]) -> Dict:
        topic = self._choose_topic(chief_complaint, hypothesis_names)
        symptom_context = self._chief_complaint_topic(chief_complaint)
        differential_context = topic or symptom_context or "undifferentiated symptom"
        return {
            "topic": topic,
            "source_topic": symptom_context,
            "clinical_questions": [
                f"What guidelines support evaluation of {topic}?",
                f"What are the key differential diagnoses for {differential_context}?",
                f"What immediate management or contraindications matter for {topic}?",
            ],
            "queries": [
                {
                    "query": f"{topic} clinical guideline",
                    "intent": "guideline",
                    "providers": self._default_providers("guideline"),
                },
                {
                    "query": f"{topic} systematic review differential diagnosis",
                    "intent": "review",
                    "providers": self._default_providers("review"),
                },
                {
                    "query": f"{topic} randomized trial management",
                    "intent": "trial",
                    "providers": self._default_providers("trial"),
                },
                {
                    "query": f"{topic} prescribing information contraindications",
                    "intent": "drug_label",
                    "providers": self._default_providers("drug_label"),
                },
                {
                    "query": f"{topic} red flags differential diagnosis",
                    "intent": "web",
                    "providers": self._default_providers("web"),
                },
            ],
        }

    @staticmethod
    def _default_providers(intent: str) -> List[str]:
        if intent in {"review", "trial"}:
            return ["pubmed"]
        return ["serpapi", "pubmed"] if intent == "guideline" else ["serpapi"]

    @staticmethod
    def _extract_hypothesis_names(candidate_hypotheses: List[Dict]) -> List[str]:
        names: List[str] = []
        for item in candidate_hypotheses:
            if not isinstance(item, dict):
                continue
            value = (
                item.get("normalized_diagnosis")
                or item.get("diagnosis")
                or item.get("raw_diagnosis")
                or ""
            )
            normalized = EvidenceRetrievalAgent._clean_topic(str(value))
            if normalized and normalized not in names:
                names.append(normalized)
        return names

    @staticmethod
    def _choose_topic(chief_complaint: str, hypothesis_names: List[str]) -> str:
        if hypothesis_names:
            return hypothesis_names[0]
        topic = EvidenceRetrievalAgent._chief_complaint_topic(chief_complaint)
        return topic or "undifferentiated symptom"

    @staticmethod
    def _chief_complaint_topic(chief_complaint: str) -> str:
        text = (chief_complaint or "").strip()
        if not text:
            return ""
        compact = re.sub(r"\s+", " ", text)
        return compact[:80].strip(" ,;:.")

    @staticmethod
    def _clean_topic(text: str) -> str:
        candidate = (text or "").strip()
        candidate = re.sub(r"^(?:diagnosis[:：]|possible diagnosis[:：])\s*", "", candidate, flags=re.IGNORECASE).strip()
        candidate = re.split(r"[.。!！?？\n]", candidate, maxsplit=1)[0].strip()
        candidate = re.sub(r"\b(?:based on your symptoms and history|according to your symptoms)\b", "", candidate, flags=re.IGNORECASE)
        candidate = candidate.strip(" ,;:.-")
        return candidate

    @classmethod
    def _normalize_clinical_question(cls, question: str, topic: str, chief_complaint: str) -> str:
        raw = (question or "").strip()
        if not raw:
            return raw
        normalized = raw
        malformed = "based on your symptoms and history" in raw.lower() or len(raw) > 140
        if malformed:
            lowered = raw.lower()
            if "guideline" in lowered or "evaluation" in lowered:
                normalized = f"What guidelines support evaluation of {topic}?"
            elif "differential" in lowered:
                normalized = f"What are the key differential diagnoses for {topic}?"
            elif "management" in lowered or "contraindication" in lowered:
                normalized = f"What immediate management or contraindications matter for {topic}?"
            else:
                normalized = f"What evidence best informs evaluation and management of {topic or chief_complaint}?"
        return normalized

    @classmethod
    def _normalize_query(cls, query: str, topic: str, chief_complaint: str) -> str:
        raw = (query or "").strip()
        if not raw:
            return raw
        normalized = raw
        lower = raw.lower()
        if "based on your symptoms and history" in lower or len(raw) > 140:
            if "guideline" in lower:
                normalized = f"{topic} clinical guideline"
            elif "review" in lower or "differential" in lower:
                normalized = f"{topic} systematic review differential diagnosis"
            elif "trial" in lower or "management" in lower:
                normalized = f"{topic} randomized trial management"
            elif "label" in lower or "contraindication" in lower:
                normalized = f"{topic} prescribing information contraindications"
            else:
                normalized = f"{topic or chief_complaint} evidence review"
        normalized = cls._clean_topic(normalized)
        if not normalized:
            normalized = f"{topic or chief_complaint} evidence review".strip()
        return normalized
