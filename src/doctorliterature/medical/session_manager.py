from __future__ import annotations

import copy
import threading
import time
import uuid
from typing import Any, Dict, Optional


class ConsultationSessionManager:
    def __init__(self) -> None:
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create_session(self, lang: str, max_turns: int, initial_message: str = "") -> Dict[str, Any]:
        now = time.time()
        session = {
            "session_id": str(uuid.uuid4()),
            "lang": lang,
            "status": "diagnostic_interview",
            "workflow_state": "diagnostic_interview",
            "turn_count": 0,
            "max_turns": max(1, int(max_turns)),
            "created_at": now,
            "updated_at": now,
            "initial_message": initial_message,
            "dialogue_history": [],
            "medical_memory": {},
            "interview_result": {},
            "evidence_bundle": {},
            "clinical_reasoning": {},
            "safety_assessment": {},
            "documentation": {},
            "agent_trace": [],
        }
        with self._lock:
            self._sessions[session["session_id"]] = session
        return copy.deepcopy(session)

    def get_session(self, session_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not session_id:
            return None
        with self._lock:
            session = self._sessions.get(session_id)
            return copy.deepcopy(session) if session else None

    def save_session(self, session: Dict[str, Any]) -> Dict[str, Any]:
        session_copy = copy.deepcopy(session)
        session_copy["updated_at"] = time.time()
        with self._lock:
            self._sessions[session_copy["session_id"]] = session_copy
        return copy.deepcopy(session_copy)

    def reset_session(self, session_id: Optional[str]) -> None:
        if not session_id:
            return
        with self._lock:
            self._sessions.pop(session_id, None)


_SESSION_MANAGER = ConsultationSessionManager()


def get_session_manager() -> ConsultationSessionManager:
    return _SESSION_MANAGER
