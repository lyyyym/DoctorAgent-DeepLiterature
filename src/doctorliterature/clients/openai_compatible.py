from __future__ import annotations

import json
import re
from typing import Any, Dict, List

import requests


class OpenAICompatibleClient:
    def __init__(self, api_url: str, api_key: str, model_name: str):
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name

    def chat(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> str:
        if not self.api_url or not self.model_name:
            raise ValueError("OpenAI-compatible backend is not fully configured.")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        response = requests.post(
            self._resolve_chat_url(),
            headers=headers,
            json=payload,
            timeout=180,
        )
        response.raise_for_status()
        return self._extract_content(response)

    def _resolve_chat_url(self) -> str:
        if self.api_url.endswith("/chat/completions"):
            return self.api_url
        if self.api_url.endswith("/v1"):
            return f"{self.api_url}/chat/completions"
        return f"{self.api_url}/v1/chat/completions"

    def _extract_content(self, response: requests.Response) -> str:
        content_type = (response.headers.get("content-type") or "").lower()
        if "text/event-stream" in content_type:
            return self._parse_sse_content(response.text)

        body = response.json()
        return self._extract_content_from_body(body)

    @staticmethod
    def _extract_content_from_body(body: Dict[str, Any]) -> str:
        choices = body.get("choices") or []
        if not choices:
            raise ValueError("OpenAI-compatible response does not contain choices.")

        choice = choices[0] or {}
        message = choice.get("message") or {}
        if isinstance(message, dict):
            if message.get("content"):
                return str(message["content"])
            if message.get("reasoning_content"):
                return str(message["reasoning_content"])

        delta = choice.get("delta") or {}
        if isinstance(delta, dict):
            if delta.get("content"):
                return str(delta["content"])
            if delta.get("reasoning_content"):
                return str(delta["reasoning_content"])

        return ""

    def _parse_sse_content(self, text: str) -> str:
        fragments: List[str] = []
        reasoning_fragments: List[str] = []
        full_message: str | None = None
        reasoning_message: str | None = None

        for event in self._split_sse_events(text):
            if not event or event == "[DONE]":
                continue

            try:
                body = json.loads(event)
            except json.JSONDecodeError:
                body = None

            if isinstance(body, dict):
                choices = body.get("choices") or []
                if choices:
                    choice = choices[0] or {}
                    message = choice.get("message") or {}
                    if isinstance(message, dict):
                        if message.get("content"):
                            full_message = str(message["content"])
                        if message.get("reasoning_content"):
                            reasoning_message = str(message["reasoning_content"])

                    delta = choice.get("delta") or {}
                    if isinstance(delta, dict):
                        if delta.get("content"):
                            fragments.append(str(delta["content"]))
                        if delta.get("reasoning_content"):
                            reasoning_fragments.append(str(delta["reasoning_content"]))
                    continue

            fallback_content = self._extract_content_from_event_text(event)
            if fallback_content is not None:
                full_message = fallback_content

            fallback_reasoning = self._extract_reasoning_from_event_text(event)
            if fallback_reasoning is not None:
                reasoning_message = fallback_reasoning

            fallback_delta = self._extract_delta_from_event_text(event)
            if fallback_delta is not None:
                fragments.append(fallback_delta)

            fallback_reasoning_delta = self._extract_reasoning_delta_from_event_text(event)
            if fallback_reasoning_delta is not None:
                reasoning_fragments.append(fallback_reasoning_delta)

        if fragments:
            return "".join(fragments)
        if full_message is not None:
            return full_message
        if reasoning_fragments:
            return "".join(reasoning_fragments)
        if reasoning_message is not None:
            return reasoning_message
        return ""

    @staticmethod
    def _split_sse_events(text: str) -> List[str]:
        events: List[str] = []
        buffer: List[str] = []

        for raw_line in text.splitlines():
            line = raw_line.rstrip("\r")
            if not line.strip():
                if buffer:
                    events.append("\n".join(buffer).strip())
                    buffer = []
                continue

            if line.lstrip().startswith("data:"):
                _, data = line.split("data:", 1)
                buffer.append(data.lstrip())
            else:
                buffer.append(line)

        if buffer:
            events.append("\n".join(buffer).strip())
        return events

    def _extract_content_from_event_text(self, event: str) -> str | None:
        patterns = [
            r'"message"\s*:\s*\{[\s\S]*?"content"\s*:\s*"([\s\S]*?)"\s*,\s*"reasoning_content"',
            r'"message"\s*:\s*\{[\s\S]*?"content"\s*:\s*"([\s\S]*?)"\s*,\s*"tool_calls"',
        ]
        for pattern in patterns:
            match = re.search(pattern, event)
            if match:
                return self._decode_json_fragment(match.group(1))
        return None

    def _extract_reasoning_from_event_text(self, event: str) -> str | None:
        patterns = [
            r'"message"\s*:\s*\{[\s\S]*?"reasoning_content"\s*:\s*"([\s\S]*?)"\s*,\s*"tool_calls"',
            r'"message"\s*:\s*\{[\s\S]*?"reasoning_content"\s*:\s*"([\s\S]*?)"\s*\}',
        ]
        for pattern in patterns:
            match = re.search(pattern, event)
            if match:
                return self._decode_json_fragment(match.group(1))
        return None

    def _extract_delta_from_event_text(self, event: str) -> str | None:
        match = re.search(r'"delta"\s*:\s*\{[\s\S]*?"content"\s*:\s*"([\s\S]*?)"', event)
        if not match:
            return None
        return self._decode_json_fragment(match.group(1))

    def _extract_reasoning_delta_from_event_text(self, event: str) -> str | None:
        match = re.search(r'"delta"\s*:\s*\{[\s\S]*?"reasoning_content"\s*:\s*"([\s\S]*?)"', event)
        if not match:
            return None
        return self._decode_json_fragment(match.group(1))

    @staticmethod
    def _decode_json_fragment(fragment: str) -> str:
        try:
            return json.loads(f'"{fragment}"')
        except Exception:
            return (
                fragment.replace('\\n', '\n')
                .replace('\\r', '\r')
                .replace('\\t', '\t')
                .replace('\\"', '"')
                .replace('\\\\', '\\')
            )
