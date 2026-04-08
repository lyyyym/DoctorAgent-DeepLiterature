from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yml"


@dataclass
class AppConfig:
    title: str
    language: str
    timezone: str


@dataclass
class OpenAICompatibleConfig:
    api_url: str
    api_key: str
    model_name: str


@dataclass
class ModelBackendConfig:
    backend: str
    model_path: str
    device: str
    max_new_tokens: int
    temperature: float
    top_p: float
    openai_compatible: OpenAICompatibleConfig


@dataclass
class DoctorAgentConfig(ModelBackendConfig):
    max_turns: int
    force_final_on_max_turns: bool
    show_reasoning: bool


@dataclass
class SerpAPIConfig:
    api_url: str
    api_key: str
    gl: str
    hl: str


@dataclass
class EvidenceConfig:
    enabled: bool
    max_results_per_provider: int
    providers: List[str]
    serpapi: SerpAPIConfig


@dataclass
class Settings:
    app: AppConfig
    doctor_agent: DoctorAgentConfig
    coordinator_agent: ModelBackendConfig
    evidence: EvidenceConfig
    project_root: Path


def _expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_env(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, str):
        pattern = re.compile(r"\$\{([^}]+)\}")

        def replace(match: re.Match[str]) -> str:
            return os.getenv(match.group(1), "")

        return pattern.sub(replace, value)
    return value


def _bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if value is None:
        return default
    return bool(value)


def _read_yaml(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    return _expand_env(payload)


@lru_cache(maxsize=1)
def get_settings(config_path: str | None = None) -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    resolved_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    payload = _read_yaml(resolved_path)

    app_payload = payload.get("app", {})
    doctor_payload = payload.get("doctor_agent", {})
    coordinator_payload = payload.get("coordinator_agent", {})
    evidence_payload = payload.get("evidence", {})
    openai_payload = doctor_payload.get("openai_compatible", {})
    coordinator_openai_payload = coordinator_payload.get("openai_compatible", {})
    serpapi_payload = evidence_payload.get("serpapi", {})

    return Settings(
        app=AppConfig(
            title=app_payload.get("title", "DoctorAgent DeepLiterature Inference"),
            language=app_payload.get("language", "zh"),
            timezone=app_payload.get("timezone", "Asia/Shanghai"),
        ),
        doctor_agent=DoctorAgentConfig(
            backend=doctor_payload.get("backend", "transformers-local"),
            model_path=doctor_payload.get("model_path", ""),
            device=doctor_payload.get("device", "auto") or "auto",
            max_new_tokens=int(doctor_payload.get("max_new_tokens", 512)),
            temperature=float(doctor_payload.get("temperature", 0.2)),
            top_p=float(doctor_payload.get("top_p", 0.9)),
            max_turns=int(doctor_payload.get("max_turns", 6)),
            force_final_on_max_turns=_bool(doctor_payload.get("force_final_on_max_turns", True), True),
            show_reasoning=_bool(doctor_payload.get("show_reasoning", False), False),
            openai_compatible=OpenAICompatibleConfig(
                api_url=openai_payload.get("api_url", "").rstrip("/"),
                api_key=openai_payload.get("api_key", ""),
                model_name=openai_payload.get("model_name", ""),
            ),
        ),
        coordinator_agent=ModelBackendConfig(
            backend=coordinator_payload.get("backend", "openai-compatible"),
            model_path=coordinator_payload.get("model_path", ""),
            device=coordinator_payload.get("device", "auto") or "auto",
            max_new_tokens=int(coordinator_payload.get("max_new_tokens", 1024)),
            temperature=float(coordinator_payload.get("temperature", 0.2)),
            top_p=float(coordinator_payload.get("top_p", 0.9)),
            openai_compatible=OpenAICompatibleConfig(
                api_url=coordinator_openai_payload.get("api_url", "").rstrip("/"),
                api_key=coordinator_openai_payload.get("api_key", ""),
                model_name=coordinator_openai_payload.get("model_name", ""),
            ),
        ),
        evidence=EvidenceConfig(
            enabled=_bool(evidence_payload.get("enabled", True), True),
            max_results_per_provider=int(evidence_payload.get("max_results_per_provider", 3)),
            providers=list(evidence_payload.get("providers", ["pubmed"])),
            serpapi=SerpAPIConfig(
                api_url=serpapi_payload.get("api_url", "https://serpapi.com/search"),
                api_key=serpapi_payload.get("api_key", ""),
                gl=serpapi_payload.get("gl", "us"),
                hl=serpapi_payload.get("hl", "en"),
            ),
        ),
        project_root=PROJECT_ROOT,
    )
