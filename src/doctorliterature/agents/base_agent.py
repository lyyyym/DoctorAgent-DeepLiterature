from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from doctorliterature.clients.openai_compatible import OpenAICompatibleClient
from doctorliterature.config import Settings


class BaseAgent:
    _local_model_cache: Dict[Tuple[str, str], Tuple[object, object]] = {}

    def __init__(self, settings: Settings, name: str, backend_group: str = "coordinator"):
        self.settings = settings
        self.name = name
        self.backend_group = backend_group
        self.config = self._resolve_backend_config()
        self._remote_client = None
        if self.config.backend == "openai-compatible":
            self._remote_client = OpenAICompatibleClient(
                api_url=self.config.openai_compatible.api_url,
                api_key=self.config.openai_compatible.api_key,
                model_name=self.config.openai_compatible.model_name,
            )

    def _resolve_backend_config(self):
        if self.backend_group == "doctor":
            return self.settings.doctor_agent
        if self.backend_group == "coordinator":
            return self.settings.coordinator_agent
        raise ValueError(f"Unsupported backend group: {self.backend_group}")

    @classmethod
    def _load_local_model(cls, model_path: str, device: str) -> Tuple[object, object]:
        if not model_path:
            raise ValueError("Local model path is empty.")

        cache_key = (model_path, device)
        cached = BaseAgent._local_model_cache.get(cache_key)
        if cached is not None:
            return cached

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            padding_side="left",
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
        }
        if device == "auto":
            model_kwargs["device_map"] = "auto"
            model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
            model.to(device)
        model.eval()

        BaseAgent._local_model_cache[cache_key] = (tokenizer, model)
        return tokenizer, model

    def _run_local_model(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> str:
        import torch

        tokenizer, model = self._load_local_model(self.config.model_path, self.config.device)
        if hasattr(tokenizer, "apply_chat_template"):
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt_text = ""
            for message in messages:
                prompt_text += f"{message['role'].title()}:\n{message['content']}\n\n"
            prompt_text += "Assistant:\n"

        if not prompt_text.rstrip().endswith("<think>"):
            prompt_text += "<think>"

        model_inputs = tokenizer(prompt_text, return_tensors="pt")
        model_device = next(model.parameters()).device
        model_inputs = {key: value.to(model_device) for key, value in model_inputs.items()}

        generate_kwargs = {
            "max_new_tokens": max_tokens,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if temperature > 0:
            generate_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": temperature,
                    "top_p": self.config.top_p,
                }
            )
        else:
            generate_kwargs["do_sample"] = False

        with torch.no_grad():
            outputs = model.generate(**model_inputs, **generate_kwargs)

        response_ids = outputs[0][model_inputs["input_ids"].shape[1] :]
        return tokenizer.decode(response_ids, skip_special_tokens=True).strip()

    def generate_text(self, messages: List[Dict[str, str]], temperature: float | None = None, max_tokens: int | None = None) -> str:
        temperature = self.config.temperature if temperature is None else temperature
        max_tokens = self.config.max_new_tokens if max_tokens is None else max_tokens

        if self.config.backend == "transformers-local":
            return self._run_local_model(messages, temperature=temperature, max_tokens=max_tokens)
        if self.config.backend == "openai-compatible":
            if self._remote_client is None:
                raise ValueError("OpenAI-compatible backend is not initialized.")
            return self._remote_client.chat(messages=messages, temperature=temperature, max_tokens=max_tokens)
        raise ValueError(f"Unsupported backend for {self.name}: {self.config.backend}")

    def generate_json(
        self,
        messages: List[Dict[str, str]],
        default: Dict[str, Any],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Dict[str, Any]:
        raw_text = self.generate_text(messages=messages, temperature=temperature, max_tokens=max_tokens)
        parsed = self._extract_json(raw_text)
        if parsed is None:
            payload = dict(default)
            payload["_raw"] = raw_text
            return payload
        parsed["_raw"] = raw_text
        return parsed

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any] | None:
        if not text:
            return None
        candidates = [text.strip()]
        if "```json" in text:
            start = text.find("```json") + len("```json")
            end = text.find("```", start)
            if end != -1:
                candidates.insert(0, text[start:end].strip())
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            candidates.insert(0, text[first_brace : last_brace + 1].strip())

        for candidate in candidates:
            try:
                data = json.loads(candidate)
            except Exception:
                continue
            if isinstance(data, dict):
                return data
        return None
