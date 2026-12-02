"""OpenRouter chat-completions client for the open-weight models."""
from __future__ import annotations

import json
import os
import time
from typing import Any

from openai import OpenAI

from .base import BaseClient, CallResult, OutputMode
from schema import DIAGNOSIS_SCHEMA, SCHEMA_NAME, is_valid_payload


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

SCHEMA_INSTRUCTION = (
    "\n\nThe required JSON schema is:\n"
    + json.dumps(DIAGNOSIS_SCHEMA, ensure_ascii=False)
    + "\nReturn exactly one JSON object with exactly the required keys. "
    "Use null for primary_diagnosis when no diagnosis can be made. "
    "Do not use alternate key names such as final_diagnosis, report, impression, or findings."
)


class OpenRouterClient(BaseClient):
    name = "openrouter"

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY not set")
        self.client = OpenAI(api_key=key, base_url=OPENROUTER_BASE_URL, timeout=120.0)

    def _extra_body(self) -> dict[str, Any]:
        extra_body: dict[str, Any] = {"reasoning": {"effort": str(self.cfg.get("reasoning_effort", "medium")).lower()}}
        if self.cfg.get("include_reasoning", True):
            extra_body["include_reasoning"] = True
        return extra_body

    @staticmethod
    def _parse_jsonish(text: str) -> dict | None:
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        try:
            parsed, _idx = json.JSONDecoder().raw_decode(text.lstrip())
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                return None
        return None

    @staticmethod
    def _message(raw: dict) -> dict:
        return ((raw.get("choices") or [{}])[0] or {}).get("message") or {}

    @classmethod
    def _extract_reasoning(cls, raw: dict) -> str | None:
        msg = cls._message(raw)
        parts = [str(msg[key]) for key in ("reasoning", "reasoning_content") if msg.get(key)]
        if msg.get("reasoning_details"):
            parts.append(json.dumps(msg["reasoning_details"], ensure_ascii=False, default=str))
        return "\n".join(parts) or None

    @classmethod
    def _tool_arguments(cls, raw: dict) -> str | None:
        calls = cls._message(raw).get("tool_calls") or []
        args = ((calls[0] or {}).get("function") or {}).get("arguments") if calls else None
        return str(args) if args else None

    def call(
        self,
        prompt: str,
        seed: int | None = None,
        output_mode: OutputMode = "strict_json",
        system_prompt: str | None = None,
        image_data_uri: str | None = None,
    ) -> CallResult:
        request_prompt = prompt + SCHEMA_INSTRUCTION if output_mode == "strict_json" else prompt
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if image_data_uri:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": request_prompt},
                    {"type": "image_url", "image_url": {"url": image_data_uri}},
                ],
            })
        else:
            messages.append({"role": "user", "content": request_prompt})
        extra_body = self._extra_body()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.cfg.get("max_output_tokens", 4000),
            "temperature": self.cfg.get("temperature", 1.0),
            "extra_body": extra_body,
        }
        if output_mode == "strict_json":
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": SCHEMA_NAME, "strict": True, "schema": DIAGNOSIS_SCHEMA},
            }
        elif output_mode == "loose_json":
            kwargs["response_format"] = {"type": "json_object"}
        if seed is not None:
            kwargs["seed"] = seed
        request = {
            "endpoint_family": "openrouter",
            "model": self.model,
            "output_mode": output_mode,
            "messages": messages,
            "temperature": kwargs["temperature"],
            "max_tokens": kwargs["max_tokens"],
            "seed": seed,
            "response_format": kwargs.get("response_format"),
            "reasoning": extra_body["reasoning"],
            "include_reasoning": extra_body.get("include_reasoning"),
            "system_prompt_present": bool(system_prompt),
        }

        start = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as e:
            return CallResult(
                latency_ms=int((time.perf_counter() - start) * 1000),
                error=f"{type(e).__name__}: {e}",
                output_mode=output_mode,
                request=request,
            )
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        raw = resp.model_dump(mode="json")
        text = self._message(raw).get("content") or ""
        if output_mode == "strict_json":
            text = self._tool_arguments(raw) or text
        parsed = None if output_mode == "prose_only" else self._parse_jsonish(text)
        usage = raw.get("usage") or {}
        provider_error = raw.get("error")
        return CallResult(
            text=text,
            parsed=parsed,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            latency_ms=elapsed_ms,
            raw=raw,
            error=f"ProviderResponseError: {json.dumps(provider_error, ensure_ascii=False, default=str)}" if provider_error else None,
            thinking=self._extract_reasoning(raw),
            schema_valid=is_valid_payload(parsed) if output_mode == "strict_json" else True,
            output_mode=output_mode,
            request=request,
            response_id=raw.get("id"),
        )
