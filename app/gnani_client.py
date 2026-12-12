"""Pure Gnani AI Vachana API Platform client (Prisma v3.0 STT, Evon v3.5 LLM, Timbre v3.0 TTS)."""

from __future__ import annotations

import base64
import json
from typing import AsyncIterator, Optional

import httpx
import websockets

from app.config import STT_DOMAIN_TOPIC, STT_KEYTERMS, Settings


class GnaniConfigError(RuntimeError):
    """Raised when GNANI_API_KEY is missing or unconfigured."""


class GnaniAPIError(RuntimeError):
    """Raised when a Gnani Vachana API call fails."""


class GnaniClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _require_key(self) -> str:
        if not self.settings.has_api_key:
            raise GnaniConfigError(
                "GNANI_API_KEY is missing. Get your key at https://app.gnani.ai/voice and set it in .env."
            )
        return self.settings.gnani_api_key

    def _headers(self) -> dict[str, str]:
        return {"X-API-Key-ID": self._require_key()}

    def stt_ws_url(self) -> str:
        return f"{self.settings.gnani_ws_base_url}/stt/v3/stream"

    def stt_ws_headers(
        self,
        *,
        sample_rate: int = 16000,
        language_code: Optional[str] = None,
        previous_text: str = "",
    ) -> dict[str, str]:
        headers = {
            "x-api-key-id": self._require_key(),
            "model": self.settings.stt_model,
            "language_code": language_code or self.settings.stt_language,
            "format": self.settings.stt_format,
            "x-sample-rate": str(sample_rate),
            "topic": STT_DOMAIN_TOPIC,
            "keyterms": json.dumps(STT_KEYTERMS, ensure_ascii=True),
        }
        if previous_text:
            headers["previous_text"] = previous_text[-600:]
        return headers

    async def open_stt_stream(
        self,
        *,
        sample_rate: int = 16000,
        language_code: Optional[str] = None,
        previous_text: str = "",
    ):
        """Open a live WebSocket connection to Gnani Prisma v3.0 streaming STT."""
        headers = self.stt_ws_headers(
            sample_rate=sample_rate,
            language_code=language_code,
            previous_text=previous_text,
        )
        return await websockets.connect(
            self.stt_ws_url(),
            additional_headers=headers,
            max_size=4 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        )

    async def transcribe_rest(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "clip.wav",
        content_type: str = "audio/wav",
        language_code: Optional[str] = None,
        previous_text: str = "",
    ) -> dict:
        """Transcribe a short audio clip (<=30s) via Gnani Prisma v3.0 REST API."""
        url = f"{self.settings.gnani_base_url}/stt/v3"
        data = {
            "model": self.settings.stt_model,
            "language_code": language_code or self.settings.stt_language,
            "format": self.settings.stt_format,
            "topic": STT_DOMAIN_TOPIC,
            "keyterms": json.dumps(STT_KEYTERMS, ensure_ascii=True),
        }
        if previous_text:
            data["previous_text"] = previous_text[-600:]

        files = {"audio_file": (filename, audio_bytes, content_type)}
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(url, headers=self._headers(), data=data, files=files)
        if resp.status_code >= 400:
            raise GnaniAPIError(f"Gnani STT REST error {resp.status_code}: {resp.text}")
        return resp.json()

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 900,
    ) -> str:
        """Call Gnani Evon v3.5 OpenAI-compatible Chat Completions endpoint."""
        url = f"{self.settings.gnani_base_url}/v1/chat/completions"
        headers = {**self._headers(), "Content-Type": "application/json"}
        payload = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": "none",
        }
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise GnaniAPIError(f"Gnani Evon v3.5 error {resp.status_code}: {resp.text}")
        body = resp.json()
        try:
            msg = body["choices"][0]["message"]
            return msg.get("content") or msg.get("reasoning") or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise GnaniAPIError(f"Unexpected Evon v3.5 response shape: {body}") from exc

    async def synthesize_tts_bytes(
        self,
        text: str,
        *,
        language: str = "en-IN",
        voice: Optional[str] = None,
        container: str = "wav",
        sample_rate: int = 24000,
    ) -> bytes:
        """Synthesize speech using Gnani Timbre v3.0 REST inference endpoint."""
        url = f"{self.settings.gnani_base_url}/api/v1/tts/inference"
        headers = {**self._headers(), "Content-Type": "application/json"}
        payload = {
            "text": text[:2048],
            "voice": voice or self.settings.tts_voice,
            "model": self.settings.tts_model,
            "language": language,
            "audio_config": {
                "sample_rate": sample_rate,
                "container": container,
            },
        }
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise GnaniAPIError(f"Gnani Timbre v3.0 TTS error {resp.status_code}: {resp.text}")
        return resp.content

    async def stream_tts_sse(
        self,
        text: str,
        *,
        language: str = "en-IN",
        voice: Optional[str] = None,
        container: str = "wav",
        sample_rate: int = 24000,
    ) -> AsyncIterator[bytes]:
        """Stream synthesized audio chunks via Gnani Timbre v3.0 SSE endpoint."""
        url = f"{self.settings.gnani_base_url}/api/v1/tts/sse"
        headers = {**self._headers(), "Content-Type": "application/json"}
        payload = {
            "text": text[:2048],
            "voice": voice or self.settings.tts_voice,
            "model": self.settings.tts_model,
            "language": language,
            "audio_config": {
                "sample_rate": sample_rate,
                "container": container,
            },
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    err_body = await resp.aread()
                    raise GnaniAPIError(
                        f"Gnani Timbre v3.0 SSE error {resp.status_code}: {err_body.decode('utf-8', errors='replace')}"
                    )
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if not data_str:
                        continue
                    event = json.loads(data_str)
                    audio_b64 = event.get("audio")
                    if audio_b64:
                        yield base64.b64decode(audio_b64)
                    if event.get("is_final"):
                        break
