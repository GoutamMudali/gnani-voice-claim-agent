"""FastAPI backend relaying Gnani AI Vachana APIs (Prisma v3.0, Evon v3.5, Timbre v3.0) for phone browser PTT."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import websockets

from app.claim_engine import ClaimEngine
from app.config import BASE_DIR, Settings, get_settings
from app.gnani_client import GnaniAPIError, GnaniClient, GnaniConfigError
from app.policy_store import PolicyStore

STATIC_DIR = BASE_DIR / "static"


class TurnRequest(BaseModel):
    session_id: str
    transcript: str
    language_code: Optional[str] = None


class TTSRequest(BaseModel):
    text: str
    language: str = "en-IN"
    voice: Optional[str] = None


class ResetRequest(BaseModel):
    session_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = get_settings()
    policy_store = PolicyStore(settings.policies_path)
    gnani_client = GnaniClient(settings)
    claim_engine = ClaimEngine(gnani_client, policy_store, settings.claims_dir)

    app.state.settings = settings
    app.state.policy_store = policy_store
    app.state.gnani_client = gnani_client
    app.state.claim_engine = claim_engine
    yield


app = FastAPI(
    title="Gnani AI Voice Motor Claim Intake",
    description="Roadside push-to-talk motor insurance claim agent powered exclusively by Gnani AI APIs.",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    settings: Settings = app.state.settings
    store: PolicyStore = app.state.policy_store
    return {
        "ok": True,
        "gnani_api_configured": settings.has_api_key,
        "base_url": settings.gnani_base_url,
        "models": {
            "stt": settings.stt_model,
            "llm": settings.llm_model,
            "tts": settings.tts_model,
            "tts_voice": settings.tts_voice,
        },
        "synthetic_policies_count": len(store.records),
    }


@app.get("/api/policies")
async def list_synthetic_policies() -> dict:
    store: PolicyStore = app.state.policy_store
    return {
        "notice": "Synthetic policies and vehicles only.",
        "policies": [r.__dict__ for r in store.records],
    }


@app.get("/api/session/{session_id}")
async def get_session(session_id: str) -> dict:
    engine: ClaimEngine = app.state.claim_engine
    claim = engine.get_or_create(session_id)
    return {"claim": claim.to_dict()}


@app.post("/api/session/reset")
async def reset_session(req: ResetRequest) -> dict:
    engine: ClaimEngine = app.state.claim_engine
    claim = engine.reset_session(req.session_id)
    return {"claim": claim.to_dict()}


@app.post("/api/turn")
async def process_turn(req: TurnRequest):
    engine: ClaimEngine = app.state.claim_engine
    try:
        result = await engine.process_turn(
            req.session_id,
            req.transcript,
            stt_language=req.language_code,
        )
        return result
    except GnaniConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GnaniAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/stt/rest")
async def stt_rest(
    audio_file: UploadFile = File(...),
    language_code: Optional[str] = Form(default=None),
    session_id: Optional[str] = Form(default=None),
):
    gnani: GnaniClient = app.state.gnani_client
    engine: ClaimEngine = app.state.claim_engine
    prev_text = ""
    if session_id:
        claim = engine.get_or_create(session_id)
        if claim.history:
            prev_text = " ".join(m["content"] for m in claim.history[-3:])
    try:
        raw = await audio_file.read()
        result = await gnani.transcribe_rest(
            raw,
            filename=audio_file.filename or "clip.wav",
            content_type=audio_file.content_type or "audio/wav",
            language_code=language_code,
            previous_text=prev_text,
        )
        return result
    except GnaniConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GnaniAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/tts")
async def synthesize_tts(req: TTSRequest):
    gnani: GnaniClient = app.state.gnani_client
    try:
        audio_bytes = await gnani.synthesize_tts_bytes(
            req.text,
            language=req.language or "en-IN",
            voice=req.voice,
            container="wav",
            sample_rate=24000,
        )
        return Response(content=audio_bytes, media_type="audio/wav")
    except GnaniConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GnaniAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/tts/stream")
async def stream_tts(req: TTSRequest):
    gnani: GnaniClient = app.state.gnani_client
    try:
        async def _iter():
            async for chunk in gnani.stream_tts_sse(
                req.text,
                language=req.language or "en-IN",
                voice=req.voice,
                container="wav",
                sample_rate=24000,
            ):
                yield chunk

        return StreamingResponse(_iter(), media_type="audio/wav")
    except GnaniConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GnaniAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.websocket("/ws/stt/{session_id}")
async def ws_stt_relay(websocket: WebSocket, session_id: str) -> None:
    """
    Bidirectional WebSocket relay between the phone browser and Gnani Prisma v3.0
    (wss://api.vachana.ai/stt/v3/stream). Keeps GNANI_API_KEY strictly on the server.
    """
    await websocket.accept()
    gnani: GnaniClient = app.state.gnani_client
    engine: ClaimEngine = app.state.claim_engine

    sample_rate = int(websocket.query_params.get("sample_rate", "16000"))
    lang_hint = websocket.query_params.get("language_code") or None

    claim = engine.get_or_create(session_id)
    previous_text = " ".join(m["content"] for m in claim.history[-3:]) if claim.history else ""

    try:
        upstream = await gnani.open_stt_stream(
            sample_rate=sample_rate,
            language_code=lang_hint,
            previous_text=previous_text,
        )
    except GnaniConfigError as exc:
        await websocket.send_json({"type": "error", "code": 503, "message": str(exc)})
        await websocket.close(code=1011)
        return
    except Exception as exc:
        await websocket.send_json(
            {"type": "error", "code": 502, "message": f"Failed to connect to Gnani Prisma v3.0: {exc}"}
        )
        await websocket.close(code=1011)
        return

    async def client_to_gnani() -> None:
        try:
            while True:
                msg = await websocket.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    await upstream.send(msg["bytes"])
                elif msg.get("text") is not None:
                    await upstream.send(msg["text"])
        except WebSocketDisconnect:
            pass
        finally:
            try:
                await upstream.close()
            except Exception:
                pass

    async def gnani_to_client() -> None:
        try:
            async for raw in upstream:
                if isinstance(raw, bytes):
                    await websocket.send_bytes(raw)
                else:
                    try:
                        payload = json.loads(raw)
                    except json.JSONDecodeError:
                        payload = {"type": "raw", "data": raw}
                    await websocket.send_json(payload)
        except websockets.ConnectionClosed:
            pass

    async with upstream:
        t1 = asyncio.create_task(client_to_gnani())
        t2 = asyncio.create_task(gnani_to_client())
        done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in done:
            exc = task.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                try:
                    await websocket.send_json({"type": "error", "message": str(exc)})
                except Exception:
                    pass
