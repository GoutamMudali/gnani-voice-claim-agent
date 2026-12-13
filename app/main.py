"""FastAPI backend relaying Gnani AI Vachana APIs (Prisma v3.0, Evon v3.5, Timbre v3.0) for phone browser PTT."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import websockets

from app.adaptation import adapt_and_prune_wav
from app.auth import OTPAuthManager, normalize_phone
from app.claim_engine import ClaimEngine
from app.config import BASE_DIR, Settings, get_settings
from app.emergency_numbers import STATE_EMERGENCY_MAP
from app.gnani_client import GnaniAPIError, GnaniClient, GnaniConfigError
from app.policy_store import PolicyStore
from app.rate_limiter import RateLimitRule, SlidingWindowRateLimiter, get_client_ip

STATIC_DIR = BASE_DIR / "static"
AUTH_COOKIE_NAME = "claim_auth"

GENERAL_API_RULE = RateLimitRule(max_requests=120, window_seconds=60)
OTP_REQUEST_IP_RULE = RateLimitRule(max_requests=5, window_seconds=600)
OTP_REQUEST_PHONE_RULE = RateLimitRule(max_requests=3, window_seconds=600)
OTP_VERIFY_IP_RULE = RateLimitRule(max_requests=10, window_seconds=600)
VOICE_API_RULE = RateLimitRule(max_requests=30, window_seconds=60)
WS_STT_RULE = RateLimitRule(max_requests=15, window_seconds=60)


class OTPRequestBody(BaseModel):
    phone: str


class OTPVerifyBody(BaseModel):
    phone: str
    otp: str


class TurnRequest(BaseModel):
    session_id: str
    transcript: str
    language_code: Optional[str] = None
    state_code: Optional[str] = None
    snr_db: Optional[float] = None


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
    auth_manager = OTPAuthManager(
        settings.auth_secret,
        demo_mode=settings.otp_demo_mode,
    )
    rate_limiter = SlidingWindowRateLimiter()

    app.state.settings = settings
    app.state.policy_store = policy_store
    app.state.gnani_client = gnani_client
    app.state.claim_engine = claim_engine
    app.state.auth_manager = auth_manager
    app.state.rate_limiter = rate_limiter
    yield


app = FastAPI(
    title="Gnani AI Voice Motor Claim Intake",
    description="Roadside push-to-talk motor insurance claim agent powered exclusively by Gnani AI APIs.",
    lifespan=lifespan,
)


def _extract_token_from_headers_or_cookies(
    cookie_val: Optional[str],
    auth_header: Optional[str],
) -> Optional[str]:
    if auth_header and auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return cookie_val


def _enforce_rate_limit(
    request: Request,
    bucket: str,
    rule: RateLimitRule,
    subject: Optional[str] = None,
) -> None:
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    key_id = subject or get_client_ip(request)
    res = limiter.check(f"{bucket}:{key_id}", rule)
    if not res.allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Try again in {res.retry_after}s.",
            headers={
                "Retry-After": str(res.retry_after),
                "X-RateLimit-Limit": str(res.limit),
                "X-RateLimit-Remaining": "0",
            },
        )


def require_auth(request: Request) -> dict:
    auth_mgr: OTPAuthManager = request.app.state.auth_manager
    token = _extract_token_from_headers_or_cookies(
        request.cookies.get(AUTH_COOKIE_NAME),
        request.headers.get("authorization"),
    )
    user = auth_mgr.verify_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="OTP authentication required.")
    return user


def _scoped_session_id(user: dict, session_id: str) -> str:
    return f"{user['sub']}::{session_id}"


@app.middleware("http")
async def global_rate_limit_middleware(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
        ip = get_client_ip(request)
        res = limiter.check(f"api:{ip}", GENERAL_API_RULE)
        if not res.allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": f"Too many requests. Retry in {res.retry_after}s."},
                headers={
                    "Retry-After": str(res.retry_after),
                    "X-RateLimit-Limit": str(res.limit),
                    "X-RateLimit-Remaining": "0",
                },
            )
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(res.limit)
        response.headers["X-RateLimit-Remaining"] = str(res.remaining)
        return response
    return await call_next(request)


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
        "auth": "otp",
        "rate_limiting": True,
    }


@app.get("/api/auth/me")
async def auth_me(request: Request) -> dict:
    auth_mgr: OTPAuthManager = app.state.auth_manager
    token = _extract_token_from_headers_or_cookies(
        request.cookies.get(AUTH_COOKIE_NAME),
        request.headers.get("authorization"),
    )
    user = auth_mgr.verify_token(token)
    if not user:
        return {"authenticated": False, "demo_mode": auth_mgr.demo_mode}
    return {
        "authenticated": True,
        "phone_masked": user.get("masked"),
        "demo_mode": auth_mgr.demo_mode,
    }


@app.post("/api/auth/request-otp")
async def request_otp(body: OTPRequestBody, request: Request) -> dict:
    _enforce_rate_limit(request, "otp_req_ip", OTP_REQUEST_IP_RULE)
    try:
        norm_phone = normalize_phone(body.phone)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _enforce_rate_limit(request, "otp_req_phone", OTP_REQUEST_PHONE_RULE, subject=norm_phone)

    auth_mgr: OTPAuthManager = app.state.auth_manager
    return auth_mgr.request_otp(norm_phone)


@app.post("/api/auth/verify-otp")
async def verify_otp(body: OTPVerifyBody, request: Request) -> JSONResponse:
    _enforce_rate_limit(request, "otp_verify_ip", OTP_VERIFY_IP_RULE)
    auth_mgr: OTPAuthManager = app.state.auth_manager
    try:
        result = auth_mgr.verify_otp(body.phone, body.otp)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    is_https = (
        request.headers.get("x-forwarded-proto", "").lower() == "https"
        or request.url.scheme == "https"
    )
    resp = JSONResponse(
        content={
            "ok": True,
            "authenticated": True,
            "phone_masked": result["phone_masked"],
            "expires_in_seconds": result["expires_in_seconds"],
        }
    )
    resp.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=result["token"],
        max_age=result["expires_in_seconds"],
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
    )
    return resp


@app.post("/api/auth/logout")
async def logout() -> JSONResponse:
    resp = JSONResponse(content={"ok": True, "authenticated": False})
    resp.delete_cookie(key=AUTH_COOKIE_NAME, path="/")
    return resp


@app.get("/api/policies")
async def list_synthetic_policies() -> dict:
    store: PolicyStore = app.state.policy_store
    return {
        "notice": "Synthetic policies and vehicles only.",
        "policies": [r.__dict__ for r in store.records],
    }


@app.get("/api/emergency-numbers")
async def list_emergency_numbers() -> dict:
    seen: set[str] = set()
    states: list[dict] = []
    for info in STATE_EMERGENCY_MAP.values():
        if info.state_name in seen:
            continue
        seen.add(info.state_name)
        states.append(
            {
                "state_code": info.state_code,
                "state_name": info.state_name,
                "ambulance_number": info.ambulance_number,
                "service_label": info.service_label,
                "national_emergency": info.national_emergency,
                "highway_helpline": info.highway_helpline,
            }
        )
    states.sort(key=lambda s: s["state_name"])
    return {"states": states}


@app.get("/api/session/{session_id}")
async def get_session(session_id: str, user: dict = Depends(require_auth)) -> dict:
    engine: ClaimEngine = app.state.claim_engine
    claim = engine.get_or_create(_scoped_session_id(user, session_id))
    return {"claim": claim.to_dict()}


@app.get("/api/graph/{session_id}")
async def get_claim_graph(session_id: str, user: dict = Depends(require_auth)) -> dict:
    engine: ClaimEngine = app.state.claim_engine
    graph = engine.get_graph(_scoped_session_id(user, session_id))
    return {"graph": graph.to_dict()}


@app.post("/api/session/reset")
async def reset_session(req: ResetRequest, user: dict = Depends(require_auth)) -> dict:
    engine: ClaimEngine = app.state.claim_engine
    claim = engine.reset_session(_scoped_session_id(user, req.session_id))
    return {"claim": claim.to_dict()}


@app.post("/api/turn")
async def process_turn(req: TurnRequest, request: Request, user: dict = Depends(require_auth)):
    _enforce_rate_limit(request, "voice_turn", VOICE_API_RULE, subject=user["sub"])
    engine: ClaimEngine = app.state.claim_engine
    try:
        result = await engine.process_turn(
            _scoped_session_id(user, req.session_id),
            req.transcript,
            stt_language=req.language_code,
            state_code=req.state_code,
            snr_db=req.snr_db,
        )
        return result
    except GnaniConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GnaniAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/stt/rest")
async def stt_rest(
    request: Request,
    audio_file: UploadFile = File(...),
    language_code: Optional[str] = Form(default=None),
    session_id: Optional[str] = Form(default=None),
    user: dict = Depends(require_auth),
):
    _enforce_rate_limit(request, "voice_stt", VOICE_API_RULE, subject=user["sub"])
    gnani: GnaniClient = app.state.gnani_client
    engine: ClaimEngine = app.state.claim_engine
    prev_text = ""
    if session_id:
        claim = engine.get_or_create(_scoped_session_id(user, session_id))
        if claim.history:
            prev_text = " ".join(m["content"] for m in claim.history[-3:])
    try:
        raw = await audio_file.read()
        adapted_raw, audio_adapt = adapt_and_prune_wav(raw)
        result = await gnani.transcribe_rest(
            adapted_raw,
            filename=audio_file.filename or "clip.wav",
            content_type=audio_file.content_type or "audio/wav",
            language_code=language_code,
            previous_text=prev_text,
        )
        result["audio_adaptation"] = audio_adapt
        return result
    except GnaniConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GnaniAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/tts")
async def synthesize_tts(req: TTSRequest, request: Request, user: dict = Depends(require_auth)):
    _enforce_rate_limit(request, "voice_tts", VOICE_API_RULE, subject=user["sub"])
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
async def stream_tts(req: TTSRequest, request: Request, user: dict = Depends(require_auth)):
    _enforce_rate_limit(request, "voice_tts", VOICE_API_RULE, subject=user["sub"])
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
    (wss://api.vachana.ai/stt/v3/stream). Protected by OTP session + rate limit.
    """
    auth_mgr: OTPAuthManager = websocket.app.state.auth_manager
    limiter: SlidingWindowRateLimiter = websocket.app.state.rate_limiter
    token = _extract_token_from_headers_or_cookies(
        websocket.cookies.get(AUTH_COOKIE_NAME),
        websocket.headers.get("authorization"),
    )
    user = auth_mgr.verify_token(token)
    if not user:
        await websocket.close(code=1008, reason="OTP authentication required")
        return

    client_ip = (
        websocket.headers.get("cf-connecting-ip")
        or (websocket.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        or (websocket.client.host if websocket.client else "unknown")
    )
    ws_rate = limiter.check(f"ws_stt:{client_ip}", WS_STT_RULE)
    if not ws_rate.allowed:
        await websocket.close(code=1008, reason="Rate limit exceeded")
        return

    await websocket.accept()
    gnani: GnaniClient = websocket.app.state.gnani_client
    engine: ClaimEngine = websocket.app.state.claim_engine

    sample_rate = int(websocket.query_params.get("sample_rate", "16000"))
    lang_hint = websocket.query_params.get("language_code") or None

    claim = engine.get_or_create(_scoped_session_id(user, session_id))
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
