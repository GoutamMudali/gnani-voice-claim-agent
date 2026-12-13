import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.main import app
from app.rate_limiter import RateLimitRule, SlidingWindowRateLimiter


def test_sliding_window_rate_limiter_enforces_and_resets():
    limiter = SlidingWindowRateLimiter()
    rule = RateLimitRule(max_requests=2, window_seconds=10)

    r1 = limiter.check("k1", rule, now=100.0)
    r2 = limiter.check("k1", rule, now=102.0)
    r3 = limiter.check("k1", rule, now=103.0)
    assert r1.allowed is True and r1.remaining == 1
    assert r2.allowed is True and r2.remaining == 0
    assert r3.allowed is False and r3.retry_after >= 7

    # After window slides past 100.0 + 10.0
    r4 = limiter.check("k1", rule, now=110.5)
    assert r4.allowed is True


def test_protected_routes_require_otp_auth():
    with TestClient(app) as client:
        assert client.get("/api/session/s-unauth").status_code == 401
        assert client.post("/api/turn", json={"session_id": "s-unauth", "transcript": "hi"}).status_code == 401
        assert client.post("/api/tts", json={"text": "hello"}).status_code == 401

        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/stt/s-unauth"):
                pass


def test_otp_login_wrong_otp_and_rate_limit():
    with TestClient(app) as client:
        # 1) Request OTP for synthetic phone 1
        r_req = client.post("/api/auth/request-otp", json={"phone": "9000000011"})
        assert r_req.status_code == 200
        otp = r_req.json()["demo_otp"]
        assert len(otp) == 6

        # 2) Wrong OTP rejected with 401
        r_bad = client.post("/api/auth/verify-otp", json={"phone": "9000000011", "otp": "000000"})
        assert r_bad.status_code == 401

        # 3) Correct OTP sets HttpOnly cookie & unlocks protected endpoints
        r_ok = client.post("/api/auth/verify-otp", json={"phone": "9000000011", "otp": otp})
        assert r_ok.status_code == 200
        assert r_ok.json()["authenticated"] is True

        r_me = client.get("/api/auth/me")
        assert r_me.status_code == 200
        assert r_me.json()["authenticated"] is True

        r_sess = client.get("/api/session/demo-s1")
        assert r_sess.status_code == 200
        assert r_sess.json()["claim"]["status"] == "collecting"

        # 4) Logout revokes access
        assert client.post("/api/auth/logout").status_code == 200
        assert client.get("/api/session/demo-s1").status_code == 401

        # 5) Rate limit on OTP requests (per phone max 3 in 10 mins)
        assert client.post("/api/auth/request-otp", json={"phone": "9000000022"}).status_code == 200
        assert client.post("/api/auth/request-otp", json={"phone": "9000000022"}).status_code == 200
        assert client.post("/api/auth/request-otp", json={"phone": "9000000022"}).status_code == 200
        r_limited = client.post("/api/auth/request-otp", json={"phone": "9000000022"})
        assert r_limited.status_code == 429
        assert "Retry-After" in r_limited.headers
