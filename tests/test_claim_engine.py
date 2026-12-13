import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.claim_engine import ClaimEngine, detect_injury_signal, sanitize_no_promises
from app.config import get_settings
from app.emergency_numbers import resolve_state_emergency
from app.main import app
from app.policy_store import PolicyStore


class FakeGnaniClient:
    """Stubs GnaniClient.chat_completion for offline deterministic claim-flow tests."""

    def __init__(self, responses: list[dict]) -> None:
        self.responses = list(responses)

    async def chat_completion(self, messages, *, temperature=0.1, max_tokens=700) -> str:
        payload = self.responses.pop(0)
        return json.dumps(payload)


def test_injury_signal_distinguishes_positive_and_negation():
    assert detect_injury_signal("driver ko chot lagi hai, bleeding ho rahi hai") is True
    assert detect_injury_signal("my passenger is hurt") is True
    assert detect_injury_signal("no one is hurt, sab safe hai") is False
    assert detect_injury_signal("koi hurt nahi hai") is False
    assert detect_injury_signal("bike ka mudguard toot gaya") is None


def test_no_promises_guardrail():
    sanitized = sanitize_no_promises("Don't worry, your claim will be approved for ₹25000.")
    assert "approved" not in sanitized.lower()
    assert "claims team" in sanitized.lower()


def test_injury_first_pauses_claim_immediately(tmp_path: Path):
    settings = get_settings()
    store = PolicyStore(settings.policies_path)
    engine = ClaimEngine(FakeGnaniClient([]), store, tmp_path)

    res = asyncio.run(engine.process_turn("s1", "peeche se car ne maara aur dost ko chot lagi hai", stt_language="hi-IN,en-IN"))
    assert res["claim"]["status"] == "paused_injury"
    assert res["claim"]["anyone_hurt"] is True
    assert res["claim"]["detected_language"] == "hi-IN"
    assert "112" in res["reply_text"]
    assert "108" in res["reply_text"]

    # Attempting to give vehicle number while paused keeps claim paused
    res2 = asyncio.run(engine.process_turn("s1", "KA 05 MX 4321"))
    assert res2["claim"]["status"] == "paused_injury"
    assert "112" in res2["reply_text"]

    # Confirming everyone is safe resumes intake
    res3 = asyncio.run(engine.process_turn("s1", "Everyone is safe now, resume claim"))
    assert res3["claim"]["status"] == "collecting"
    assert res3["claim"]["anyone_hurt"] is False


def test_full_claim_readback_voice_correction_and_submit(tmp_path: Path):
    settings = get_settings()
    store = PolicyStore(settings.policies_path)
    fake_gnani = FakeGnaniClient(
        [
            {
                "intent": "update",
                "detected_language": "hi-IN",
                "updates": {
                    "policy_number": "POL-2026-1002",
                    "vehicle_number": "KA 05 MX 4321",
                    "date_and_time": "2026-12-12 9:40",
                    "location": "Silk Board signal",
                    "damaged_parts": ["mudguard"],
                    "third_party_involved": True,
                    "third_party_details": "Car hit from behind",
                    "anyone_hurt": False,
                },
                "reply_text": "Reading back your claim.",
            },
            {
                "intent": "correction",
                "detected_language": "hi-IN",
                "updates": {},
                "reply_text": "Updated vehicle number.",
            },
            {
                "intent": "confirm",
                "detected_language": "hi-IN",
                "updates": {},
                "reply_text": "Confirmed.",
            },
        ]
    )
    engine = ClaimEngine(fake_gnani, store, tmp_path)

    # Turn 1: complete details spoken in Hinglish code-mix -> enters readback_pending
    r1 = asyncio.run(
        engine.process_turn(
            "s2",
            "Policy POL 2026 1002, vehicle KA 05 MX 4321, Silk Board signal pe peeche se car ne maara, "
            "bike ka mudguard toot gaya around 9:40, no one is hurt",
        )
    )
    assert r1["claim"]["status"] == "readback_pending"
    assert r1["claim"]["vehicle_number"] == "KA 05 MX 4321"
    assert "K A, 0 5, M X, 4 3 2 1" in r1["reply_text"]

    # Turn 2: voice correction ("nahi, MX nahi, MK") -> updates to KA 05 MK 4321 and verifies synthetic pair!
    r2 = asyncio.run(engine.process_turn("s2", "nahi, MX nahi, MK"))
    assert r2["claim"]["status"] == "readback_pending"
    assert r2["claim"]["vehicle_number"] == "KA 05 MK 4321"
    assert r2["claim"]["policy_verification"]["verified"] is True
    assert r2["claim"]["policy_verification"]["match_type"] == "exact_pair"

    # Turn 3: voice confirmation -> submitted and JSON file saved
    r3 = asyncio.run(engine.process_turn("s2", "haan bilkul sahi hai, submit karo"))
    assert r3["claim"]["status"] == "submitted"
    saved_files = list(tmp_path.glob("CLM-2026-*.json"))
    assert len(saved_files) == 1


def test_fastapi_endpoints_smoke():
    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "HOLD TO TALK" in r_home.text
        assert "tel:108" in r_home.text
        assert '<option value="hi-IN,en-IN">Hindi</option>' in r_home.text
        assert '<option value="kn-IN,en-IN">Kannada</option>' in r_home.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["models"]["stt"] == "prisma-v3.0"
        assert h["models"]["llm"] == "evon-v3.5"
        assert h["models"]["tts"] == "timbre-v3.0"
        assert h["synthetic_policies_count"] >= 10

        r_pol = client.get("/api/policies")
        assert r_pol.status_code == 200
        assert len(r_pol.json()["policies"]) >= 11

        r_em = client.get("/api/emergency-numbers")
        assert r_em.status_code == 200
        states = {s["state_code"]: s for s in r_em.json()["states"]}
        assert states["OD"]["ambulance_number"] == "108"
        assert states["DL"]["ambulance_number"] == "102"


def test_state_emergency_resolution(tmp_path: Path):
    od = resolve_state_emergency(utterance="Bhubaneswar NH-16 par accident hua")
    assert od["state_name"] == "Odisha"
    assert od["ambulance_number"] == "108"
    assert od["on_highway"] is True

    dl = resolve_state_emergency(vehicle_number="DL 01 QA 7788")
    assert dl["state_name"] == "Delhi"
    assert dl["ambulance_number"] == "102"

    settings = get_settings()
    store = PolicyStore(settings.policies_path)
    engine = ClaimEngine(FakeGnaniClient([]), store, tmp_path)
    res = asyncio.run(engine.process_turn("od-1", "Cuttack mein dost ko chot lagi hai"))
    assert res["claim"]["status"] == "paused_injury"
    assert res["claim"]["emergency_info"]["state_name"] == "Odisha"
    assert "Odisha" in res["reply_text"]
    assert "108" in res["reply_text"]
