import array
import asyncio
import io
import json
import math
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from app.adaptation import (
    adapt_and_prune_wav,
    adapt_stt_transcript,
    evaluate_id_trust,
    evaluate_safety_risk,
    prune_noisy_utterance,
)
from app.claim_engine import ClaimEngine
from app.claim_graph import ClaimGraph, GraphEdge
from app.config import get_settings
from app.main import app
from app.policy_store import PolicyStore


class StubLLM:
    def __init__(self, payloads: list[dict]) -> None:
        self.payloads = list(payloads)

    async def chat_completion(self, messages, *, temperature=0.1, max_tokens=900) -> str:
        return json.dumps(self.payloads.pop(0))


def _make_test_wav(silence_ms: int = 400, speech_amp: int = 2500, sr: int = 16000) -> bytes:
    n_sil = int(sr * silence_ms / 1000)
    n_sp = int(sr * 0.4)
    samples = [0] * n_sil + [
        int(speech_amp * math.sin(2 * math.pi * 440 * i / sr)) for i in range(n_sp)
    ] + [0] * n_sil
    arr = array.array("h", samples)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


def test_upfront_noise_and_audio_pruning_adaptation():
    cleaned, ops = prune_noisy_utterance("[noise] uhh car car ne mud guard tod diya hmm")
    assert "[noise]" not in cleaned
    assert "car car" not in cleaned
    assert "stripped_noise_tags" in ops
    assert "pruned_fillers" in ops
    assert "pruned_stutter_duplicates" in ops

    adapted, rules = adapt_stt_transcript(cleaned)
    assert "mudguard" in adapted
    assert "compound_mudguard" in rules

    wav = _make_test_wav(silence_ms=500, speech_amp=2500)
    out_wav, metrics = adapt_and_prune_wav(wav)
    assert metrics["adapted"] is True
    assert metrics["pruned_silence_frames"] > 0
    assert metrics["gain_applied"] > 1.0
    assert len(out_wav) < len(wav)


def test_asymmetric_safety_and_id_trust_adaptation():
    step_up = evaluate_safety_risk("serious crash hua hai, chakkar aa raha hai", snr_db=6.0)
    assert step_up["tier"] == "SAFETY_STEP_UP"
    assert step_up["score"] >= 0.3
    assert len(step_up["reasons"]) >= 2

    hard = evaluate_safety_risk("passenger bleeding ho rahi hai")
    assert hard["tier"] == "HARD_PAUSE_112"

    safe = evaluate_safety_risk("no one is hurt, sab safe hai")
    assert safe["tier"] == "SAFE"

    trust = evaluate_id_trust({"verified": False, "suggestions": [{"vehicle_number": "KA 05 MK 4321", "score": 0.9}]})
    assert trust["tier"] == "STEP_UP_CONFIRM"
    assert len(trust["suggestions"]) == 1


def test_claim_graph_grounding_pruning_and_persistence(tmp_path: Path):
    g = ClaimGraph("sess-1", "CLM-TEST-1", tmp_path)
    u1 = g.record_utterance("Vehicle KA 05 MX 4321", language="en-IN", snr_db=14.2)
    g.record_field_extraction(u1, "vehicle_number", "KA 05 MX 4321", method="deterministic", confidence=0.98)
    # Weak spurious edge should be pruned
    g.add_edge(GraphEdge(source=u1, target="field:vehicle_number", relation="SPURIOUS", confidence=0.2, method="noise"))

    u2 = g.record_utterance("nahi MX nahi MK", language="hi-IN")
    g.record_field_extraction(u2, "vehicle_number", "KA 05 MK 4321", method="deterministic", confidence=0.98)

    stats = g.prune()
    assert stats["verified_clean"] is True
    assert stats["pruned_weak_edges"] == 1
    assert stats["pruned_stale_nodes"] >= 1
    # Only the updated EXTRACTED edge to u2 remains
    extracted_edges = [e for e in g.edges if e.target == "field:vehicle_number" and e.relation == "EXTRACTED"]
    assert len(extracted_edges) == 1
    assert extracted_edges[0].source == u2

    persisted = g.persist("collecting")
    assert persisted is not None and persisted.exists()
    g.delete_persisted()
    assert not persisted.exists()


def test_engine_populates_graph_and_api_graph_endpoint(tmp_path: Path):
    settings = get_settings()
    store = PolicyStore(settings.policies_path)
    llm = StubLLM(
        [
            {
                "intent": "update",
                "detected_language": "en-IN",
                "updates": {
                    "location": "Bhubaneswar signal",
                    "damaged_parts": ["mudguard"],
                    "third_party_involved": False,
                    "anyone_hurt": False,
                },
                "reply_text": "Got it.",
            }
        ]
    )
    engine = ClaimEngine(llm, store, tmp_path)
    res = asyncio.run(engine.process_turn("g1", "[noise] uhh POL 2026 8080 OD 02 SY 1080 Bhubaneswar mud guard"))
    assert res["claim"]["adaptation_report"]["graph_prune"]["verified_clean"] is True
    assert res["claim"]["adaptation_report"]["id_trust"]["tier"] == "VERIFIED_EXACT"
    assert (tmp_path / "graphs" / f"{res['claim']['claim_id']}.graph.json").exists()

    with TestClient(app) as client:
        assert client.get("/api/graph/g1").status_code == 401
        otp = client.post("/api/auth/request-otp", json={"phone": "9000000033"}).json()["demo_otp"]
        client.post("/api/auth/verify-otp", json={"phone": "9000000033", "otp": otp})
        rg = client.get("/api/graph/g1")
        assert rg.status_code == 200
        assert rg.json()["graph"]["node_count"] >= 1
