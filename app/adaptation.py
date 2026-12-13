"""Domain shift adaptation, upfront noise/silence pruning, and asymmetric task calibration."""

from __future__ import annotations

import array
import io
import math
import re
import wave
from typing import Any, Optional

from app.normalizer import extract_policy_number, extract_vehicle_number

NOISE_TAGS_RE = re.compile(r"\[(?:noise|silence|inaudible|music|traffic|unintelligible)\]|<unk>", re.I)
FILLER_WORDS_RE = re.compile(r"\b(uh+|um+|er+|hmm+|ah+)\b", re.I)
CONSECUTIVE_DUP_RE = re.compile(r"\b(\w+)(?:\s+\1\b)+", re.I)

DISTRESS_HIGH_RE = re.compile(
    r"\b(bleeding|blood|unconscious|behosh|fracture|hospital|ambulance|khoon|chot|ghayal|zakhmi|hurt|injured|injury)\b",
    re.I,
)
DISTRESS_AMBIGUOUS_RE = re.compile(
    r"\b(serious|badly|chakkar|dizzy|pain|dard|fell\s+down|gir\s+gaya|gir\s+gayi|critical|emergency)\b",
    re.I,
)
INJURY_CLEAR_RE = re.compile(
    r"\b(no\s+one\s+(?:is\s+)?hurt|nobody\s+(?:is\s+)?hurt|no\s+injury|no\s+injuries|"
    r"not\s+hurt|nobody\s+injured|everyone\s+(?:is\s+)?safe|all\s+safe|"
    r"koi\s+(?:hurt|ghayal|zakhmi)\s+nahi|kisi\s+ko\s+(?:chot|kuch)\s+nahi|"
    r"chot\s+nahi|hurt\s+nahi|sab\s+theek|sab\s+safe)\b",
    re.I,
)


def prune_noisy_utterance(text: str) -> tuple[str, list[str]]:
    """Upfront pruning of roadside STT noise markers, fillers, and consecutive stutters."""
    if not text:
        return "", []
    actions: list[str] = []
    cleaned = NOISE_TAGS_RE.sub(" ", text)
    if cleaned != text:
        actions.append("stripped_noise_tags")

    no_fillers = FILLER_WORDS_RE.sub(" ", cleaned)
    if no_fillers != cleaned:
        actions.append("pruned_fillers")
    cleaned = no_fillers

    deduped = CONSECUTIVE_DUP_RE.sub(r"\1", cleaned)
    if deduped != cleaned:
        actions.append("pruned_stutter_duplicates")
    cleaned = re.sub(r"\s+", " ", deduped).strip()
    return cleaned, actions


def adapt_stt_transcript(text: str) -> tuple[str, list[str]]:
    """Domain-shift lexical normalization for noisy roadside Indian motor speech."""
    if not text:
        return "", []
    rules: list[str] = []
    adapted = text
    replacements = [
        (r"\bmud\s+guard\b", "mudguard", "compound_mudguard"),
        (r"\bhead\s+light\b", "headlight", "compound_headlight"),
        (r"\btail\s+light\b", "taillight", "compound_taillight"),
        (r"\bwind\s+shield\b", "windshield", "compound_windshield"),
        (r"\bside\s+mirror\b", "side mirror", "compound_side_mirror"),
        (r"\bpeeche\s+se\b", "peeche se", "hinglish_rear_impact"),
    ]
    for pat, rep, tag in replacements:
        new_val = re.sub(pat, rep, adapted, flags=re.I)
        if new_val != adapted:
            adapted = new_val
            rules.append(tag)
    return adapted, rules


def adapt_and_prune_wav(wav_bytes: bytes) -> tuple[bytes, dict[str, Any]]:
    """
    Acoustic domain adaptation & upfront silence/noise-floor pruning on WAV clips:
    - Estimates RMS & SNR (dB) between speech peaks and noise floor
    - Trims dead leading/trailing silence frames
    - Removes DC offset and normalizes low-volume roadside speech via gentle AGC
    Returns (adapted_wav_bytes, metrics).
    """
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            pcm_raw = wf.readframes(wf.getnframes())
    except Exception:
        return wav_bytes, {"adapted": False, "reason": "non_wav_passthrough"}

    if sampwidth != 2 or nchannels != 1 or len(pcm_raw) < 640:
        return wav_bytes, {"adapted": False, "reason": "unsupported_pcm_shape"}

    samples = array.array("h")
    samples.frombytes(pcm_raw)
    total_samples = len(samples)
    if total_samples == 0:
        return wav_bytes, {"adapted": False, "reason": "empty_audio"}

    # 1. Remove DC offset
    mean_dc = sum(samples) / total_samples
    centered = [s - mean_dc for s in samples]

    # 2. Compute 20ms frame RMS values to estimate noise floor vs speech energy & prune dead silence
    frame_len = max(1, int(framerate * 0.02))
    frame_rms: list[float] = []
    for i in range(0, total_samples, frame_len):
        chunk = centered[i : i + frame_len]
        rms = math.sqrt(sum(x * x for x in chunk) / len(chunk))
        frame_rms.append(rms)

    sorted_rms = sorted(frame_rms)
    noise_floor = max(1.0, sorted_rms[max(0, int(len(sorted_rms) * 0.15))])
    speech_peak = max(1.0, sorted_rms[min(len(sorted_rms) - 1, int(len(sorted_rms) * 0.95))])
    snr_db = round(20.0 * math.log10(speech_peak / noise_floor), 1)

    # Prune leading & trailing silent/noise-floor frames (keep 200ms padding)
    gate = max(120.0, noise_floor * 1.6)
    active_indices = [idx for idx, r in enumerate(frame_rms) if r > gate]
    pruned_frames = 0
    if active_indices:
        pad = 10  # 10 * 20ms = 200ms
        start_f = max(0, active_indices[0] - pad)
        end_f = min(len(frame_rms), active_indices[-1] + pad + 1)
        pruned_frames = start_f + (len(frame_rms) - end_f)
        start_s = start_f * frame_len
        end_s = min(total_samples, end_f * frame_len)
        centered = centered[start_s:end_s]

    if not centered:
        return wav_bytes, {"adapted": False, "snr_db": snr_db, "pruned_frames": pruned_frames}

    # 3. Gentle AGC peak normalization (target ~70% full scale if audio is quiet, cap gain at 4x)
    peak = max(abs(x) for x in centered) or 1.0
    target_peak = 23000.0
    gain = 1.0
    if peak < 14000.0:
        gain = min(4.0, target_peak / peak)

    out_arr = array.array("h", (max(-32768, min(32767, int(round(x * gain)))) for x in centered))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf_out:
        wf_out.setnchannels(1)
        wf_out.setsampwidth(2)
        wf_out.setframerate(framerate)
        wf_out.writeframes(out_arr.tobytes())

    return buf.getvalue(), {
        "adapted": True,
        "snr_db": snr_db,
        "gain_applied": round(gain, 2),
        "pruned_silence_frames": pruned_frames,
        "frames_total": len(frame_rms),
    }


def evaluate_safety_risk(
    utterance: str,
    *,
    llm_anyone_hurt: Optional[bool] = None,
    snr_db: Optional[float] = None,
) -> dict[str, Any]:
    """
    Asymmetric-cost safety calibration:
    Prioritizes high recall on injuries/distress so emergency 112/state ambulance
    is never missed under roadside noise.
    """
    reasons: list[str] = []
    score = 0.0

    if INJURY_CLEAR_RE.search(utterance or ""):
        return {
            "tier": "SAFE",
            "score": 0.0,
            "reasons": ["Caller explicitly confirmed no one is hurt."],
        }

    if DISTRESS_HIGH_RE.search(utterance or ""):
        score += 0.85
        reasons.append("Explicit injury/medical keyword detected in speech.")

    if llm_anyone_hurt is True:
        score = max(score, 0.85)
        reasons.append("Evon v3.5 extracted anyone_hurt=true.")

    if DISTRESS_AMBIGUOUS_RE.search(utterance or ""):
        score += 0.4
        reasons.append("Ambiguous distress/severity cue detected (asymmetric safety step-up).")

    if snr_db is not None and snr_db < 8.0 and score > 0:
        score = min(1.0, score + 0.15)
        reasons.append(f"Low acoustic SNR ({snr_db} dB) increases safety caution.")

    score = round(min(1.0, score), 2)
    if score >= 0.6:
        tier = "HARD_PAUSE_112"
    elif score >= 0.3:
        tier = "SAFETY_STEP_UP"
    else:
        tier = "SAFE"

    if not reasons:
        reasons.append("No injury or distress indicators detected.")
    return {"tier": tier, "score": score, "reasons": reasons}


def evaluate_id_trust(verification: dict[str, Any]) -> dict[str, Any]:
    """
    Asymmetric-cost ID trust calibration ('A wrong policy or vehicle number costs double'):
    Produces transparent tier + reasons + suggested correction options.
    """
    if verification.get("verified") and verification.get("match_type") == "exact_pair":
        return {
            "tier": "VERIFIED_EXACT",
            "reasons": ["Policy number and vehicle registration match synthetic registry pair."],
            "suggestions": [],
        }
    if verification.get("mismatch"):
        return {
            "tier": "STEP_UP_CONFIRM",
            "reasons": [
                "Policy number and vehicle number point to different records; explicit voice confirmation required."
            ],
            "suggestions": [],
        }
    suggestions = verification.get("suggestions") or []
    if suggestions:
        return {
            "tier": "STEP_UP_CONFIRM",
            "reasons": [
                "Near-match found in synthetic registry (possible noisy character confusion); read-back verification required."
            ],
            "suggestions": suggestions,
        }
    if verification.get("verified"):
        return {
            "tier": "READBACK_REQUIRED",
            "reasons": [f"Partial match ({verification.get('match_type')}); confirm remaining ID by voice."],
            "suggestions": [],
        }
    return {
        "tier": "READBACK_REQUIRED",
        "reasons": ["IDs not yet matched in synthetic registry; character-by-character voice read-back required."],
        "suggestions": [],
    }
