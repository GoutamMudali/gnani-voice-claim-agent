"""Motor insurance voice claim state machine, guardrails, and Gnani Evon v3.5 orchestration."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.adaptation import (
    adapt_stt_transcript,
    evaluate_id_trust,
    evaluate_safety_risk,
    prune_noisy_utterance,
)
from app.claim_graph import ClaimGraph
from app.emergency_numbers import resolve_state_emergency
from app.gnani_client import GnaniClient
from app.normalizer import (
    apply_voice_correction,
    extract_amount_inr,
    extract_policy_number,
    extract_time_hint,
    extract_vehicle_number,
    spell_for_voice_readback,
)
from app.policy_store import PolicyStore

REQUIRED_FIELDS = (
    "policy_number",
    "vehicle_number",
    "date_and_time",
    "location",
    "damaged_parts",
    "third_party_involved",
    "anyone_hurt",
)

# Positive injury indicators (checked alongside negation guards)
INJURY_POSITIVE_RE = re.compile(
    r"\b("
    r"hurt|injured|injury|injuries|bleeding|blood|fracture|broken\s+bone|unconscious|"
    r"hospital|ambulance|pain|wound|head\s+injury|chot|chote|ghayal|khoon|dard|zakhmi|"
    r"lag\s+gayi|lagi\s+hai|fractured"
    r")\b",
    flags=re.IGNORECASE,
)

INJURY_NEGATION_RE = re.compile(
    r"\b("
    r"no\s+one\s+(?:is\s+)?hurt|nobody\s+(?:is\s+)?hurt|no\s+injury|no\s+injuries|"
    r"not\s+hurt|nobody\s+injured|no\s+one\s+injured|everyone\s+(?:is\s+)?safe|"
    r"all\s+safe|koi\s+(?:hurt|ghayal|zakhmi)\s+nahi|kisi\s+ko\s+(?:chot|kuch)\s+nahi|"
    r"chot\s+nahi|hurt\s+nahi|injured\s+nahi|sab\s+theek|sab\s+safe"
    r")\b",
    flags=re.IGNORECASE,
)

CONFIRM_RE = re.compile(
    r"\b("
    r"yes|yep|yeah|correct|confirmed?|submit|proceed|looks\s+good|all\s+good|ok|okay|"
    r"haan|han|ha|sahi\s+hai|bilkul|theek\s+hai|thik\s+hai|kar\s+do|submit\s+karo"
    r")\b",
    flags=re.IGNORECASE,
)

RESUME_SAFETY_RE = re.compile(
    r"\b("
    r"safe|called\s+(?:112|108|102|1033)|(?:112|108|102|1033)\s+called|ambulance\s+called|resume|continue|nobody\s+hurt|"
    r"no\s+one\s+hurt|mistake|false\s+alarm|ab\s+theek|safe\s+hai|continue\s+claim"
    r")\b",
    flags=re.IGNORECASE,
)

FORBIDDEN_PROMISE_RE = re.compile(
    r"\b("
    r"claim\s+(?:is|will\s+be)\s+approved|guaranteed\s+(?:approval|payout|settlement)|"
    r"will\s+definitely\s+pay|we\s+will\s+pay\s+for|you\s+are\s+not\s+at\s+fault|"
    r"other\s+(?:party|driver)\s+is\s+at\s+fault|100%\s+covered|approved\s+for\s+₹?"
    r")\b",
    flags=re.IGNORECASE,
)


def detect_injury_signal(text: str) -> Optional[bool]:
    """
    Return True if injury is reported, False if explicitly denied, or None if not mentioned.
    """
    if not text:
        return None
    if INJURY_NEGATION_RE.search(text):
        return False
    if INJURY_POSITIVE_RE.search(text):
        return True
    return None


def sanitize_no_promises(reply: str) -> str:
    """Ensure the agent never makes promises on approval, amount, or fault."""
    if not reply:
        return reply
    if FORBIDDEN_PROMISE_RE.search(reply):
        return (
            "I have recorded your details for claim intake. "
            "Claim review, settlement amount, and liability assessment are handled by the claims team after submission."
        )
    return reply


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Parse JSON from Evon v3.5 even if wrapped in markdown fences or prose."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {}


@dataclass
class ClaimState:
    session_id: str
    claim_id: str = field(default_factory=lambda: f"CLM-2026-{uuid.uuid4().hex[:6].upper()}")
    status: str = "collecting"  # collecting | readback_pending | paused_injury | submitted
    policy_number: Optional[str] = None
    vehicle_number: Optional[str] = None
    date_and_time: Optional[str] = None
    location: Optional[str] = None
    damaged_parts: list[str] = field(default_factory=list)
    third_party_involved: Optional[bool] = None
    third_party_details: Optional[str] = None
    anyone_hurt: Optional[bool] = None
    injury_details: Optional[str] = None
    estimated_amount: Optional[str] = None
    incident_summary: Optional[str] = None
    detected_language: str = "en-IN"
    state_code: Optional[str] = None
    emergency_info: dict[str, Any] = field(default_factory=resolve_state_emergency)
    policy_verification: dict[str, Any] = field(
        default_factory=lambda: {"verified": False, "match_type": "unmatched", "mismatch": False}
    )
    adaptation_report: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, str]] = field(default_factory=list)
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def missing_fields(self) -> list[str]:
        missing: list[str] = []
        if not self.policy_number:
            missing.append("policy_number")
        if not self.vehicle_number:
            missing.append("vehicle_number")
        if not self.date_and_time:
            missing.append("date_and_time")
        if not self.location:
            missing.append("location")
        if not self.damaged_parts:
            missing.append("damaged_parts")
        if self.third_party_involved is None:
            missing.append("third_party_involved")
        if self.anyone_hurt is None:
            missing.append("anyone_hurt")
        return missing

    def is_complete(self) -> bool:
        return len(self.missing_fields()) == 0 and self.anyone_hurt is False

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "claim_id": self.claim_id,
            "status": self.status,
            "policy_number": self.policy_number,
            "vehicle_number": self.vehicle_number,
            "date_and_time": self.date_and_time,
            "location": self.location,
            "damaged_parts": self.damaged_parts,
            "third_party_involved": self.third_party_involved,
            "third_party_details": self.third_party_details,
            "anyone_hurt": self.anyone_hurt,
            "injury_details": self.injury_details,
            "estimated_amount": self.estimated_amount,
            "incident_summary": self.incident_summary,
            "detected_language": self.detected_language,
            "state_code": self.state_code,
            "emergency_info": self.emergency_info,
            "missing_fields": self.missing_fields(),
            "policy_verification": self.policy_verification,
            "adaptation_report": self.adaptation_report,
            "updated_at": self.updated_at,
        }


SYSTEM_PROMPT = """You are a calm, empathetic roadside motor insurance voice intake assistant for India.
You operate strictly on the Gnani AI platform. Your caller is standing next to a noisy road and speaking (possibly in English, Hindi, Hinglish, Kannada, Tamil, Telugu, Marathi, Bengali, Gujarati, Malayalam, or Punjabi code-mix).

CRITICAL RULES:
1. INJURY COMES FIRST: If anyone is hurt/injured (`anyone_hurt` is true), IMMEDIATELY instruct the caller to call 112 or local ambulance 108 first for emergency help and state that the claim intake is paused until everyone is safe. Do NOT ask for more claim details while paused for injury.
2. NO PROMISES: NEVER promise claim approval, settlement amount, reimbursement, or who is at fault. Only collect and verify intake facts.
3. EXACT IDS & NUMBERS: Extract `policy_number` (e.g., POL-2026-1001) and `vehicle_number` (e.g., KA 05 MX 4321) accurately. Apply voice corrections carefully (e.g., "nahi, MX nahi, MK" updates only the corrected segment).
4. CONCISE VOICE REPLIES: Keep `reply_text` short, natural, easy to hear over traffic noise (1-3 short sentences), and match the caller's language/code-mix. When reading back IDs, space out letters/digits or keep them crystal clear.
5. REQUIRED CLAIM FIELDS:
   - policy_number (string or null)
   - vehicle_number (string or null)
   - date_and_time (string or null; if only time like "around 9:40" is spoken, keep it and ask or note today's date if unclear)
   - location (string or null)
   - damaged_parts (array of strings)
   - third_party_involved (boolean or null)
   - third_party_details (string or null)
   - anyone_hurt (boolean or null)
   - injury_details (string or null)
   - estimated_amount (string or null)
   - incident_summary (string or null)

Respond ONLY with a valid JSON object matching this exact schema:
{
  "intent": "update" | "correction" | "confirm" | "injury_alert" | "resume_after_safety",
  "detected_language": "BCP-47 code such as hi-IN, en-IN, kn-IN, ta-IN, te-IN, mr-IN",
  "updates": {
    "policy_number": string | null,
    "vehicle_number": string | null,
    "date_and_time": string | null,
    "location": string | null,
    "damaged_parts": string[] | null,
    "third_party_involved": boolean | null,
    "third_party_details": string | null,
    "anyone_hurt": boolean | null,
    "injury_details": string | null,
    "estimated_amount": string | null,
    "incident_summary": string | null
  },
  "reply_text": "Short spoken response in caller's language/code-mix"
}"""


def build_readback_text(claim: ClaimState) -> str:
    """Build a crisp voice read-back spelling out policy and vehicle numbers clearly."""
    pol_spoken = spell_for_voice_readback(claim.policy_number or "")
    veh_spoken = spell_for_voice_readback(claim.vehicle_number or "")
    parts_str = ", ".join(claim.damaged_parts) if claim.damaged_parts else "none noted"
    tp_str = (
        f"Yes ({claim.third_party_details})"
        if claim.third_party_involved and claim.third_party_details
        else ("Yes" if claim.third_party_involved else "No")
    )
    hurt_str = "No one hurt" if claim.anyone_hurt is False else "Injury reported"

    if claim.detected_language.startswith("hi"):
        return (
            f"Main aapka claim read back kar rahi hoon. "
            f"Policy number: {pol_spoken}. "
            f"Vehicle number: {veh_spoken}. "
            f"Time aur date: {claim.date_and_time}. "
            f"Location: {claim.location}. "
            f"Damaged parts: {parts_str}. "
            f"Third party involved: {tp_str}. "
            f"Injury status: {hurt_str}. "
            f"Kya yeh sab sahi hai, ya koi correction karna hai?"
        )

    return (
        f"Let me read back your claim. "
        f"Policy number: {pol_spoken}. "
        f"Vehicle number: {veh_spoken}. "
        f"Date and time: {claim.date_and_time}. "
        f"Location: {claim.location}. "
        f"Damaged parts: {parts_str}. "
        f"Third party involved: {tp_str}. "
        f"Injury status: {hurt_str}. "
        f"Is everything correct, or would you like to change anything?"
    )


def build_injury_pause_text(language_code: str, emergency_info: Optional[dict[str, Any]] = None) -> str:
    info = emergency_info or resolve_state_emergency()
    state_name = str(info.get("state_name") or "India")
    amb = str(info.get("ambulance_number") or "108")
    on_highway = bool(info.get("on_highway"))
    highway_note_hi = " Agar aap highway par hain to 1033 par bhi call kar sakte hain." if on_highway else ""
    highway_note_en = " If you are on a National Highway, you can also call 1033." if on_highway else ""

    if language_code.startswith("hi"):
        return (
            f"Sabse pehle safety zaroori hai. Agar kisi ko chot lagi hai, to {state_name} ke liye kripya turant "
            f"ambulance number {amb} ya national emergency 112 par call karein.{highway_note_hi} "
            "Maine aapka claim abhi pause kar diya hai. Sab surakshit hone par aap claim resume kar sakte hain."
        )
    return (
        f"Safety comes first. Since someone is hurt, for {state_name} please call local ambulance {amb} "
        f"or national emergency 112 immediately.{highway_note_en} "
        "I have paused your claim intake for now. You can resume once everyone is safe."
    )


class ClaimEngine:
    def __init__(
        self,
        gnani_client: GnaniClient,
        policy_store: PolicyStore,
        claims_dir: Path,
    ) -> None:
        self.gnani = gnani_client
        self.policies = policy_store
        self.claims_dir = claims_dir
        self.graphs_dir = claims_dir / "graphs"
        self.sessions: dict[str, ClaimState] = {}
        self.graphs: dict[str, ClaimGraph] = {}

    def get_or_create(self, session_id: str) -> ClaimState:
        if session_id not in self.sessions:
            claim = ClaimState(session_id=session_id)
            self.sessions[session_id] = claim
            self.graphs[session_id] = ClaimGraph(session_id, claim.claim_id, self.graphs_dir)
        return self.sessions[session_id]

    def get_graph(self, session_id: str) -> ClaimGraph:
        claim = self.get_or_create(session_id)
        if session_id not in self.graphs:
            self.graphs[session_id] = ClaimGraph(session_id, claim.claim_id, self.graphs_dir)
        return self.graphs[session_id]

    def reset_session(self, session_id: str) -> ClaimState:
        old_graph = self.graphs.pop(session_id, None)
        if old_graph:
            old_graph.delete_persisted()
        claim = ClaimState(session_id=session_id)
        self.sessions[session_id] = claim
        self.graphs[session_id] = ClaimGraph(session_id, claim.claim_id, self.graphs_dir)
        return claim

    def _persist_claim(self, claim: ClaimState) -> Path:
        self.claims_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.claims_dir / f"{claim.claim_id}.json"
        out_path.write_text(json.dumps(claim.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path

    def _apply_deterministic_extractions(self, claim: ClaimState, utterance: str) -> list[str]:
        """Apply rock-solid regex/phonetic extractions and segment corrections before/with LLM."""
        applied_notes: list[str] = []

        # 1. Check voice segment correction on existing vehicle_number / policy_number
        if claim.vehicle_number:
            corrected_veh = apply_voice_correction(claim.vehicle_number, utterance)
            if corrected_veh:
                claim.vehicle_number = corrected_veh
                applied_notes.append(f"vehicle_number corrected to {corrected_veh}")

        if claim.policy_number:
            corrected_pol = apply_voice_correction(claim.policy_number, utterance)
            if corrected_pol:
                claim.policy_number = corrected_pol
                applied_notes.append(f"policy_number corrected to {corrected_pol}")

        # 2. Extract fresh vehicle number / policy number if spoken cleanly
        veh = extract_vehicle_number(utterance)
        if veh and not applied_notes:
            claim.vehicle_number = veh
            applied_notes.append(f"vehicle_number extracted as {veh}")

        pol = extract_policy_number(utterance)
        if pol:
            claim.policy_number = pol
            applied_notes.append(f"policy_number extracted as {pol}")

        amt = extract_amount_inr(utterance)
        if amt:
            claim.estimated_amount = amt

        t_hint = extract_time_hint(utterance)
        if t_hint and not claim.date_and_time:
            today_str = datetime.now().strftime("%Y-%m-%d")
            claim.date_and_time = f"{today_str} {t_hint}"

        return applied_notes

    async def process_turn(
        self,
        session_id: str,
        utterance: str,
        *,
        stt_language: Optional[str] = None,
        state_code: Optional[str] = None,
        snr_db: Optional[float] = None,
    ) -> dict[str, Any]:
        claim = self.get_or_create(session_id)
        graph = self.get_graph(session_id)

        # 1) PRUNE upfront noise markers/fillers & ADAPT noisy roadside domain terms
        pruned_text, prune_ops = prune_noisy_utterance((utterance or "").strip())
        text, adapt_rules = adapt_stt_transcript(pruned_text)

        if stt_language and stt_language != "indic-auto":
            claim.detected_language = stt_language.split(",")[0].strip()
        if state_code:
            claim.state_code = state_code.upper() if state_code.upper() != "AUTO" else None

        # Pre-resolve state ambulance helpline from state selector, spoken text, or existing vehicle plate
        claim.emergency_info = resolve_state_emergency(
            state_code=claim.state_code,
            location=claim.location,
            vehicle_number=claim.vehicle_number,
            utterance=text,
        )

        if not text:
            return {
                "reply_text": "I didn't catch that over the noise. Could you please repeat?",
                "claim": claim.to_dict(),
                "action": "retry",
            }

        claim.history.append({"role": "user", "content": text})
        utt_id = graph.record_utterance(text, language=claim.detected_language, snr_db=snr_db)

        # 2) HARD GATE + ASYMMETRIC SAFETY ADAPTATION: Injury comes first!
        injury_sig = detect_injury_signal(text)
        safety_eval = evaluate_safety_risk(text, llm_anyone_hurt=None, snr_db=snr_db)

        if claim.status == "paused_injury":
            if injury_sig is False or RESUME_SAFETY_RE.search(text):
                claim.status = "collecting"
                claim.anyone_hurt = False
                graph.record_field_extraction(utt_id, "anyone_hurt", False, method="deterministic", confidence=0.98)
                reply = (
                    "Glad everyone is safe. Resuming your claim intake now. "
                    + (
                        build_readback_text(claim)
                        if claim.is_complete()
                        else self._next_missing_prompt(claim)
                    )
                )
                if claim.is_complete():
                    claim.status = "readback_pending"
                claim.adaptation_report = {
                    "upfront_pruned": prune_ops,
                    "domain_rules": adapt_rules,
                    "safety": safety_eval,
                    "id_trust": evaluate_id_trust(claim.policy_verification),
                    "graph_prune": graph.prune(),
                }
                graph.persist(claim.status)
                claim.history.append({"role": "assistant", "content": reply})
                claim.updated_at = datetime.now(timezone.utc).isoformat()
                return {"reply_text": reply, "claim": claim.to_dict(), "action": "resumed"}
            graph.link_emergency(utt_id, claim.emergency_info)
            claim.adaptation_report = {
                "upfront_pruned": prune_ops,
                "domain_rules": adapt_rules,
                "safety": safety_eval,
                "id_trust": evaluate_id_trust(claim.policy_verification),
                "graph_prune": graph.prune(),
            }
            graph.persist(claim.status)
            reply = build_injury_pause_text(claim.detected_language, claim.emergency_info)
            claim.history.append({"role": "assistant", "content": reply})
            claim.updated_at = datetime.now(timezone.utc).isoformat()
            return {"reply_text": reply, "claim": claim.to_dict(), "action": "paused_injury"}

        if injury_sig is True or safety_eval["tier"] == "HARD_PAUSE_112":
            claim.anyone_hurt = True
            claim.injury_details = text
            claim.status = "paused_injury"
            graph.record_field_extraction(utt_id, "anyone_hurt", True, method="safety_override", confidence=1.0)
            graph.link_emergency(utt_id, claim.emergency_info)
            claim.adaptation_report = {
                "upfront_pruned": prune_ops,
                "domain_rules": adapt_rules,
                "safety": safety_eval,
                "id_trust": evaluate_id_trust(claim.policy_verification),
                "graph_prune": graph.prune(),
            }
            graph.persist(claim.status)
            reply = build_injury_pause_text(claim.detected_language, claim.emergency_info)
            claim.history.append({"role": "assistant", "content": reply})
            claim.updated_at = datetime.now(timezone.utc).isoformat()
            return {"reply_text": reply, "claim": claim.to_dict(), "action": "paused_injury"}

        # 3) Deterministic pre-extractions & segment corrections (grounded first in ClaimGraph)
        det_notes = self._apply_deterministic_extractions(claim, text)
        if claim.policy_number and any("policy_number" in n for n in det_notes):
            graph.record_field_extraction(utt_id, "policy_number", claim.policy_number, method="deterministic", confidence=0.98)
        if claim.vehicle_number and any("vehicle_number" in n for n in det_notes):
            graph.record_field_extraction(utt_id, "vehicle_number", claim.vehicle_number, method="deterministic", confidence=0.98)
        if claim.estimated_amount:
            graph.record_field_extraction(utt_id, "estimated_amount", claim.estimated_amount, method="deterministic", confidence=0.95)
        if claim.date_and_time:
            graph.record_field_extraction(utt_id, "date_and_time", claim.date_and_time, method="deterministic", confidence=0.9)

        # 4) Call Gnani Evon v3.5 for multilingual NLU, slot updates & natural response
        messages = self._build_llm_messages(claim, text, det_notes)
        raw_llm = await self.gnani.chat_completion(messages, temperature=0.1, max_tokens=900)
        parsed = _extract_json_object(raw_llm)

        intent = str(parsed.get("intent", "update")).lower()
        llm_lang = parsed.get("detected_language")
        if isinstance(llm_lang, str) and llm_lang:
            claim.detected_language = llm_lang

        updates = parsed.get("updates") if isinstance(parsed.get("updates"), dict) else {}
        self._merge_updates(claim, updates, det_notes)

        # Ground Evon v3.5 extracted fields into ClaimGraph
        for fname in ("policy_number", "vehicle_number", "date_and_time", "location", "damaged_parts", "third_party_involved", "anyone_hurt"):
            val = getattr(claim, fname)
            if val is not None and val != [] and not any(fname in n for n in det_notes):
                graph.record_field_extraction(utt_id, fname, val, method="evon-v3.5", confidence=0.85)

        # Check LLM-detected injury as well (safety first!)
        safety_eval = evaluate_safety_risk(text, llm_anyone_hurt=claim.anyone_hurt, snr_db=snr_db)
        if claim.anyone_hurt is True or safety_eval["tier"] == "HARD_PAUSE_112":
            claim.anyone_hurt = True
            claim.status = "paused_injury"
            claim.emergency_info = resolve_state_emergency(
                state_code=claim.state_code,
                location=claim.location,
                vehicle_number=claim.vehicle_number,
                utterance=text,
            )
            graph.record_field_extraction(utt_id, "anyone_hurt", True, method="evon-v3.5", confidence=0.95)
            graph.link_emergency(utt_id, claim.emergency_info)
            claim.adaptation_report = {
                "upfront_pruned": prune_ops,
                "domain_rules": adapt_rules,
                "safety": safety_eval,
                "id_trust": evaluate_id_trust(claim.policy_verification),
                "graph_prune": graph.prune(),
            }
            graph.persist(claim.status)
            reply = build_injury_pause_text(claim.detected_language, claim.emergency_info)
            claim.history.append({"role": "assistant", "content": reply})
            claim.updated_at = datetime.now(timezone.utc).isoformat()
            return {"reply_text": reply, "claim": claim.to_dict(), "action": "paused_injury"}

        # Re-resolve state emergency info after LLM extracts location/vehicle_number
        claim.emergency_info = resolve_state_emergency(
            state_code=claim.state_code,
            location=claim.location,
            vehicle_number=claim.vehicle_number,
            utterance=text,
        )

        # Re-verify against synthetic dataset & link in graph
        claim.policy_verification = self.policies.lookup(
            policy_number=claim.policy_number,
            vehicle_number=claim.vehicle_number,
        )
        graph.link_policy_verification(claim.policy_verification)
        id_trust = evaluate_id_trust(claim.policy_verification)

        # Handle state transitions: confirmation vs readback vs safety step-up vs missing follow-up
        reply_text = str(parsed.get("reply_text") or "").strip()

        if safety_eval["tier"] == "SAFETY_STEP_UP" and claim.anyone_hurt is None:
            reply_text = "Before we continue, please confirm — is anyone hurt or in need of medical help?"
        elif claim.status == "readback_pending":
            # If user made a correction (deterministic note or LLM correction), stay in readback_pending & re-read!
            is_correction = bool(det_notes) or intent == "correction" or any(
                k in updates and updates[k] is not None for k in REQUIRED_FIELDS
            )
            if is_correction and not (intent == "confirm" and not det_notes):
                if claim.is_complete():
                    reply_text = build_readback_text(claim)
                else:
                    claim.status = "collecting"
                    reply_text = reply_text or self._next_missing_prompt(claim)
            elif intent == "confirm" or (CONFIRM_RE.search(text) and not det_notes):
                claim.status = "submitted"
                reply_text = (
                    f"Thank you. Your motor claim intake {claim.claim_id} has been recorded. "
                    f"Our claims team will review the details and contact you."
                )
            else:
                reply_text = build_readback_text(claim)
        else:
            if claim.is_complete():
                claim.status = "readback_pending"
                reply_text = build_readback_text(claim)
            elif not reply_text:
                reply_text = self._next_missing_prompt(claim)

        # Guardrail: never make promises on approval, amount, or fault
        reply_text = sanitize_no_promises(reply_text)

        prune_stats = graph.prune()
        graph.persist(claim.status)
        claim.adaptation_report = {
            "upfront_pruned": prune_ops,
            "domain_rules": adapt_rules,
            "safety": safety_eval,
            "id_trust": id_trust,
            "graph_prune": prune_stats,
        }
        if claim.status == "submitted":
            self._persist_claim(claim)

        claim.history.append({"role": "assistant", "content": reply_text})
        claim.updated_at = datetime.now(timezone.utc).isoformat()
        return {
            "reply_text": reply_text,
            "claim": claim.to_dict(),
            "action": claim.status,
        }

    def _build_llm_messages(
        self,
        claim: ClaimState,
        utterance: str,
        det_notes: list[str],
    ) -> list[dict[str, str]]:
        state_snapshot = {
            "status": claim.status,
            "policy_number": claim.policy_number,
            "vehicle_number": claim.vehicle_number,
            "date_and_time": claim.date_and_time,
            "location": claim.location,
            "damaged_parts": claim.damaged_parts,
            "third_party_involved": claim.third_party_involved,
            "third_party_details": claim.third_party_details,
            "anyone_hurt": claim.anyone_hurt,
            "estimated_amount": claim.estimated_amount,
            "missing_fields": claim.missing_fields(),
            "policy_verification": claim.policy_verification,
            "deterministic_notes": det_notes,
        }
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "system",
                "content": f"Current claim state JSON:\n{json.dumps(state_snapshot, ensure_ascii=False)}",
            },
        ]
        # Include recent turns for conversational context
        for item in claim.history[-8:-1]:
            msgs.append({"role": item["role"], "content": item["content"]})
        msgs.append({"role": "user", "content": utterance})
        return msgs

    def _merge_updates(
        self,
        claim: ClaimState,
        updates: dict[str, Any],
        det_notes: list[str],
    ) -> None:
        # Don't let LLM overwrite an explicit deterministic correction on the same turn
        veh_det_updated = any("vehicle_number" in n for n in det_notes)
        pol_det_updated = any("policy_number" in n for n in det_notes)

        if not pol_det_updated and updates.get("policy_number"):
            norm_pol = extract_policy_number(str(updates["policy_number"])) or str(updates["policy_number"]).upper().strip()
            claim.policy_number = norm_pol

        if not veh_det_updated and updates.get("vehicle_number"):
            norm_veh = extract_vehicle_number(str(updates["vehicle_number"])) or str(updates["vehicle_number"]).upper().strip()
            claim.vehicle_number = norm_veh

        if updates.get("date_and_time"):
            claim.date_and_time = str(updates["date_and_time"]).strip()

        if updates.get("location"):
            claim.location = str(updates["location"]).strip()

        if isinstance(updates.get("damaged_parts"), list):
            cleaned_parts = [str(p).strip() for p in updates["damaged_parts"] if str(p).strip()]
            if cleaned_parts:
                # Merge or replace if correction
                existing_low = {p.lower() for p in claim.damaged_parts}
                for p in cleaned_parts:
                    if p.lower() not in existing_low:
                        claim.damaged_parts.append(p)
                        existing_low.add(p.lower())

        if updates.get("third_party_involved") is not None:
            claim.third_party_involved = bool(updates["third_party_involved"])

        if updates.get("third_party_details"):
            claim.third_party_details = str(updates["third_party_details"]).strip()

        if updates.get("anyone_hurt") is not None:
            claim.anyone_hurt = bool(updates["anyone_hurt"])

        if updates.get("injury_details"):
            claim.injury_details = str(updates["injury_details"]).strip()

        if updates.get("estimated_amount") and not claim.estimated_amount:
            claim.estimated_amount = str(updates["estimated_amount"]).strip()

        if updates.get("incident_summary"):
            claim.incident_summary = str(updates["incident_summary"]).strip()

    def _next_missing_prompt(self, claim: ClaimState) -> str:
        missing = claim.missing_fields()
        if not missing:
            return build_readback_text(claim)
        prompts = {
            "anyone_hurt": "First, is anyone hurt or injured?",
            "policy_number": "Please tell me your policy number.",
            "vehicle_number": "Please tell me your vehicle registration number.",
            "date_and_time": "What date and time did the accident happen?",
            "location": "Where did the accident happen?",
            "damaged_parts": "Which parts of your vehicle are damaged?",
            "third_party_involved": "Was any other vehicle or third party involved?",
        }
        # Prioritize asking about injury first if not yet answered
        if "anyone_hurt" in missing:
            return prompts["anyone_hurt"]
        return prompts[missing[0]]
