"""Configuration and Gnani AI constants loaded from environment."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    gnani_api_key: str
    gnani_base_url: str
    gnani_ws_base_url: str
    stt_model: str
    llm_model: str
    tts_model: str
    tts_voice: str
    stt_language: str
    stt_format: str
    policies_path: Path
    claims_dir: Path
    host: str
    port: int
    auth_secret: str
    otp_demo_mode: bool

    @property
    def has_api_key(self) -> bool:
        key = (self.gnani_api_key or "").strip()
        return bool(key) and key != "your_gnani_api_key_here"


def get_settings() -> Settings:
    load_dotenv(BASE_DIR / ".env", override=True)
    return Settings(
        gnani_api_key=os.getenv("GNANI_API_KEY", "").strip(),
        gnani_base_url=os.getenv("GNANI_BASE_URL", "https://api.vachana.ai").rstrip("/"),
        gnani_ws_base_url=os.getenv("GNANI_WS_BASE_URL", "wss://api.vachana.ai").rstrip("/"),
        stt_model=os.getenv("GNANI_STT_MODEL", "prisma-v3.0").strip(),
        llm_model=os.getenv("GNANI_LLM_MODEL", "evon-v3.5").strip(),
        tts_model=os.getenv("GNANI_TTS_MODEL", "timbre-v3.0").strip(),
        tts_voice=os.getenv("GNANI_TTS_VOICE", "Shivani").strip(),
        stt_language=os.getenv("GNANI_STT_LANGUAGE", "indic-auto").strip(),
        stt_format=os.getenv("GNANI_STT_FORMAT", "codemix").strip(),
        policies_path=BASE_DIR / "data" / "synthetic_policies.json",
        claims_dir=BASE_DIR / "claims_output",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        auth_secret=os.getenv("AUTH_SECRET", "").strip() or secrets.token_hex(32),
        otp_demo_mode=os.getenv("OTP_DEMO_MODE", "true").strip().lower() in ("1", "true", "yes"),
    )


# Domain context & keyterms specifically tuned for Gnani Prisma v3.0
# (max 200 keyterms, topic up to 1600 chars)
STT_DOMAIN_TOPIC = (
    "Roadside motor insurance accident claim intake in India over traffic noise. "
    "Caller speaks Indian languages with English code-mix (Hinglish, Kanglish, Tanglish, Marathi, Telugu, Bengali, Gujarati, Malayalam, Punjabi). "
    "Caller states Indian vehicle registration numbers like KA 05 MX 4321, KA 05 MK 4321, MH 12 SY 9012, DL 01 QA 7788, "
    "synthetic insurance policy numbers like POL-2026-1001 or MOT-2026-4412, "
    "accident times, locations, damaged vehicle parts, third party involvement, injury status, and corrections."
)

STT_KEYTERMS = [
    # RTO state prefixes & common alphanumeric words
    "KA", "MH", "DL", "TN", "KL", "GJ", "TS", "AP", "UP", "WB", "RJ", "PB", "HR", "MP", "OD",
    "MX", "MK", "SY", "ZZ", "QA", "TT", "XY", "PQ", "AB", "CD",
    "POL", "MOT", "policy number", "vehicle number", "registration number",
    # Vehicle parts & accident terms
    "mudguard", "bumper", "headlight", "taillight", "windshield", "windscreen", "fender",
    "side mirror", "bonnet", "hood", "door", "boot", "chassis", "radiator", "indicator",
    "wheel", "tyre", "rim", "handlebar", "fuel tank", "silencer", "scratch", "dent", "broken", "cracked",
    # Code-mix & Indian roadside accident terms
    "signal", "peeche se", "aage se", "maara", "thoka", "toot gaya", "chot", "ghayal",
    "nahi", "haan", "confirm", "cancel", "112", "108", "102", "ambulance", "third party", "no one hurt",
    "nobody hurt", "injury", "injured", "hurt", "hospital", "rupees", "hazaar", "lakh",
    "car", "bike", "scooter", "auto", "truck", "bus", "two wheeler", "four wheeler",
]
