"""Deterministic normalization for Indian vehicle numbers, policy IDs, times, amounts, and voice corrections."""

from __future__ import annotations

import re
from typing import Optional

# Valid Indian RTO 2-letter state/UT codes (plus BH series handled separately)
INDIAN_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
    "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
    "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
    "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB",
}

DIGIT_WORDS = {
    "zero": "0", "oh": "0", "shunya": "0", "sifar": "0",
    "one": "1", "ek": "1", "won": "1",
    "two": "2", "do": "2", "tu": "2",
    "three": "3", "teen": "3",
    "four": "4", "chaar": "4", "char": "4",
    "five": "5", "paanch": "5", "panch": "5",
    "six": "6", "chhe": "6", "che": "6",
    "seven": "7", "saat": "7",
    "eight": "8", "aath": "8", "ath": "8",
    "nine": "9", "nau": "9", "no": "9",
}

TENS_WORDS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

NATO_AND_LETTER_SOUNDS = {
    "alpha": "A", "ay": "A",
    "bravo": "B", "bee": "B",
    "charlie": "C", "see": "C", "sea": "C",
    "delta": "D", "dee": "D",
    "echo": "E", "ee": "E",
    "foxtrot": "F", "ef": "F",
    "golf": "G", "jee": "G",
    "hotel": "H", "aitch": "H",
    "india": "I", "eye": "I",
    "juliet": "J", "jay": "J",
    "kilo": "K", "kay": "K",
    "lima": "L", "el": "L",
    "mike": "M", "em": "M",
    "november": "N", "en": "N",
    "oscar": "O",
    "papa": "P", "pee": "P",
    "quebec": "Q", "cue": "Q", "queue": "Q",
    "romeo": "R", "are": "R", "ar": "R",
    "sierra": "S", "es": "S",
    "tango": "T", "tee": "T", "tea": "T",
    "uniform": "U", "you": "U",
    "victor": "V", "vee": "V",
    "whiskey": "W", "doubleyou": "W",
    "xray": "X", "x-ray": "X", "ex": "X",
    "yankee": "Y", "why": "Y",
    "zulu": "Z", "zed": "Z", "zee": "Z",
}

# Standard Indian plate regexes:
# 1) SS DD L(L/LLL) DDDD  (e.g., KA 05 MX 4321)
# 2) DD BH DDDD LL          (Bharat series)
VEHICLE_PLATE_RE = re.compile(
    r"\b([A-Z]{2})[\s\-]*([0-9]{1,2})[\s\-]*([A-Z]{1,3})[\s\-]*([0-9]{1,4})\b"
)
BH_PLATE_RE = re.compile(
    r"\b([0-9]{2})[\s\-]*(BH)[\s\-]*([0-9]{4})[\s\-]*([A-Z]{1,2})\b"
)

# Synthetic policy number patterns (e.g., POL-2026-1001, MOT-KA-104922, POL20261001)
POLICY_ID_RE = re.compile(
    r"\b([A-Z]{2,5})[\s\-/]*([A-Z0-9]{2,6})[\s\-/]*([0-9]{3,8})(?:[\s\-/]*([0-9]{1,6}))?\b"
)


def _expand_spoken_tokens(text: str) -> str:
    """Convert spoken digits, 'double/triple', compound tens, and phonetic letters into compact tokens."""
    cleaned = re.sub(r"[,.;!?()\"']", " ", text)
    cleaned = re.sub(r"\b(dash|hyphen|space|slash)\b", " - ", cleaned, flags=re.IGNORECASE)
    raw_tokens = cleaned.split()
    out: list[str] = []
    i = 0
    while i < len(raw_tokens):
        tok = raw_tokens[i]
        low = tok.lower()

        # Handle "double X" / "triple X"
        if low in ("double", "triple") and i + 1 < len(raw_tokens):
            repeat = 2 if low == "double" else 3
            nxt = raw_tokens[i + 1].lower()
            if nxt in DIGIT_WORDS:
                out.append(DIGIT_WORDS[nxt] * repeat)
                i += 2
                continue
            if len(nxt) == 1 and nxt.isalnum():
                out.append(nxt.upper() * repeat)
                i += 2
                continue
            if nxt in NATO_AND_LETTER_SOUNDS:
                out.append(NATO_AND_LETTER_SOUNDS[nxt] * repeat)
                i += 2
                continue

        # Handle "twenty five" -> "25"
        if low in TENS_WORDS:
            val = TENS_WORDS[low]
            if val >= 20 and i + 1 < len(raw_tokens):
                nxt_low = raw_tokens[i + 1].lower()
                if nxt_low in DIGIT_WORDS and DIGIT_WORDS[nxt_low] != "0":
                    out.append(str(val + int(DIGIT_WORDS[nxt_low])))
                    i += 2
                    continue
            out.append(str(val))
            i += 1
            continue

        if low in DIGIT_WORDS:
            # Avoid turning standalone Hindi negation "no" into 0 unless surrounded by digits/alphanumerics
            if low == "no":
                prev_is_code = bool(out and re.fullmatch(r"[A-Za-z0-9\-]{1,4}", out[-1]))
                nxt_is_code = bool(
                    i + 1 < len(raw_tokens)
                    and (raw_tokens[i + 1].lower() in DIGIT_WORDS or raw_tokens[i + 1].isdigit())
                )
                if not (prev_is_code and nxt_is_code):
                    out.append(tok)
                    i += 1
                    continue
            out.append(DIGIT_WORDS[low])
            i += 1
            continue

        if low in NATO_AND_LETTER_SOUNDS:
            out.append(NATO_AND_LETTER_SOUNDS[low])
            i += 1
            continue

        out.append(tok)
        i += 1

    # Merge adjacent single-character tokens or digit chunks separated by spaces when forming IDs
    # e.g., ["K", "A", "0", "5", "M", "X", "4", "3", "2", "1"] -> "KA 05 MX 4321"
    # and ["TN", "09", "ZZ", "44", "10"] -> "TN 09 ZZ 4410"
    merged: list[str] = []
    buf = ""
    for t in out:
        if len(t) == 1 and t.isalnum():
            if buf and buf.isdigit() and t.isalpha():
                merged.append(buf)
                buf = t.upper()
            elif buf and buf.isalpha() and t.isdigit():
                merged.append(buf)
                buf = t
            else:
                buf += t.upper()
        elif re.fullmatch(r"[A-Za-z]{1,3}", t) and t.upper() in INDIAN_STATE_CODES | {"POL", "MOT", "BH"}:
            if buf:
                merged.append(buf)
                buf = ""
            merged.append(t.upper())
        elif re.fullmatch(r"[0-9]{1,4}", t):
            if buf and buf.isdigit() and len(buf) + len(t) <= 4:
                buf += t
            else:
                if buf:
                    merged.append(buf)
                    buf = ""
                buf = t
        else:
            if buf:
                merged.append(buf)
                buf = ""
            merged.append(t)
    if buf:
        merged.append(buf)

    return " ".join(merged)


def format_vehicle_plate(state: str, rto: str, series: str, num: str) -> str:
    """Canonical spacing for Indian vehicle registration numbers: e.g. KA 05 MX 4321."""
    rto_norm = rto.zfill(2) if len(rto) == 1 else rto
    num_norm = num.zfill(4) if len(num) < 4 else num
    return f"{state.upper()} {rto_norm} {series.upper()} {num_norm}"


def extract_vehicle_number(text: str) -> Optional[str]:
    """Extract and normalize an Indian vehicle registration number from noisy/spoken text."""
    if not text:
        return None

    expanded = _expand_spoken_tokens(text).upper()

    # Try direct match on expanded string and also on compacted letter-digit runs
    candidates = [expanded]
    # Compact spaces between single letters/digits in runs: "K A 05 M X 4321" -> "KA 05 MX 4321"
    compact_letters = re.sub(r"(?<=\b[A-Z])\s+(?=[A-Z]\b)", "", expanded)
    compact_digits = re.sub(r"(?<=\b[0-9])\s+(?=[0-9]\b)", "", compact_letters)
    candidates.append(compact_digits)
    # Fully stripped alphanumeric chunks around spaces
    candidates.append(re.sub(r"\s*-\s*", "", compact_digits))

    for cand in candidates:
        m = BH_PLATE_RE.search(cand)
        if m:
            return f"{m.group(1)} BH {m.group(3)} {m.group(4)}"
        for m in VEHICLE_PLATE_RE.finditer(cand):
            st, rto, series, num = m.groups()
            if st in INDIAN_STATE_CODES:
                return format_vehicle_plate(st, rto, series, num)

    # Fallback: continuous alphanumeric string like KA05MX4321
    for tok in re.findall(r"\b[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{1,4}\b", compact_digits):
        m = re.fullmatch(r"([A-Z]{2})([0-9]{1,2})([A-Z]{1,3})([0-9]{1,4})", tok)
        if m and m.group(1) in INDIAN_STATE_CODES:
            return format_vehicle_plate(*m.groups())

    return None


def extract_policy_number(text: str) -> Optional[str]:
    """Extract and normalize synthetic policy IDs (e.g., POL-2026-1001, MOT-2026-4412)."""
    if not text:
        return None
    expanded = _expand_spoken_tokens(text).upper()
    # Normalize "P O L - 2026 - 1001"
    expanded = re.sub(r"(?<=\b[A-Z])\s+(?=[A-Z]\b)", "", expanded)
    expanded = re.sub(r"(?<=\b[0-9])\s+(?=[0-9]\b)", "", expanded)
    expanded = re.sub(r"\s*-\s*", "-", expanded)

    # Explicit POL/MOT/INS/VEH/CLM style prefixes (with spaces or hyphens)
    m = re.search(
        r"\b((?:POL|MOT|INS|VEH|CLM)(?:[\s\-/]+[A-Z]{2})?(?:[\s\-/]+[A-Z]*\d[A-Z0-9]{0,7}){1,2})\b",
        expanded,
    )
    if m:
        return re.sub(r"[\s/]+", "-", m.group(1)).strip("-")

    # Compact form like POL20261001
    m_compact_raw = re.search(r"\b((?:POL|MOT|INS|VEH|CLM)[A-Z0-9\-]{4,20})\b", expanded)
    if m_compact_raw:
        raw = re.sub(r"[\s/]+", "-", m_compact_raw.group(1)).strip("-")
        m_compact = re.fullmatch(r"([A-Z]{3})(\d{4})(\d{4,6})", raw)
        if m_compact:
            return f"{m_compact.group(1)}-{m_compact.group(2)}-{m_compact.group(3)}"
        return raw

    # Generic alphanumeric policy ID mentioned near "policy"
    if "POLICY" in expanded:
        without_label = re.sub(r"\bPOLICY(?:\s+NUMBER)?\b", " ", expanded)
        m2 = POLICY_ID_RE.search(without_label)
        if m2:
            parts = [p for p in m2.groups() if p]
            joined = "-".join(parts)
            # Ensure it isn't actually a vehicle plate
            if not extract_vehicle_number(joined):
                return joined

    return None


def apply_voice_correction(current_value: Optional[str], utterance: str) -> Optional[str]:
    """
    Handle deterministic voice corrections like:
    - "nahi, MX nahi, MK"
    - "not MX, MK"
    - "MX ki jagah MK"
    - "change MX to MK"
    Returns updated value if a targeted replacement matches, else None.
    """
    if not current_value or not utterance:
        return None

    expanded = _expand_spoken_tokens(utterance)
    # Compact spaced single letters: "M X" -> "MX", "M K" -> "MK"
    expanded_compact = re.sub(r"(?<=\b[A-Za-z])\s+(?=[A-Za-z]\b)", "", expanded)
    expanded_compact = re.sub(r"(?<=\b[0-9])\s+(?=[0-9]\b)", "", expanded_compact)

    patterns = [
        # "nahi, MX nahi, MK" or "MX nahi MK" or "MX nahin MK"
        r"\b([A-Za-z0-9]{1,8})\s+(?:nahi|nahin|nai|not)\s*[,;:\-]?\s*([A-Za-z0-9]{1,8})\b",
        # "not MX, MK" / "not MX it is MK"
        r"\b(?:not|no)\s+([A-Za-z0-9]{1,8})\s*[,;:\-]?\s*(?:it'?s|it\s+is|make\s+it|use|to|hai)?\s*([A-Za-z0-9]{1,8})\b",
        # "MX ki jagah MK" / "MX ke badle MK"
        r"\b([A-Za-z0-9]{1,8})\s+(?:ki\s+jagah|ke\s+badle|instead\s+of)\s+([A-Za-z0-9]{1,8})\b",
        # "change MX to MK" / "replace MX with MK"
        r"\b(?:change|replace|update)\s+([A-Za-z0-9]{1,8})\s+(?:to|with|by)\s+([A-Za-z0-9]{1,8})\b",
    ]

    cur_upper = current_value.upper()
    for pat in patterns:
        for m in re.finditer(pat, expanded_compact, flags=re.IGNORECASE):
            old_seg = m.group(1).upper()
            new_seg = m.group(2).upper()
            if old_seg in ("NAHI", "NOT", "NO", "HAI"):
                continue
            if old_seg in cur_upper and old_seg != new_seg:
                updated = cur_upper.replace(old_seg, new_seg, 1)
                # Re-normalize if it looks like a vehicle plate
                plate = extract_vehicle_number(updated)
                return plate or updated

    return None


def extract_amount_inr(text: str) -> Optional[str]:
    """Extract estimated damage/claim amount in INR if spoken."""
    if not text:
        return None
    low = text.lower()
    # Direct numeric currency mentions
    m = re.search(r"(?:₹|rs\.?|inr|rupees?)\s*([0-9,]+(?:\.[0-9]+)?)\s*(k|thousand|hazaar|hazar|lakh|lac)?", low)
    if not m:
        m = re.search(r"\b([0-9,]+(?:\.[0-9]+)?)\s*(k|thousand|hazaar|hazar|lakh|lac|rupees?|rs\.?)\b", low)
    if m:
        raw_num = float(m.group(1).replace(",", ""))
        unit = (m.group(2) or "").lower()
        if unit in ("k", "thousand", "hazaar", "hazar"):
            raw_num *= 1000
        elif unit in ("lakh", "lac"):
            raw_num *= 100000
        return f"₹{int(round(raw_num)):,}"

    # Spoken Hindi/English: "das hazaar", "ten thousand", "paanch hazaar"
    word_nums = {
        "ek": 1, "one": 1, "do": 2, "two": 2, "teen": 3, "three": 3,
        "chaar": 4, "four": 4, "paanch": 5, "five": 5, "chhe": 6, "six": 6,
        "saat": 7, "seven": 7, "aath": 8, "eight": 8, "nau": 9, "nine": 9,
        "das": 10, "ten": 10, "pandrah": 15, "fifteen": 15,
        "bees": 20, "twenty": 20, "pachis": 25, "twenty five": 25,
        "tees": 30, "thirty": 30, "chalis": 40, "forty": 40, "pachas": 50, "fifty": 50,
    }
    for w, val in word_nums.items():
        if re.search(rf"\b{re.escape(w)}\s+(?:hazaar|hazar|thousand)\b", low):
            return f"₹{val * 1000:,}"
        if re.search(rf"\b{re.escape(w)}\s+(?:lakh|lac)\b", low):
            return f"₹{val * 100000:,}"

    return None


def extract_time_hint(text: str) -> Optional[str]:
    """Extract time hint like '9:40', 'nine forty', or '9:40 AM/PM' from noisy text."""
    if not text:
        return None
    m = re.search(r"\b([01]?\d|2[0-3])[:.]([0-5]\d)\s*(am|pm|a\.m\.|p\.m\.)?\b", text, flags=re.IGNORECASE)
    if m:
        hh, mm, mer = m.group(1), m.group(2), m.group(3)
        mer_clean = f" {mer.replace('.', '').upper()}" if mer else ""
        return f"{int(hh)}:{mm}{mer_clean}"
    m2 = re.search(r"\b([01]?\d)\s*(am|pm|baje)\b", text, flags=re.IGNORECASE)
    if m2:
        hh, unit = m2.group(1), m2.group(2).upper()
        if unit == "BAJE":
            return f"{int(hh)}:00"
        return f"{int(hh)}:00 {unit}"

    # Spoken English hour + minute words like "nine forty", "ten fifteen"
    hour_words = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    }
    min_tens = {"ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
    m3 = re.search(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
        r"(ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
        r"twenty|thirty|forty|fifty)(?:\s+(one|two|three|four|five|six|seven|eight|nine))?"
        r"(?:\s*(am|pm))?\b",
        text,
        flags=re.IGNORECASE,
    )
    if m3:
        hh = hour_words[m3.group(1).lower()]
        m_part = m3.group(2).lower()
        mm = TENS_WORDS.get(m_part, min_tens.get(m_part, 0))
        if m3.group(3) and mm >= 20:
            mm += int(DIGIT_WORDS[m3.group(3).lower()])
        mer_clean = f" {m3.group(4).upper()}" if m3.group(4) else ""
        return f"{hh}:{mm:02d}{mer_clean}"
    return None


def spell_for_voice_readback(code: str) -> str:
    """Format an ID like 'KA 05 MX 4321' so TTS reads each character/digit clearly over traffic noise."""
    if not code:
        return ""
    tokens = []
    for ch in code.upper():
        if ch in ("-", " "):
            tokens.append(",")
        else:
            tokens.append(ch)
    return " ".join(tokens).replace(" , ", ", ")
