"""OTP authentication and HMAC-SHA256 signed session tokens."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import time
from dataclasses import dataclass
from typing import Optional


PHONE_RE = re.compile(r"^\+?[0-9]{10,13}$")


def normalize_phone(raw: str) -> str:
    digits = re.sub(r"[\s\-()]", "", (raw or "").strip())
    if len(digits) == 10 and digits.isdigit():
        digits = "+91" + digits
    elif len(digits) == 12 and digits.startswith("91") and digits.isdigit():
        digits = "+" + digits
    if not PHONE_RE.match(digits):
        raise ValueError("Enter a valid 10-digit synthetic phone number (e.g. 9000000001).")
    return digits


def mask_phone(phone: str) -> str:
    if len(phone) <= 4:
        return "****"
    return f"{phone[:3]}****{phone[-4:]}"


@dataclass
class PendingOTP:
    phone: str
    otp_hash: str
    salt: str
    expires_at: float
    attempts: int = 0
    max_attempts: int = 5


class OTPAuthManager:
    """In-memory OTP challenge store + stateless HMAC-SHA256 signed session tokens."""

    def __init__(
        self,
        secret: str,
        *,
        otp_ttl_seconds: int = 300,
        session_ttl_seconds: int = 43200,
        demo_mode: bool = True,
    ) -> None:
        self._secret = (secret or secrets.token_hex(32)).encode("utf-8")
        self.otp_ttl_seconds = otp_ttl_seconds
        self.session_ttl_seconds = session_ttl_seconds
        self.demo_mode = demo_mode
        self._pending: dict[str, PendingOTP] = {}

    def _hash_otp(self, phone: str, otp: str, salt: str) -> str:
        msg = f"{phone}:{otp}:{salt}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def request_otp(self, raw_phone: str) -> dict:
        phone = normalize_phone(raw_phone)
        otp = f"{secrets.randbelow(1_000_000):06d}"
        salt = secrets.token_hex(8)
        now = time.time()
        self._pending[phone] = PendingOTP(
            phone=phone,
            otp_hash=self._hash_otp(phone, otp, salt),
            salt=salt,
            expires_at=now + self.otp_ttl_seconds,
        )
        res = {
            "ok": True,
            "phone_masked": mask_phone(phone),
            "expires_in_seconds": self.otp_ttl_seconds,
            "demo_mode": self.demo_mode,
        }
        if self.demo_mode:
            res["demo_otp"] = otp
        return res

    def verify_otp(self, raw_phone: str, otp_code: str) -> dict:
        phone = normalize_phone(raw_phone)
        code = re.sub(r"\s+", "", (otp_code or "").strip())
        if not re.fullmatch(r"\d{6}", code):
            raise ValueError("OTP must be a 6-digit code.")

        pending = self._pending.get(phone)
        if not pending:
            raise PermissionError("No active OTP request for this number. Please request a new OTP.")

        now = time.time()
        if now > pending.expires_at:
            self._pending.pop(phone, None)
            raise PermissionError("OTP expired. Please request a new OTP.")

        if pending.attempts >= pending.max_attempts:
            self._pending.pop(phone, None)
            raise PermissionError("Too many failed OTP attempts. Please request a new OTP.")

        candidate_hash = self._hash_otp(phone, code, pending.salt)
        if not hmac.compare_digest(candidate_hash, pending.otp_hash):
            pending.attempts += 1
            remaining = max(0, pending.max_attempts - pending.attempts)
            if remaining == 0:
                self._pending.pop(phone, None)
                raise PermissionError("Too many failed OTP attempts. Please request a new OTP.")
            raise PermissionError(f"Invalid OTP. {remaining} attempt(s) remaining.")

        # OTP consumed on success
        self._pending.pop(phone, None)
        token = self.issue_token(phone)
        return {
            "ok": True,
            "token": token,
            "phone_masked": mask_phone(phone),
            "expires_in_seconds": self.session_ttl_seconds,
        }

    def issue_token(self, phone: str) -> str:
        now = int(time.time())
        payload = {
            "sub": phone,
            "masked": mask_phone(phone),
            "iat": now,
            "exp": now + self.session_ttl_seconds,
            "jti": secrets.token_hex(8),
        }
        raw_payload = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        ).decode("ascii").rstrip("=")
        sig = hmac.new(self._secret, raw_payload.encode("ascii"), hashlib.sha256).digest()
        raw_sig = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
        return f"{raw_payload}.{raw_sig}"

    def verify_token(self, token: Optional[str]) -> Optional[dict]:
        if not token or "." not in token:
            return None
        try:
            raw_payload, raw_sig = token.split(".", 1)
            expected_sig = hmac.new(self._secret, raw_payload.encode("ascii"), hashlib.sha256).digest()
            expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
            if not hmac.compare_digest(raw_sig, expected_b64):
                return None
            padded = raw_payload + "=" * (-len(raw_payload) % 4)
            payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
            if int(payload.get("exp", 0)) < int(time.time()):
                return None
            return payload
        except Exception:
            return None
