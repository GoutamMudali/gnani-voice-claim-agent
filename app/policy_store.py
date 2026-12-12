"""Synthetic policy and vehicle lookup store."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class PolicyRecord:
    policy_number: str
    vehicle_number: str
    vehicle_type: str
    vehicle_model: str
    holder_label: str
    status: str
    coverage: str


def _compact(val: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (val or "").upper())


class PolicyStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: list[PolicyRecord] = []
        self.reload()

    def reload(self) -> None:
        if not self.path.exists():
            self.records = []
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        items = raw.get("policies", raw) if isinstance(raw, dict) else raw
        self.records = [
            PolicyRecord(
                policy_number=str(item["policy_number"]).upper(),
                vehicle_number=str(item["vehicle_number"]).upper(),
                vehicle_type=str(item.get("vehicle_type", "")),
                vehicle_model=str(item.get("vehicle_model", "")),
                holder_label=str(item.get("holder_label", "")),
                status=str(item.get("status", "ACTIVE")),
                coverage=str(item.get("coverage", "")),
            )
            for item in items
        ]

    def lookup(
        self,
        policy_number: Optional[str] = None,
        vehicle_number: Optional[str] = None,
    ) -> dict:
        """
        Verify policy and/or vehicle number against the synthetic dataset.
        Returns exact match status and close phonetic suggestions if needed.
        """
        p_comp = _compact(policy_number or "")
        v_comp = _compact(vehicle_number or "")

        matched_by_policy: Optional[PolicyRecord] = None
        matched_by_vehicle: Optional[PolicyRecord] = None

        for rec in self.records:
            if p_comp and _compact(rec.policy_number) == p_comp:
                matched_by_policy = rec
            if v_comp and _compact(rec.vehicle_number) == v_comp:
                matched_by_vehicle = rec

        if matched_by_policy and matched_by_vehicle:
            if matched_by_policy.policy_number == matched_by_vehicle.policy_number:
                return {
                    "verified": True,
                    "match_type": "exact_pair",
                    "record": matched_by_policy.__dict__,
                    "mismatch": False,
                }
            return {
                "verified": False,
                "match_type": "policy_vehicle_mismatch",
                "policy_record": matched_by_policy.__dict__,
                "vehicle_record": matched_by_vehicle.__dict__,
                "mismatch": True,
            }

        if matched_by_policy:
            return {
                "verified": True,
                "match_type": "policy_only",
                "record": matched_by_policy.__dict__,
                "mismatch": False,
            }

        if matched_by_vehicle:
            return {
                "verified": True,
                "match_type": "vehicle_only",
                "record": matched_by_vehicle.__dict__,
                "mismatch": False,
            }

        # Check near matches (e.g., 1-2 character noise errors like MX vs MK)
        suggestions: list[dict] = []
        if v_comp:
            for rec in self.records:
                ratio = SequenceMatcher(None, v_comp, _compact(rec.vehicle_number)).ratio()
                if ratio >= 0.78:
                    suggestions.append({"vehicle_number": rec.vehicle_number, "policy_number": rec.policy_number, "score": round(ratio, 2)})
        if p_comp and not suggestions:
            for rec in self.records:
                ratio = SequenceMatcher(None, p_comp, _compact(rec.policy_number)).ratio()
                if ratio >= 0.78:
                    suggestions.append({"vehicle_number": rec.vehicle_number, "policy_number": rec.policy_number, "score": round(ratio, 2)})

        suggestions.sort(key=lambda s: s["score"], reverse=True)
        return {
            "verified": False,
            "match_type": "unmatched",
            "mismatch": False,
            "suggestions": suggestions[:2],
        }
