"""State-wise Indian ambulance and emergency helpline lookup."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class StateEmergencyInfo:
    state_code: str
    state_name: str
    ambulance_number: str
    service_label: str
    national_emergency: str = "112"
    highway_helpline: str = "1033"


# Mapped by RTO 2-letter vehicle registration code
STATE_EMERGENCY_MAP: dict[str, StateEmergencyInfo] = {
    "OD": StateEmergencyInfo("OD", "Odisha", "108", "108 Odisha Emergency Ambulance"),
    "OR": StateEmergencyInfo("OR", "Odisha", "108", "108 Odisha Emergency Ambulance"),
    "KA": StateEmergencyInfo("KA", "Karnataka", "108", "108 Arogya Kavacha Ambulance"),
    "MH": StateEmergencyInfo("MH", "Maharashtra", "108", "108 MEMS Emergency Ambulance"),
    "DL": StateEmergencyInfo("DL", "Delhi", "102", "102 / 108 Delhi Ambulance (CATS)"),
    "WB": StateEmergencyInfo("WB", "West Bengal", "102", "102 / 108 West Bengal Ambulance"),
    "TN": StateEmergencyInfo("TN", "Tamil Nadu", "108", "108 Tamil Nadu Emergency Ambulance"),
    "KL": StateEmergencyInfo("KL", "Kerala", "108", "108 Kerala Emergency Ambulance"),
    "GJ": StateEmergencyInfo("GJ", "Gujarat", "108", "108 Gujarat Emergency Ambulance"),
    "TS": StateEmergencyInfo("TS", "Telangana", "108", "108 Telangana Emergency Ambulance"),
    "AP": StateEmergencyInfo("AP", "Andhra Pradesh", "108", "108 Andhra Pradesh Emergency Ambulance"),
    "UP": StateEmergencyInfo("UP", "Uttar Pradesh", "108", "108 UP Emergency Ambulance"),
    "RJ": StateEmergencyInfo("RJ", "Rajasthan", "108", "108 Rajasthan Emergency Ambulance"),
    "MP": StateEmergencyInfo("MP", "Madhya Pradesh", "108", "108 MP Emergency Ambulance"),
    "PB": StateEmergencyInfo("PB", "Punjab", "108", "108 Punjab Emergency Ambulance"),
    "HR": StateEmergencyInfo("HR", "Haryana", "108", "108 Haryana Emergency Ambulance"),
    "BR": StateEmergencyInfo("BR", "Bihar", "102", "102 / 108 Bihar Ambulance"),
    "JH": StateEmergencyInfo("JH", "Jharkhand", "108", "108 Jharkhand Emergency Ambulance"),
    "CG": StateEmergencyInfo("CG", "Chhattisgarh", "108", "108 Chhattisgarh Emergency Ambulance"),
    "UK": StateEmergencyInfo("UK", "Uttarakhand", "108", "108 Uttarakhand Emergency Ambulance"),
    "AS": StateEmergencyInfo("AS", "Assam", "108", "108 Mrityunjoy Ambulance"),
    "HP": StateEmergencyInfo("HP", "Himachal Pradesh", "108", "108 Atal Swasthya Sewa"),
    "JK": StateEmergencyInfo("JK", "Jammu & Kashmir", "108", "108 / 102 J&K Ambulance"),
    "GA": StateEmergencyInfo("GA", "Goa", "108", "108 Goa Emergency Ambulance"),
    "CH": StateEmergencyInfo("CH", "Chandigarh", "108", "108 / 102 Chandigarh Ambulance"),
    "PY": StateEmergencyInfo("PY", "Puducherry", "108", "108 Puducherry Ambulance"),
    "TR": StateEmergencyInfo("TR", "Tripura", "102", "102 / 112 Tripura Ambulance"),
    "SK": StateEmergencyInfo("SK", "Sikkim", "108", "108 / 112 Sikkim Ambulance"),
    "NL": StateEmergencyInfo("NL", "Nagaland", "108", "108 / 112 Nagaland Ambulance"),
    "MN": StateEmergencyInfo("MN", "Manipur", "102", "102 / 112 Manipur Ambulance"),
    "ML": StateEmergencyInfo("ML", "Meghalaya", "108", "108 Meghalaya Emergency Ambulance"),
    "MZ": StateEmergencyInfo("MZ", "Mizoram", "102", "102 / 112 Mizoram Ambulance"),
    "AR": StateEmergencyInfo("AR", "Arunachal Pradesh", "108", "108 / 102 Arunachal Ambulance"),
    "AN": StateEmergencyInfo("AN", "Andaman & Nicobar", "102", "102 / 112 A&N Ambulance"),
    "DD": StateEmergencyInfo("DD", "Dadra & Nagar Haveli and Daman & Diu", "108", "108 Emergency Ambulance"),
    "DN": StateEmergencyInfo("DN", "Dadra & Nagar Haveli and Daman & Diu", "108", "108 Emergency Ambulance"),
    "LA": StateEmergencyInfo("LA", "Ladakh", "108", "108 / 102 Ladakh Ambulance"),
    "LD": StateEmergencyInfo("LD", "Lakshadweep", "108", "108 / 112 Lakshadweep Ambulance"),
}

DEFAULT_EMERGENCY = StateEmergencyInfo("IN", "India", "108", "108 Ambulance")

# City/state keyword hints for inferring state from spoken location
LOCATION_TO_STATE: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(odisha|orissa|bhubaneswar|cuttack|puri|rourkela|berhampur|sambalpur)\b", re.I), "OD"),
    (re.compile(r"\b(karnataka|bengaluru|bangalore|mysuru|mysore|mangalore|hubli|silk\s*board|koramangala|whitefield|indiranagar)\b", re.I), "KA"),
    (re.compile(r"\b(maharashtra|mumbai|pune|nagpur|nashik|thane|bandra|andheri)\b", re.I), "MH"),
    (re.compile(r"\b(delhi|new\s+delhi|noida|connaught|dwarka|rohini|saket|aiims)\b", re.I), "DL"),
    (re.compile(r"\b(west\s+bengal|kolkata|calcutta|howrah|siliguri|durgapur)\b", re.I), "WB"),
    (re.compile(r"\b(tamil\s+nadu|chennai|madras|coimbatore|madurai|trichy)\b", re.I), "TN"),
    (re.compile(r"\b(kerala|kochi|cochin|thiruvananthapuram|trivandrum|kozhikode)\b", re.I), "KL"),
    (re.compile(r"\b(gujarat|ahmedabad|surat|vadodara|rajkot|gandhinagar)\b", re.I), "GJ"),
    (re.compile(r"\b(telangana|hyderabad|secunderabad|warangal|hitech\s*city)\b", re.I), "TS"),
    (re.compile(r"\b(andhra|visakhapatnam|vizag|vijayawada|tirupati|guntur)\b", re.I), "AP"),
    (re.compile(r"\b(uttar\s+pradesh|lucknow|kanpur|varanasi|agra|prayagraj|ghaziabad)\b", re.I), "UP"),
    (re.compile(r"\b(rajasthan|jaipur|udaipur|jodhpur|kota|ajmer)\b", re.I), "RJ"),
    (re.compile(r"\b(madhya\s+pradesh|bhopal|indore|gwalior|jabalpur)\b", re.I), "MP"),
    (re.compile(r"\b(punjab|ludhiana|amritsar|jalandhar|patiala|mohali)\b", re.I), "PB"),
    (re.compile(r"\b(haryana|gurugram|gurgaon|faridabad|panipat|ambala)\b", re.I), "HR"),
    (re.compile(r"\b(bihar|patna|gaya|muzaffarpur|bhagalpur)\b", re.I), "BR"),
    (re.compile(r"\b(jharkhand|ranchi|jamshedpur|dhanbad|bokaro)\b", re.I), "JH"),
    (re.compile(r"\b(chhattisgarh|raipur|bilaspur|bhilai)\b", re.I), "CG"),
    (re.compile(r"\b(uttarakhand|dehradun|haridwar|rishikesh|haldwani)\b", re.I), "UK"),
    (re.compile(r"\b(assam|guwahati|dibrugarh|silchar)\b", re.I), "AS"),
    (re.compile(r"\b(himachal|shimla|manali|dharamshala)\b", re.I), "HP"),
    (re.compile(r"\b(jammu|kashmir|srinagar)\b", re.I), "JK"),
    (re.compile(r"\b(goa|panaji|margao)\b", re.I), "GA"),
    (re.compile(r"\b(chandigarh)\b", re.I), "CH"),
]

HIGHWAY_RE = re.compile(r"\b(nh[\s\-]*\d+|national\s+highway|highway|expressway)\b", re.I)


def resolve_state_emergency(
    *,
    state_code: Optional[str] = None,
    location: Optional[str] = None,
    vehicle_number: Optional[str] = None,
    utterance: Optional[str] = None,
) -> dict[str, object]:
    """
    Resolve the local ambulance & emergency numbers for the caller's Indian state.
    Priority: explicit state_code -> spoken location/utterance -> vehicle RTO state prefix -> India default.
    """
    resolved_code: Optional[str] = None

    if state_code and state_code.upper() in STATE_EMERGENCY_MAP:
        resolved_code = state_code.upper()

    search_text = " ".join(p for p in (location, utterance) if p)
    if not resolved_code and search_text:
        for pat, code in LOCATION_TO_STATE:
            if pat.search(search_text):
                resolved_code = code
                break

    if not resolved_code and vehicle_number:
        m = re.match(r"^\s*([A-Z]{2})\b", vehicle_number.upper())
        if m and m.group(1) in STATE_EMERGENCY_MAP:
            resolved_code = m.group(1)

    info = STATE_EMERGENCY_MAP.get(resolved_code or "", DEFAULT_EMERGENCY)
    on_highway = bool(search_text and HIGHWAY_RE.search(search_text))
    return {
        "state_code": info.state_code,
        "state_name": info.state_name,
        "ambulance_number": info.ambulance_number,
        "service_label": info.service_label,
        "national_emergency": info.national_emergency,
        "highway_helpline": info.highway_helpline,
        "on_highway": on_highway,
    }
