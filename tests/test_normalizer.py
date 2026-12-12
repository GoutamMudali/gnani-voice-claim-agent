from app.normalizer import (
    apply_voice_correction,
    extract_amount_inr,
    extract_policy_number,
    extract_time_hint,
    extract_vehicle_number,
    spell_for_voice_readback,
)


def test_extract_vehicle_number_spoken_and_compact():
    assert extract_vehicle_number("My bike is K A zero five M X four three two one") == "KA 05 MX 4321"
    assert extract_vehicle_number("KA05MK4321") == "KA 05 MK 4321"
    assert extract_vehicle_number("M H twelve S Y nine zero one two") == "MH 12 SY 9012"
    assert extract_vehicle_number("TN 09 double Z double four one zero") == "TN 09 ZZ 4410"


def test_extract_policy_number_variations():
    assert extract_policy_number("Policy number is P O L dash 2026 dash 1001") == "POL-2026-1001"
    assert extract_policy_number("Policy POL 2026 1002, vehicle KA 05 MX 4321") == "POL-2026-1002"
    assert extract_policy_number("POL20261001") == "POL-2026-1001"
    assert extract_policy_number("MOT-2026-4412") == "MOT-2026-4412"
    assert extract_policy_number("MOT-KA-104922") == "MOT-KA-104922"


def test_apply_voice_correction_hinglish_and_english():
    assert apply_voice_correction("KA 05 MX 4321", "nahi, MX nahi, MK") == "KA 05 MK 4321"
    assert apply_voice_correction("KA 05 MX 4321", "not MX, MK") == "KA 05 MK 4321"
    assert apply_voice_correction("KA 05 MX 4321", "MX ki jagah MK") == "KA 05 MK 4321"
    assert apply_voice_correction("POL-2026-1001", "change 1001 to 1002") == "POL-2026-1002"


def test_extract_amount_and_time():
    assert extract_amount_inr("damage is around das hazaar") == "₹10,000"
    assert extract_amount_inr("estimate 15k rupees") == "₹15,000"
    assert extract_time_hint("signal pe around 9:40 pe hua") == "9:40"
    assert spell_for_voice_readback("KA 05 MX 4321") == "K A, 0 5, M X, 4 3 2 1"
