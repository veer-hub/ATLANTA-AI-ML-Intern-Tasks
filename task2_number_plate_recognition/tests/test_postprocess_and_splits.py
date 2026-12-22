"""Unit tests for Indian HSRP/BH-Series post-processing and zero-leakage splits."""

from __future__ import annotations

import pytest

from src.data.splits import assert_zero_leakage, is_valid_plate_label, normalize_plate_label
from src.ocr.postprocess import INDIAN_STATE_CODES, format_and_validate_plate


def test_all_36_indian_states_present():
    assert len(INDIAN_STATE_CODES) == 36
    for code in ("DL", "MH", "KA", "TN", "UP", "GJ", "TG", "LA", "WB"):
        assert code in INDIAN_STATE_CODES


def test_valid_hsrp_and_ind_prefix_strip():
    r = format_and_validate_plate("IND MH-12-DE-1434")
    assert r.is_valid is True
    assert r.format_type == "INDIAN_HSRP"
    assert r.final_text == "MH12DE1434"
    assert r.display_text == "MH 12 DE 1434"
    assert r.state_code == "MH"


def test_hsrp_confusion_correction():
    # O->0 in RTO & tail, 1->I not in state, 5->S in series, 8->B in series
    r = format_and_validate_plate("MH1O8E14S4")
    assert r.format_type == "INDIAN_HSRP"
    assert r.final_text == "MH10BE1454"
    assert r.corrected is True


def test_bh_series_validation_and_correction():
    r = format_and_validate_plate("24BH1234AB")
    assert r.is_valid is True
    assert r.format_type == "INDIAN_BH"
    assert r.display_text == "24 BH 1234 AB"
    assert r.state_code == "BH"

    r2 = format_and_validate_plate("248H12O4AB")
    assert r2.format_type == "INDIAN_BH"
    assert r2.final_text == "24BH1204AB"
    assert r2.corrected is True


def test_international_generic_fallback_preserved():
    r = format_and_validate_plate("ABC 1234")
    assert r.format_type == "GENERIC"
    assert r.final_text == "ABC1234"
    assert r.is_valid is True
    assert r.corrected is False


def test_grammar_disabled_skips_coercion():
    r = format_and_validate_plate("MH1O8E14S4", enable_indian_grammar=False)
    assert r.final_text == "MH1O8E14S4"
    assert r.format_type == "GENERIC"


def test_zero_leakage_assertion():
    stats = assert_zero_leakage(["a", "b"], ["c"], ["d"], ["e"])
    assert stats["train_val_overlap"] == 0
    assert stats["train_test_overlap"] == 0
    assert stats["val_test_overlap"] == 0

    with pytest.raises(AssertionError):
        assert_zero_leakage(["a", "b"], ["b", "c"], ["d"])

    with pytest.raises(AssertionError):
        assert_zero_leakage(["a"], ["c"], ["d"], ["a"])


def test_label_normalization():
    assert normalize_plate_label("ka-01 ab 9999!") == "KA01AB9999"
    assert is_valid_plate_label("MH12AB1234") is True
    assert is_valid_plate_label("A1") is False
