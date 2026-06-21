"""
Unit tests for src/inference/predict.py.

Tests pure utility functions — no audio files or model checkpoint needed.
"""

import numpy as np
import pytest

from src.inference.predict import hz_to_note, get_raga_info, RAGA_INFO


# ── hz_to_note ─────────────────────────────────────────────────────────────────

class TestHzToNote:
    def test_a4_is_440hz(self):
        assert hz_to_note(440.0) == "A4"

    def test_a5_is_880hz(self):
        assert hz_to_note(880.0) == "A5"

    def test_a3_is_220hz(self):
        assert hz_to_note(220.0) == "A3"

    def test_middle_c_approx(self):
        # C4 ≈ 261.63 Hz
        note = hz_to_note(261.63)
        assert note.startswith("C")

    def test_zero_or_negative_returns_unknown(self):
        assert hz_to_note(0.0) == "unknown"
        assert hz_to_note(-10.0) == "unknown"

    def test_returns_string(self):
        assert isinstance(hz_to_note(440.0), str)

    def test_octave_number_in_result(self):
        note = hz_to_note(440.0)
        assert any(c.isdigit() for c in note)


# ── get_raga_info ──────────────────────────────────────────────────────────────

class TestGetRagaInfo:
    def test_known_raga_returns_info(self):
        info = get_raga_info("Bhairavi")
        assert info["aroha"] != "—"
        assert "thaat" in info
        assert "mood" in info

    def test_case_insensitive_lookup(self):
        info_lower = get_raga_info("bhairavi")
        info_normal = get_raga_info("Bhairavi")
        assert info_lower == info_normal

    def test_unknown_raga_returns_fallback(self):
        info = get_raga_info("NonExistentRaga12345")
        assert info["aroha"] == "—"
        assert "not yet in database" in info["notes"]

    def test_all_known_ragas_have_required_keys(self):
        required = {"aroha", "avaroha", "thaat", "time", "mood", "notes"}
        for raga_name in RAGA_INFO:
            info = get_raga_info(raga_name)
            assert required.issubset(info.keys()), f"Missing keys for {raga_name}"

    def test_yaman_has_sharp_madhyam(self):
        info = get_raga_info("Yaman")
        assert "M#" in info["aroha"] or "teevra" in info["notes"].lower()

    def test_returns_dict(self):
        assert isinstance(get_raga_info("Todi"), dict)
