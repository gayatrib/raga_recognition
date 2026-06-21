"""
Unit tests for src/data/dataset.py.

Tests pure functions only — no compiam / mirdata dependency needed.
"""

import numpy as np
import pytest

from src.data.dataset import (
    SILENCE_TOKEN,
    SEQUENCE_LENGTH,
    HOP_TRAIN,
    HOP_EVAL,
    normalise_pitch,
    make_segments,
)


# ── normalise_pitch ────────────────────────────────────────────────────────────

class TestNormalisePitch:
    def test_octave_above_tonic_is_one(self):
        freqs = np.array([440.0])
        result = normalise_pitch(freqs, tonic_hz=220.0)
        assert result[0] == pytest.approx(1.0)

    def test_tonic_itself_is_zero(self):
        freqs = np.array([220.0])
        result = normalise_pitch(freqs, tonic_hz=220.0)
        assert result[0] == pytest.approx(0.0)

    def test_unvoiced_frames_become_silence_token(self):
        freqs = np.array([0.0, 220.0, 0.0])
        result = normalise_pitch(freqs, tonic_hz=220.0)
        assert result[0] == SILENCE_TOKEN
        assert result[2] == SILENCE_TOKEN
        assert result[1] == pytest.approx(0.0)

    def test_all_unvoiced_returns_silence_tokens(self):
        freqs = np.zeros(10)
        result = normalise_pitch(freqs, tonic_hz=220.0)
        assert np.all(result == SILENCE_TOKEN)

    def test_zero_tonic_returns_silence_tokens(self):
        freqs = np.array([440.0, 220.0])
        result = normalise_pitch(freqs, tonic_hz=0.0)
        assert np.all(result == SILENCE_TOKEN)

    def test_output_dtype_is_float32(self):
        freqs = np.array([220.0, 440.0])
        result = normalise_pitch(freqs, tonic_hz=220.0)
        assert result.dtype == np.float32

    def test_output_length_matches_input(self):
        freqs = np.random.rand(100) * 400 + 80
        result = normalise_pitch(freqs, tonic_hz=220.0)
        assert len(result) == 100

    def test_fifth_above_tonic_approx_0585(self):
        # Perfect fifth: freq = tonic * 3/2 → log2(1.5) ≈ 0.585
        freqs = np.array([330.0])
        result = normalise_pitch(freqs, tonic_hz=220.0)
        assert result[0] == pytest.approx(np.log2(1.5), abs=1e-4)


# ── make_segments ──────────────────────────────────────────────────────────────

class TestMakeSegments:
    def test_short_input_padded_to_seq_len(self):
        short = np.zeros(100, dtype=np.float32)
        segs = make_segments(short, seq_len=SEQUENCE_LENGTH, hop=HOP_TRAIN)
        assert len(segs) == 1
        assert len(segs[0]) == SEQUENCE_LENGTH

    def test_short_input_padding_is_silence_token(self):
        short = np.ones(50, dtype=np.float32)
        segs = make_segments(short, seq_len=200, hop=100)
        seg = segs[0]
        # First 50 frames should be 1.0, rest should be SILENCE_TOKEN
        np.testing.assert_array_equal(seg[:50], 1.0)
        np.testing.assert_array_equal(seg[50:], SILENCE_TOKEN)

    def test_exact_length_gives_one_segment(self):
        pitch = np.zeros(SEQUENCE_LENGTH, dtype=np.float32)
        segs = make_segments(pitch, seq_len=SEQUENCE_LENGTH, hop=HOP_EVAL)
        assert len(segs) == 1

    def test_double_length_no_overlap_gives_two_segments(self):
        pitch = np.zeros(SEQUENCE_LENGTH * 2, dtype=np.float32)
        segs = make_segments(pitch, seq_len=SEQUENCE_LENGTH, hop=SEQUENCE_LENGTH)
        assert len(segs) == 2

    def test_overlap_gives_more_segments_than_no_overlap(self):
        pitch = np.zeros(SEQUENCE_LENGTH * 3, dtype=np.float32)
        segs_overlap = make_segments(pitch, seq_len=SEQUENCE_LENGTH, hop=HOP_TRAIN)
        segs_no_overlap = make_segments(pitch, seq_len=SEQUENCE_LENGTH, hop=HOP_EVAL)
        assert len(segs_overlap) > len(segs_no_overlap)

    def test_each_segment_has_correct_length(self):
        pitch = np.random.rand(5000).astype(np.float32)
        for seg in make_segments(pitch, seq_len=SEQUENCE_LENGTH, hop=HOP_TRAIN):
            assert len(seg) == SEQUENCE_LENGTH

    def test_segments_are_copies(self):
        pitch = np.ones(SEQUENCE_LENGTH * 2, dtype=np.float32)
        segs = make_segments(pitch, seq_len=SEQUENCE_LENGTH, hop=SEQUENCE_LENGTH)
        segs[0][0] = 99.0
        assert pitch[0] != 99.0
