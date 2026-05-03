"""
End-to-end inference pipeline for new audio files.

Audio → tonic detection → pitch extraction → normalisation → model → top-3 ragas

Dependencies:
  - compiam (tonic + pitch)
  - torch (model)
  - librosa (audio loading fallback)

The pipeline handles real-world audio where the shruti (tonic) varies by
performer. Without tonic normalisation, the same raga sung in different
keys looks completely different to the model.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.data.dataset import normalise_pitch, make_segments, SEQUENCE_LENGTH
from src.models.deepsrgm import DEEPSRGM, ModelConfig


@dataclass
class RagaPrediction:
    raga: str
    probability: float
    rank: int


@dataclass
class InferenceResult:
    top_predictions: list[RagaPrediction]
    tonic_hz: float
    tonic_note: str       # e.g. "C#4"
    audio_duration_s: float
    num_segments_analysed: int
    attention_weights: Optional[np.ndarray]   # shape (seq_len,) or None


def hz_to_note(freq_hz: float) -> str:
    """Approximate frequency to nearest Western note name (for UI display)."""
    if freq_hz <= 0:
        return "unknown"
    A4 = 440.0
    semitones = 12 * np.log2(freq_hz / A4)
    note_idx = int(round(semitones)) % 12
    octave = 4 + (int(round(semitones)) + 9) // 12
    names = ["A", "A#", "B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#"]
    return f"{names[note_idx]}{octave}"


class RagaRecogniser:
    """
    Loaded once, used many times.

    Args:
        checkpoint_path:  Path to the .pt file saved by train.py
        device:           'cuda', 'cpu', or 'auto'
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "auto",
    ) -> None:
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")   # Apple Silicon GPU
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self._load_model(checkpoint_path)
        self._load_compiam_tools()

    def _load_model(self, checkpoint_path: str) -> None:
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        config = ModelConfig(**ckpt["config"])
        self.model = DEEPSRGM(config).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.raga_to_idx: dict[str, int] = ckpt["raga_to_idx"]
        self.idx_to_raga: dict[int, str] = {v: k for k, v in self.raga_to_idx.items()}
        self.num_classes = len(self.raga_to_idx)

        print(f"Model loaded ({self.num_classes} ragas, "
              f"val_accuracy={ckpt.get('val_accuracy', '?'):.3f})")

    def _load_compiam_tools(self) -> None:
        """
        Load compIAM tonic and pitch tools.
        These require essentia-tensorflow to be installed.
        We import lazily so the rest of the app works without them.
        """
        try:
            from compiam.melody.tonic_identification import TonicIndianMultiPitch
            from compiam.melody.pitch_extraction import Melodia

            self.tonic_tool = TonicIndianMultiPitch()
            self.pitch_tool = Melodia()
            self._compiam_available = True
            print("compIAM tools loaded (tonic + pitch extraction)")
        except ImportError as e:
            print(f"Warning: compIAM tools not available ({e}). "
                  "Install essentia-tensorflow for full inference pipeline.")
            self._compiam_available = False

    def _extract_pitch_compiam(
        self, audio_path: str
    ) -> tuple[np.ndarray, float]:
        """
        Use compIAM's Melodia + TonicIndianMultiPitch for pitch extraction.

        Returns:
            pitch_hz:  1-D array of pitch values in Hz (0 = unvoiced)
            tonic_hz:  detected tonic in Hz
        """
        tonic_hz = self.tonic_tool.extract(audio_path)

        # Melodia returns [[time, freq], ...] at ~100fps
        pitch_data = self.pitch_tool.extract(audio_path)
        pitch_hz = np.array(pitch_data)[:, 1] if len(pitch_data) > 0 else np.array([])

        return pitch_hz, float(tonic_hz)

    def _extract_pitch_librosa(
        self, audio_path: str, hop_length: int = 256
    ) -> tuple[np.ndarray, float]:
        """
        Fallback pitch extraction using librosa's YIN algorithm.

        Less accurate than Melodia (especially for gamaka/meend), but
        works without essentia. Tonic is estimated as the median voiced pitch.
        """
        import librosa

        y, sr = librosa.load(audio_path, sr=22050)
        f0 = librosa.yin(y, fmin=80, fmax=800, hop_length=hop_length)

        # Estimated tonic: we take the strongest peak in the pitch histogram
        voiced = f0[f0 > 0]
        if len(voiced) == 0:
            return f0, 220.0

        # Build log-frequency histogram to find tonic
        log_f0 = np.log2(voiced)
        hist, bin_edges = np.histogram(log_f0, bins=120)
        tonic_log = bin_edges[np.argmax(hist) + 1]
        tonic_hz = 2 ** tonic_log

        return f0, tonic_hz

    @torch.no_grad()
    def predict(
        self,
        audio_path: str,
        top_k: int = 3,
        return_attention: bool = True,
    ) -> InferenceResult:
        """
        Run raga recognition on an audio file.

        Args:
            audio_path:       Path to any audio format librosa can read.
            top_k:            Number of top predictions to return.
            return_attention: If True, include attention weights in result.

        Returns:
            InferenceResult with top-k predictions and metadata.
        """
        audio_path = str(audio_path)

        # --- Step 1: Pitch extraction ---
        if self._compiam_available:
            pitch_hz, tonic_hz = self._extract_pitch_compiam(audio_path)
        else:
            pitch_hz, tonic_hz = self._extract_pitch_librosa(audio_path)

        # Audio duration estimate
        duration_s = len(pitch_hz) / 100.0  # ~100fps from Melodia

        # --- Step 2: Tonic normalisation ---
        pitch_norm = normalise_pitch(pitch_hz, tonic_hz)

        # --- Step 3: Segment into model-compatible chunks ---
        segments = make_segments(pitch_norm, seq_len=SEQUENCE_LENGTH, hop=SEQUENCE_LENGTH)

        # --- Step 4: Model inference on all segments, then aggregate ---
        all_probs = []
        all_attn = []

        for seg in segments:
            x = torch.tensor(seg, dtype=torch.float32, device=self.device)
            x = x.unsqueeze(0).unsqueeze(-1)  # (1, seq_len, 1)

            if return_attention:
                logits, attn = self.model(x, return_attention=True)
                all_attn.append(attn.squeeze(0).cpu().numpy())
            else:
                logits = self.model(x)

            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            all_probs.append(probs)

        # Aggregate: geometric mean of probabilities across segments
        # (more robust than arithmetic mean for classification)
        stacked = np.stack(all_probs, axis=0)  # (n_segs, num_classes)
        log_probs = np.log(stacked + 1e-10)
        agg_log_probs = log_probs.mean(axis=0)
        # Softmax to renormalise
        agg_probs = np.exp(agg_log_probs - agg_log_probs.max())
        agg_probs /= agg_probs.sum()

        # Top-k
        top_k_idx = np.argsort(agg_probs)[::-1][:top_k]
        predictions = [
            RagaPrediction(
                raga=self.idx_to_raga[idx],
                probability=float(agg_probs[idx]),
                rank=rank + 1,
            )
            for rank, idx in enumerate(top_k_idx)
        ]

        # Mean attention weights across segments (for display)
        attn_weights = np.stack(all_attn).mean(axis=0) if all_attn else None

        return InferenceResult(
            top_predictions=predictions,
            tonic_hz=tonic_hz,
            tonic_note=hz_to_note(tonic_hz),
            audio_duration_s=duration_s,
            num_segments_analysed=len(segments),
            attention_weights=attn_weights,
        )


# Raga information dictionary — used by the Gradio app
# Data source: Wikipedia + Bhatkhande system
RAGA_INFO: dict[str, dict] = {
    "Bhairavi": {
        "aroha":    "S R♭ G♭ M P D♭ N♭ Ṡ",
        "avaroha":  "Ṡ N♭ D♭ P M G♭ R♭ S",
        "thaat":    "Bhairavi",
        "time":     "Morning",
        "mood":     "Bhakti, devotion, pathos",
        "notes":    "Uses all flat variants. Often the concluding raga.",
    },
    "Yaman": {
        "aroha":    "S R G M# P D N Ṡ",
        "avaroha":  "Ṡ N D P M# G R S",
        "thaat":    "Kalyan",
        "time":     "Evening",
        "mood":     "Romance, beauty, longing",
        "notes":    "Defined by the teevra (sharp) Madhyam.",
    },
    "Bhimpalasi": {
        "aroha":    "S G♭ M P N♭ Ṡ",
        "avaroha":  "Ṡ N♭ D P M G♭ R S",
        "thaat":    "Kafi",
        "time":     "Afternoon",
        "mood":     "Longing, love in separation",
        "notes":    "Pentatonic ascent, full descent.",
    },
    # Carnatic ragas in CMD
    "Todi": {
        "aroha":    "S R♭ G♭ M# P D♭ N Ṡ",
        "avaroha":  "Ṡ N D♭ P M# G♭ R♭ S",
        "thaat":    "Todi",
        "time":     "Morning",
        "mood":     "Serious, profound",
        "notes":    "Rich gamaka (ornaments) on Ga and Ni.",
    },
    "Kalyani": {
        "aroha":    "S R G M# P D N Ṡ",
        "avaroha":  "Ṡ N D P M# G R S",
        "thaat":    "Kalyan",
        "time":     "Evening",
        "mood":     "Serene, devotional",
        "notes":    "Equivalent of Yaman in Carnatic system.",
    },
}


def get_raga_info(raga_name: str) -> dict:
    """Return information dict for a raga, with a fallback for unknown ragas."""
    # Try exact match, then case-insensitive
    if raga_name in RAGA_INFO:
        return RAGA_INFO[raga_name]
    for k, v in RAGA_INFO.items():
        if k.lower() == raga_name.lower():
            return v
    return {
        "aroha": "—",
        "avaroha": "—",
        "thaat": "—",
        "time": "—",
        "mood": "—",
        "notes": "Detailed information not yet in database.",
    }
