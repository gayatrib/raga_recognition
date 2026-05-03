"""
Gradio web interface for Carnatic Raga Recognition.

Usage:
    python -m src.app.gradio_app --checkpoint checkpoints/best_model.pt

Features:
  - Upload audio (mp3, wav, flac, ogg)
  - Top-3 raga predictions with confidence bars
  - Tonic / Sa detection display
  - Attention heatmap: which parts of the recording drove the prediction
  - Raga information panel (aroha/avaroha, thaat, time, mood)
"""

import argparse
import tempfile
from pathlib import Path
from typing import Optional

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


# Lazy-load the recogniser at startup only
_recogniser = None


def get_recogniser(checkpoint_path: str):
    global _recogniser
    if _recogniser is None:
        from src.inference.predict import RagaRecogniser
        _recogniser = RagaRecogniser(checkpoint_path)
    return _recogniser


# ─── Plotting helpers ────────────────────────────────────────────────────────

def plot_confidence_bars(predictions) -> str:
    """Bar chart of top-k raga probabilities. Returns path to temp PNG."""
    ragas = [p.raga for p in predictions]
    probs = [p.probability for p in predictions]

    colours = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D"][:len(ragas)]

    fig, ax = plt.subplots(figsize=(6, 2.5))
    bars = ax.barh(ragas[::-1], probs[::-1], color=colours[::-1], height=0.55)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Confidence", fontsize=10)
    ax.set_title("Top Predictions", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    for bar, prob in zip(bars, probs[::-1]):
        ax.text(
            min(prob + 0.02, 0.95),
            bar.get_y() + bar.get_height() / 2,
            f"{prob:.1%}",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    plt.savefig(tmp.name, dpi=140, bbox_inches="tight")
    plt.close()
    return tmp.name


def plot_attention(
    attn_weights: np.ndarray,
    duration_s: float,
    top_raga: str,
) -> str:
    """
    Render attention weights as a time-axis heatmap.

    High attention = model found these moments most informative for identifying
    the raga. Musically, these often correspond to characteristic phrases.
    """
    fig, ax = plt.subplots(figsize=(9, 1.4))

    times = np.linspace(0, duration_s, len(attn_weights))
    # Smooth for readability
    from scipy.ndimage import gaussian_filter1d
    smooth = gaussian_filter1d(attn_weights.astype(float), sigma=10)
    smooth = (smooth - smooth.min()) / (smooth.max() - smooth.min() + 1e-8)

    ax.imshow(
        smooth[np.newaxis, :],
        aspect="auto",
        cmap="YlOrRd",
        extent=[0, duration_s, 0, 1],
        vmin=0,
        vmax=1,
    )
    ax.set_yticks([])
    ax.set_xlabel("Time (seconds)", fontsize=9)
    ax.set_title(
        f"Attention map — regions most characteristic of {top_raga}",
        fontsize=9,
        fontweight="bold",
    )

    plt.tight_layout()
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    plt.savefig(tmp.name, dpi=140, bbox_inches="tight")
    plt.close()
    return tmp.name


def format_raga_info(raga_name: str) -> str:
    from src.inference.predict import get_raga_info
    info = get_raga_info(raga_name)
    return f"""### {raga_name}

| | |
|---|---|
| **Aroha** | {info['aroha']} |
| **Avaroha** | {info['avaroha']} |
| **Thaat / Mela** | {info['thaat']} |
| **Ideal time** | {info['time']} |
| **Mood (Rasa)** | {info['mood']} |

*{info['notes']}*
"""


# ─── Core prediction function ────────────────────────────────────────────────

def predict_raga(audio_path: str, checkpoint_path: str) -> tuple:
    """
    Run raga recognition. Returns values for all Gradio output components.
    """
    if audio_path is None:
        return (
            "Please upload an audio file.",
            None, None, None, "", ""
        )

    try:
        recogniser = get_recogniser(checkpoint_path)
        result = recogniser.predict(audio_path, top_k=3, return_attention=True)
    except Exception as e:
        err = f"Error during prediction: {e}"
        return err, None, None, None, "", ""

    top = result.top_predictions[0]

    # Summary text
    summary = (
        f"**Predicted Raga: {top.raga}** "
        f"(confidence: {top.probability:.1%})\n\n"
        f"Detected tonic (Sa): **{result.tonic_note}** "
        f"({result.tonic_hz:.1f} Hz)  |  "
        f"Duration analysed: {result.audio_duration_s:.0f}s  |  "
        f"Segments: {result.num_segments_analysed}"
    )

    # Confidence chart
    confidence_fig = plot_confidence_bars(result.top_predictions)

    # Attention map
    attn_fig = None
    if result.attention_weights is not None:
        attn_fig = plot_attention(
            result.attention_weights,
            result.audio_duration_s,
            top.raga,
        )

    # Top-3 text list
    top3_text = "\n".join(
        f"{p.rank}. **{p.raga}** — {p.probability:.1%}"
        for p in result.top_predictions
    )

    # Raga info for top prediction
    raga_info_md = format_raga_info(top.raga)

    return summary, confidence_fig, attn_fig, top3_text, raga_info_md, ""


# ─── Gradio UI ───────────────────────────────────────────────────────────────

DESCRIPTION = """
# 🎵 Carnatic Raga Recogniser

Upload a recording and the model will identify the raga being performed.

**How it works:**
1. Detects the tonic (Sa) to normalise for different performers' shrutis
2. Extracts the pitch melody curve
3. Runs DEEPSRGM (BiLSTM + Attention) trained on CMD-40 dataset
4. Returns top-3 predictions with confidence scores

**Supported:** `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`
"""

EXAMPLES = []  # populate with sample files when you have them


def build_app(checkpoint_path: str) -> gr.Blocks:
    with gr.Blocks(
        title="Carnatic Raga Recogniser",
        theme=gr.themes.Soft(primary_hue="orange"),
        css=".gradio-container {max-width: 900px; margin: auto}",
    ) as app:
        gr.Markdown(DESCRIPTION)

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(
                    label="Upload Audio",
                    type="filepath",
                    sources=["upload", "microphone"],
                )
                submit_btn = gr.Button("🔍 Identify Raga", variant="primary")

            with gr.Column(scale=2):
                summary_out = gr.Markdown(label="Result")
                top3_out = gr.Markdown(label="Top 3 Predictions")

        with gr.Row():
            confidence_img = gr.Image(
                label="Confidence", type="filepath", height=200
            )
            attention_img = gr.Image(
                label="Attention Map", type="filepath", height=200
            )

        raga_info_out = gr.Markdown(label="Raga Information")
        error_out = gr.Textbox(label="Errors", visible=False)

        submit_btn.click(
            fn=lambda audio: predict_raga(audio, checkpoint_path),
            inputs=[audio_input],
            outputs=[
                summary_out,
                confidence_img,
                attention_img,
                top3_out,
                raga_info_out,
                error_out,
            ],
        )

        gr.Markdown(
            "_Model: DEEPSRGM (BiLSTM + Attention) | "
            "Dataset: CMD-40 (Universitat Pompeu Fabra) | "
            "Features: Tonic-normalised pitch curves via compIAM_"
        )

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best_model.pt",
        help="Path to trained model checkpoint",
    )
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public link")
    args = parser.parse_args()

    if not Path(args.checkpoint).exists():
        print(f"Warning: checkpoint not found at {args.checkpoint}")
        print("Run training first: python -m src.training.train")

    app = build_app(args.checkpoint)
    app.launch(server_port=args.port, share=args.share)
