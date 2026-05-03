# Carnatic Raga Recognition System — Phase 1

DEEPSRGM (BiLSTM + Attention) trained on CMD-40 with a Gradio web interface.

## Architecture

```
Audio file
    │
    ▼
TonicIndianMultiPitch (compIAM)   ← detects Sa / tonic
    │
    ▼
Melodia pitch extractor (compIAM)  ← extracts dominant melody
    │
    ▼
Tonic normalisation                ← log2(freq / tonic), unvoiced → -5.0
    │
    ▼
Segment into 15s chunks (SEQUENCE_LENGTH = 1500 frames @ ~100fps)
    │
    ▼
DEEPSRGM
  ├── Linear projection → LayerNorm
  ├── 2-layer Bidirectional LSTM (hidden=256 per direction)
  ├── Multi-head Self-Attention (8 heads) with silence masking
  └── MLP classifier → 40 raga logits
    │
    ▼
Geometric-mean aggregation across segments
    │
    ▼
Top-3 predictions + confidence + attention map
```

## Setup

### Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA (recommended; CPU works but training is slow)
- ~5 GB free disk space (for dataset features + model)
-  data/cmd needs to be downloaded separately via python src/data/download.py

### Install

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# essentia-tensorflow (needed for compIAM tonic + pitch tools)
# NOTE: essentia has platform-specific wheels. If pip install fails:
# see https://essentia.upf.edu/installing.html
pip install essentia-tensorflow
```

### Download CMD Features

```bash
# Downloads pitch-curve features (~200MB) from Zenodo (no login needed)
python -m src.data.download

# Verify the dataset
python -c "
from src.data.download import verify_dataset
from pathlib import Path
verify_dataset(Path('data/cmd/features'))
"
```

Expected output:
```
Dataset summary:
  Total ragas: 40
  Total recordings: 480
  Recordings per raga (min/max): 12/12
```

## Training

```bash
python -m src.training.train \
    --features_dir data/cmd/features \
    --checkpoint_dir checkpoints \
    --epochs 60 \
    --batch_size 64 \
    --lr 1e-3
```

**Expected training time:** ~25–40 min on an RTX 3070 or better.

**Expected results on CMD-40 test set:**
| Metric | Expected |
|---|---|
| Top-1 accuracy | 72–82% |
| Top-3 accuracy | 88–94% |
| Macro F1 | 0.70–0.80 |

These are realistic estimates. The paper reports 95%+ but that used a
different, larger Dunya corpus — CMD-40 has only 12 recordings per raga
which is a hard constraint.

After training, inspect outputs:
```bash
# Confusion matrix (most useful — shows which ragas get confused)
open checkpoints/confusion_matrix.png

# Training curves
python -c "
from src.training.evaluate import plot_training_history
plot_training_history('checkpoints/training_history.json', 'checkpoints/curves.png')
"
```

## Running the App

```bash
python -m src.app.gradio_app --checkpoint checkpoints/best_model.pt
# Open http://localhost:7860

# To share publicly (creates a temporary URL):
python -m src.app.gradio_app --checkpoint checkpoints/best_model.pt --share
```

## Quick Inference (Python API)

```python
from src.inference.predict import RagaRecogniser

rec = RagaRecogniser("checkpoints/best_model.pt")
result = rec.predict("my_recording.mp3")

for pred in result.top_predictions:
    print(f"{pred.rank}. {pred.raga}: {pred.probability:.1%}")

print(f"Tonic detected: {result.tonic_note} ({result.tonic_hz:.1f} Hz)")
```

## Project Structure

```
carnatic_raga/
├── requirements.txt
├── README.md
├── data/
│   └── cmd/
│       └── features/      ← extracted here by download.py
├── checkpoints/
│   ├── best_model.pt      ← saved by train.py
│   ├── raga_to_idx.json
│   ├── confusion_matrix.png
│   └── training_history.json
├── src/
│   ├── data/
│   │   ├── download.py    ← Zenodo downloader + verifier
│   │   └── dataset.py     ← PyTorch Dataset, normalisation, segmentation
│   ├── models/
│   │   └── deepsrgm.py    ← BiLSTM + Attention model
│   ├── training/
│   │   ├── train.py       ← Training loop, early stopping, checkpointing
│   │   └── evaluate.py    ← Accuracy, F1, confusion matrix
│   ├── inference/
│   │   └── predict.py     ← End-to-end pipeline: audio → predictions
│   └── app/
│       └── gradio_app.py  ← Gradio web interface
└── notebooks/
    └── exploration.ipynb  ← (coming: dataset analysis notebook)
```

## Known Limitations

1. **40-raga scope:** The CMD dataset covers 40 ragas. Ragas outside this
   set will be misclassified as the most similar available raga.

2. **Gamaka sensitivity:** Melodia pitch extraction works reasonably well
   but can struggle with fast ornaments (gamaka). FTANetCarnatic (compIAM)
   is more accurate but slower — swap it in predict.py if needed.

3. **Polyphonic audio:** The model assumes a single dominant melody. 
   Ensemble recordings (with violin doubling the vocalist) generally work;
   heavily percussive sections (thani avarthanam) may degrade accuracy.

4. **Short clips:** Clips under 30 seconds give fewer segments to aggregate
   over, reducing confidence. Best results on 2+ minute recordings.

## Phase 2 Roadmap

- Build data pipeline for Natesan 172-raga dataset
- Fine-tune on combined CMD + expanded set
- Add FTANetCarnatic as pitch extractor option
- Export model to ONNX for faster inference
