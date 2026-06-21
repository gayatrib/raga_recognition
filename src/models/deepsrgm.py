"""
DEEPSRGM: Deep Sequence Raga Grading Model.

Based on:
  Madhusudhan & Chowdhary, "DEEPSRGM — Sequence Classification and Ranking
  in Indian Classical Music with Deep Learning", ISMIR 2019.

Differences from the original paper:
  - Added a multi-head self-attention layer between the BiLSTM and classifier.
    Attention lets the model up-weight characteristic phrases (sancaram) and
    down-weight unvoiced/tabla sections.
  - Bidirectional LSTM (original used unidirectional) to capture both the
    aroha (ascent) and avaroha (descent) patterns that define a raga.
  - Dropout added for regularisation given CMD's small size per raga.
  - Layer normalisation instead of batch norm (more stable with variable
    sequence lengths).

Input shape:  (batch, seq_len, 1)  — single pitch feature per time step
Output shape: (batch, num_ragas)   — logits over raga classes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class ModelConfig:
    input_size: int = 1          # single pitch value per time step
    hidden_size: int = 256       # LSTM hidden units (per direction)
    num_layers: int = 2          # stacked LSTM layers
    num_heads: int = 8           # attention heads
    num_classes: int = 40        # CMD has 40 ragas
    dropout: float = 0.3
    bidirectional: bool = True


class AttentionLayer(nn.Module):
    """
    Dot-product multi-head self-attention over the LSTM's time steps.

    The model learns which time segments (e.g. characteristic phrases)
    are most informative for raga classification. The output is a
    weighted average of LSTM hidden states.
    """

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0, (
            f"hidden_dim {hidden_dim} must be divisible by num_heads {num_heads}"
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, hidden_dim)
            key_padding_mask: (batch, seq_len) boolean mask — True = ignore

        Returns:
            out:     (batch, hidden_dim) — attention-pooled representation
            weights: (batch, seq_len)    — attention weight per time step
        """
        # Self-attention: query = key = value = x
        attn_out, attn_weights = self.attn(
            x, x, x, key_padding_mask=key_padding_mask
        )
        attn_out = self.norm(attn_out + x)  # residual + layer norm

        # Mean-pool over time → single vector per recording
        out = attn_out.mean(dim=1)

        # Collapse multi-head weights to a single weight per time step
        # attn_weights shape: (batch, seq_len, seq_len) — we take the row mean
        weights = attn_weights.mean(dim=1)  # (batch, seq_len)

        return out, weights


class DEEPSRGM(nn.Module):
    """
    Raga classifier: BiLSTM + multi-head attention + MLP head.
    """

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        if config is None:
            config = ModelConfig()
        self.config = config

        num_directions = 2 if config.bidirectional else 1
        lstm_out_dim = config.hidden_size * num_directions

        # Input projection (keeps model flexible if we add features later)
        self.input_proj = nn.Linear(config.input_size, config.hidden_size)
        self.input_norm = nn.LayerNorm(config.hidden_size)

        # BiLSTM stack
        self.lstm = nn.LSTM(
            input_size=config.hidden_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )

        # Attention
        self.attention = AttentionLayer(
            hidden_dim=lstm_out_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
        )

        # Classifier head: two-layer MLP
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(256, config.num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                # Set forget gate bias to 1 (helps with long sequences)
                n = param.size(0)
                param.data[n // 4 : n // 2].fill_(1.0)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x:                (batch, seq_len, input_size)
            return_attention: if True, also return attention weights

        Returns:
            logits:  (batch, num_classes)
            weights: (batch, seq_len)  — only if return_attention=True
        """
        # Build silence mask: frames where pitch == SILENCE_TOKEN (-5.0)
        # Shape: (batch, seq_len)
        silence_mask = (x.squeeze(-1) < -4.9)

        # If every frame is masked for a batch item, unmask frame 0 to prevent
        # NaN from all-masked MultiheadAttention softmax (0/0 → NaN).
        all_masked = silence_mask.all(dim=1)   # (batch,)
        if all_masked.any():
            silence_mask = silence_mask.clone()
            silence_mask[all_masked, 0] = False

        # Project input
        x = self.input_proj(x)       # (batch, seq_len, hidden_size)
        x = self.input_norm(x)

        # BiLSTM
        lstm_out, _ = self.lstm(x)   # (batch, seq_len, lstm_out_dim)

        # Attention with silence masking
        attended, attn_weights = self.attention(lstm_out, key_padding_mask=silence_mask)

        # Classify
        logits = self.classifier(attended)  # (batch, num_classes)

        if return_attention:
            return logits, attn_weights
        return logits

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(num_classes: int = 40, **kwargs) -> DEEPSRGM:
    """Convenience factory — pass any ModelConfig fields as kwargs."""
    config = ModelConfig(num_classes=num_classes, **kwargs)
    return DEEPSRGM(config)
