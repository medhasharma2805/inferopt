"""Model under test: a small TransformerEncoder text classifier.

d_model=256, 4 heads, feed-forward 1024, 4 layers, default sequence length 64, 2-class head.
`enable_nested_tensor=False` keeps execution on dense (padded) tensors, so the cost of a batch depends only on its
shape (batch size x longest sequence), which is what the service-time model assumes.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from inferopt import config

MAX_LEN = 512  # longest sequence the API accepts


class EncoderClassifier(nn.Module):
    def __init__(
        self,
        vocab: int = config.MODEL_VOCAB,
        d_model: int = config.MODEL_D_MODEL,
        n_heads: int = config.MODEL_N_HEADS,
        ff_dim: int = config.MODEL_FF_DIM,
        n_layers: int = config.MODEL_N_LAYERS,
        n_classes: int = config.MODEL_N_CLASSES,
        max_len: int = MAX_LEN,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, tokens: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.embed(tokens) + self.pos(positions)
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        if padding_mask is None:
            pooled = x.mean(dim=1)
        else:  # mean over real (non-padded) positions only
            keep = (~padding_mask).unsqueeze(-1).to(x.dtype)
            pooled = (x * keep).sum(dim=1) / keep.sum(dim=1).clamp_min(1.0)
        return self.head(pooled)


def build_model(seed: int = config.SEED) -> EncoderClassifier:
    """Deterministically initialised model in eval mode (no dropout)."""
    torch.manual_seed(seed)
    return EncoderClassifier().eval()


def make_batch(
    seq_lens: Sequence[int],
    generator: torch.Generator,
    vocab: int = config.MODEL_VOCAB,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Random token ids padded to the longest sequence, plus a padding mask (None when all lengths are equal)."""
    if not seq_lens:
        raise ValueError("empty batch")
    longest = max(seq_lens)
    tokens = torch.randint(1, vocab, (len(seq_lens), longest), generator=generator)
    if min(seq_lens) == longest:
        return tokens, None
    lengths = torch.tensor(seq_lens).unsqueeze(1)
    mask = torch.arange(longest).unsqueeze(0) >= lengths  # True = padding
    tokens = tokens.masked_fill(mask, 0)
    return tokens, mask
