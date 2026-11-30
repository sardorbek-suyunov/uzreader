"""Recognition models, designed and trained from scratch by the team (PyTorch).

Both models read a grayscale text-line image (1 x H x W, H=48) and output, for every
horizontal position (W/4 time steps), a probability distribution over the charset +
CTC blank. No pretrained weights are used.

  CRNN          : CNN (VGG-style) -> 2-layer BiLSTM -> linear      (Shi et al., 2015 idea)
  CNNTransformer: CNN (same)      -> Transformer encoder -> linear
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def conv_bn(cin: int, cout: int, k=3, s=1, p=1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, p, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True))


class Backbone(nn.Module):
    """H=48 -> 1, W -> W/4. Output: (B, C, W/4)."""

    def __init__(self, width: int = 64, height: int = 48, dropout: float = 0.1):
        super().__init__()
        c = [width, width * 2, width * 4, width * 8]
        self.net = nn.Sequential(
            conv_bn(1, c[0]), nn.MaxPool2d(2, 2),                       # H/2,  W/2
            conv_bn(c[0], c[1]), nn.MaxPool2d(2, 2),                    # H/4,  W/4
            conv_bn(c[1], c[2]), conv_bn(c[2], c[2]), nn.MaxPool2d((2, 1), (2, 1)),  # H/8
            conv_bn(c[2], c[3]), conv_bn(c[3], c[3]), nn.MaxPool2d((2, 1), (2, 1)),  # H/16
            nn.Dropout2d(dropout),
        )
        self.out_channels = c[3]
        self.out_h = height // 16

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.net(x)                       # B, C, H/16, W/4
        return f.mean(dim=2)                  # collapse remaining height (3 rows) -> B, C, T


class CRNN(nn.Module):
    def __init__(self, num_classes: int, height: int = 48, cnn_width: int = 64,
                 hidden: int = 256, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.cnn = Backbone(cnn_width, height)
        self.rnn = nn.LSTM(self.cnn.out_channels, hidden, num_layers=layers,
                           bidirectional=True, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x).transpose(1, 2)       # B, T, C
        f, _ = self.rnn(f)
        return self.fc(self.drop(f))          # B, T, classes (logits)


class PositionalEncoding(nn.Module):
    def __init__(self, d: int, max_len: int = 4000):
        super().__init__()
        pos = torch.arange(max_len)[:, None]
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)][None]


class CNNTransformer(nn.Module):
    def __init__(self, num_classes: int, height: int = 48, cnn_width: int = 64,
                 d_model: int = 256, heads: int = 4, layers: int = 4, ff: int = 1024,
                 dropout: float = 0.1):
        super().__init__()
        self.cnn = Backbone(cnn_width, height)
        self.proj = nn.Linear(self.cnn.out_channels, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        f = self.proj(self.cnn(x).transpose(1, 2))
        f = self.encoder(self.pos(f), src_key_padding_mask=pad_mask)
        return self.fc(self.norm(f))


def build_model(name: str, num_classes: int, **kw) -> nn.Module:
    if name == "crnn":
        return CRNN(num_classes, **kw)
    if name in ("ctr", "transformer"):
        return CNNTransformer(num_classes, **kw)
    raise ValueError(name)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------
# CTC label coding (charset index + 1; 0 = blank)
# ---------------------------------------------------------------------------
class CTCCodec:
    def __init__(self, charset: str):
        self.charset = charset
        self.idx = {c: i + 1 for i, c in enumerate(charset)}

    @property
    def num_classes(self) -> int:
        return len(self.charset) + 1

    def encode(self, text: str) -> list[int]:
        return [self.idx[c] for c in text if c in self.idx]

    def decode_greedy(self, logits: torch.Tensor, lengths: torch.Tensor | None = None) -> list[str]:
        """Best path: argmax per step, merge repeats, drop blanks."""
        best = logits.argmax(-1).cpu().numpy()
        out = []
        for b, seq in enumerate(best):
            if lengths is not None:
                seq = seq[: int(lengths[b])]
            chars, prev = [], 0
            for k in seq:
                if k != prev and k != 0:
                    chars.append(self.charset[k - 1])
                prev = k
            out.append("".join(chars))
        return out

    def decode_beam(self, logits: torch.Tensor, lengths: torch.Tensor | None = None,
                    beam: int = 10, lm=None, alpha: float = 0.5, beta: float = 0.0) -> list[str]:
        """Prefix beam search (optionally with a character LM), see decode.py."""
        from .decode import beam_search

        logp = torch.log_softmax(logits.float(), -1).cpu().numpy()
        out = []
        for b, seq in enumerate(logp):
            if lengths is not None:
                seq = seq[: int(lengths[b])]
            out.append(beam_search(seq, self.charset, beam, lm, alpha, beta))
        return out
