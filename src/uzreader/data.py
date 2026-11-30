"""Line-image datasets.

Every dataset is a folder with `labels.tsv`:   <relative image path> \t <text>
(real data may have extra columns: page_id, script, labeler — they are ignored here).
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .models import CTCCodec
from .preprocess import line_preproc
from .text import normalize

MAX_WIDTH = 2000


def read_tsv(path: str | Path) -> list[tuple[str, str]]:
    path = Path(path)
    root = path.parent
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        rows.append((str(root / parts[0]), normalize(parts[1])))
    return rows


def resize_line(gray: np.ndarray, height: int) -> np.ndarray:
    h, w = gray.shape[:2]
    nw = int(round(w * height / max(h, 1)))
    nw = min(max(nw, height // 2), MAX_WIDTH)
    return cv2.resize(gray, (nw, height), interpolation=cv2.INTER_AREA if h > height else cv2.INTER_CUBIC)


def to_tensor(gray: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(gray.astype(np.float32) / 127.5 - 1.0)[None]  # 1,H,W in [-1,1]


def light_augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Cheap on-the-fly augmentation (on top of the generator's degradations)."""
    h, w = img.shape
    if rng.random() < 0.5:                                  # horizontal stretch
        img = cv2.resize(img, (max(int(w * rng.uniform(0.8, 1.2)), 8), h))
    if rng.random() < 0.3:                                  # crop/pad vertically a bit
        d = int(h * rng.uniform(-0.08, 0.08))
        if d > 0:
            img = cv2.copyMakeBorder(img, d, d, 0, 0, cv2.BORDER_REPLICATE)
        elif d < 0 and h + 2 * d > 8:
            img = img[-d: h + d]
    if rng.random() < 0.2:
        img = 255 - img if rng.random() < 0.05 else cv2.GaussianBlur(img, (3, 3), 0)
    return img


class LineDataset(Dataset):
    def __init__(self, rows: list[tuple[str, str]], codec: CTCCodec, height: int = 48,
                 preproc: str = "none", augment: bool = False):
        self.rows = [r for r in rows if codec.encode(r[1])]
        self.codec, self.height, self.preproc, self.augment = codec, height, preproc, augment
        self._widths: list[int] | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def approx_width(self, i: int) -> int:
        # label length is a good proxy for image width, avoids opening 300k files
        return len(self.rows[i][1])

    def __getitem__(self, i: int):
        path, text = self.rows[i]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.full((self.height, self.height), 255, np.uint8)
        img = line_preproc(img, self.preproc)
        if self.augment:
            img = light_augment(img, random.Random())
        img = resize_line(img, self.height)
        return to_tensor(img), torch.tensor(self.codec.encode(text), dtype=torch.long), text


def collate(batch):
    imgs, labels, texts = zip(*batch)
    h = imgs[0].shape[1]
    W = max(i.shape[2] for i in imgs)
    W = (W + 3) // 4 * 4
    x = torch.full((len(imgs), 1, h, W), 1.0)               # pad with white
    widths = []
    for k, im in enumerate(imgs):
        x[k, :, :, : im.shape[2]] = im
        widths.append(im.shape[2])
    targets = torch.cat(labels)
    target_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
    return x, targets, target_lengths, torch.tensor(widths), list(texts)


def budget_batches(order: list[int], widths: list[int], max_chars: int, max_bs: int) -> list[list[int]]:
    """Split a length-sorted index list into batches whose padded size (count x longest)
    stays under a budget: many short lines or a few long ones per batch, so GPU memory
    use is roughly constant."""
    batches, cur, longest = [], [], 0
    for i in order:
        w = max(widths[i], 1)
        if cur and (max(longest, w) * (len(cur) + 1) > max_chars or len(cur) >= max_bs):
            batches.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, w)
    if cur:
        batches.append(cur)
    return batches


class BucketBatchSampler(Sampler):
    """Random batches of similar-length lines (little padding = little wasted GPU work).

    `groups` is a list of (dataset_offset, length, weight): lets us mix real and
    synthetic data with a chosen ratio, e.g. 30% real although real data is 100x smaller."""

    def __init__(self, widths: list[int], max_chars: int, steps: int,
                 groups: list[tuple[int, int, float]], seed: int = 0, max_bs: int = 256):
        self.widths, self.max_chars, self.steps, self.max_bs = widths, max_chars, steps, max_bs
        self.groups = groups
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        weights = [g[2] for g in self.groups]
        produced = 0
        while produced < self.steps:
            idx = []
            for _ in range(4000):
                off, n, _ = self.rng.choices(self.groups, weights)[0]
                idx.append(off + self.rng.randrange(n))
            idx.sort(key=lambda i: self.widths[i])
            batches = budget_batches(idx, self.widths, self.max_chars, self.max_bs)
            self.rng.shuffle(batches)
            for b in batches[: self.steps - produced]:
                produced += 1
                yield b


class SequentialBuckets(Sampler):
    """Deterministic, length-sorted batches for evaluation."""

    def __init__(self, widths: list[int], max_chars: int = 6000, max_bs: int = 256):
        order = sorted(range(len(widths)), key=lambda i: widths[i])
        self.batches = budget_batches(order, widths, max_chars, max_bs)

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)
