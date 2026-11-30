"""Load a trained recognizer and read text-line images (written by the team).

This is the one entry point other parts of the project use to run our model:
the evaluation script and the web app call `Recognizer`; nothing else should
rebuild models from checkpoints by hand.

    from uzreader.recognize import Recognizer
    rec = Recognizer("runs/E1_crnn_synth/best.pt")                 # greedy decoding
    rec = Recognizer(ckpt, decode="beam", lm="runs/lm/char5.pkl.gz")
    texts = rec([line_img1, line_img2])    # grayscale or BGR uint8 arrays, one line each

Command line (inference only, never trains):
    python -m uzreader.recognize --ckpt runs/E1_crnn_synth/best.pt line1.png line2.png
    python -m uzreader.recognize --ckpt runs/E1_crnn_synth/best.pt --tsv data/real/val.tsv \
        --decode beam --lm runs/lm/char5.pkl.gz --note "beam+LM"

With --tsv it prints CER/WER and the most frequent character confusions, and appends a row
to experiments/decode_results.csv (the decoding comparison table).
"""
from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import budget_batches, read_tsv, resize_line, to_tensor
from .lm import CharNgramLM
from .metrics import OCRScore
from .models import CTCCodec, build_model, count_params
from .preprocess import line_preproc, to_gray


class Recognizer:
    def __init__(self, checkpoint: str | Path, device: str | None = None,
                 decode: str = "greedy", beam: int = 10,
                 lm: str | Path | CharNgramLM | None = None,
                 alpha: float = 0.5, beta: float = 1.0,
                 max_pixels: int = 100_000, max_batch: int = 128):
        if decode not in ("greedy", "beam"):
            raise ValueError(f"decode must be 'greedy' or 'beam', got {decode!r}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(checkpoint, map_location=self.device, weights_only=True)
        cfg = ck["config"]
        self.config = cfg
        self.codec = CTCCodec(cfg["charset"])
        self.height = int(cfg["height"])
        self.preproc = cfg["preproc"]          # must match training
        self.model = build_model(cfg["model"], self.codec.num_classes, **cfg["model_kwargs"])
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.decode, self.beam, self.alpha, self.beta = decode, beam, alpha, beta
        self.lm = CharNgramLM.load(lm) if isinstance(lm, (str, Path)) else lm
        self.max_pixels, self.max_batch = max_pixels, max_batch

    @property
    def num_params(self) -> int:
        return count_params(self.model)

    def prepare(self, img: np.ndarray) -> torch.Tensor:
        gray = to_gray(img)
        gray = line_preproc(gray, self.preproc)
        return to_tensor(resize_line(gray, self.height))

    @torch.no_grad()
    def __call__(self, images: Sequence[np.ndarray]) -> list[str]:
        if not len(images):
            return []
        tensors = [self.prepare(im) for im in images]
        widths = [t.shape[2] for t in tensors]
        order = sorted(range(len(tensors)), key=lambda i: widths[i])
        out: list[str] = [""] * len(tensors)
        for batch in budget_batches(order, widths, self.max_pixels, self.max_batch):
            W = (max(widths[i] for i in batch) + 3) // 4 * 4
            x = torch.full((len(batch), 1, self.height, W), 1.0)     # pad with white
            for k, i in enumerate(batch):
                x[k, :, :, : widths[i]] = tensors[i]
            x = x.to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                enabled=self.device.type == "cuda"):
                logits = self.model(x)
            lens = torch.clamp(torch.tensor([widths[i] for i in batch]) // 4, max=logits.shape[1])
            if self.decode == "greedy":
                texts = self.codec.decode_greedy(logits.float(), lens)
            else:
                texts = self.codec.decode_beam(logits, lens, self.beam, self.lm,
                                               self.alpha, self.beta)
            for i, t in zip(batch, texts):
                out[i] = t
        return out

    def read_file(self, path: str | Path) -> str:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        return self([img])[0]


def evaluate_tsv(rec: Recognizer, tsv: str, chunk: int = 512) -> tuple[OCRScore, float]:
    rows = read_tsv(tsv)
    score = OCRScore()
    t0 = time.time()
    for s in range(0, len(rows), chunk):
        part = rows[s:s + chunk]
        imgs = []
        for path, _ in part:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            imgs.append(img if img is not None else np.full((rec.height, rec.height), 255, np.uint8))
        for (_, ref), hyp in zip(part, rec(imgs)):
            score.add(ref, hyp, track_confusions=True)
    return score, (time.time() - t0) / max(len(rows), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("images", nargs="*", help="line images to read")
    ap.add_argument("--tsv", help="labels.tsv to score instead of reading images")
    ap.add_argument("--decode", default="greedy", choices=["greedy", "beam"])
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--lm", default=None, help="character LM from python -m uzreader.lm")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    if not args.images and not args.tsv:
        ap.error("give line images or --tsv")

    rec = Recognizer(args.ckpt, args.device, args.decode, args.beam, args.lm, args.alpha, args.beta)
    for path in args.images:
        print(f"{path}\t{rec.read_file(path)}")
    if not args.tsv:
        return

    score, sec = evaluate_tsv(rec, args.tsv)
    s = score.summary()
    print("RESULT", s, f"{sec * 1000:.2f} ms/line")
    print("most frequent confusions (ref -> hyp, '' = missing/extra):")
    for (r, h), n in score.confusions.most_common(15):
        print(f"  {r!r:>6} -> {h!r:<6} {n}")

    res = Path("experiments/decode_results.csv")
    res.parent.mkdir(exist_ok=True)
    new = not res.exists()
    with open(res, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "ckpt", "data", "decode", "beam", "lm", "alpha", "beta",
                        "CER", "WER", "line_acc", "ms_per_line", "note"])
        lm_name = args.lm if args.decode == "beam" else ""
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), args.ckpt, args.tsv, args.decode,
                    args.beam if args.decode == "beam" else "", lm_name,
                    args.alpha if lm_name else "", args.beta if lm_name else "",
                    s["CER"], s["WER"], s["line_acc"], round(sec * 1000, 2), args.note])


if __name__ == "__main__":
    main()
