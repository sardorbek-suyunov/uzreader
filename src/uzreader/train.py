"""Train a recognizer from scratch with CTC loss.

Examples
    # E1: CRNN on synthetic only
    python -m uzreader.train --name crnn_synth --model crnn \
        --train data/synth/train/labels.tsv --val data/synth/val/labels.tsv

    # E2: synthetic + our real lines (30% of every batch is real)
    python -m uzreader.train --name crnn_mix --model crnn \
        --train data/synth/train/labels.tsv:0.7 data/real/train.tsv:0.3 \
        --val data/real/val.tsv --init runs/crnn_synth/best.pt

Every run writes runs/<name>/{best.pt,last.pt,log.csv,config.json} and appends one row
to experiments/results.csv (the comparison table for the report).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import BucketBatchSampler, LineDataset, SequentialBuckets, collate, read_tsv
from .metrics import OCRScore
from .models import CTCCodec, build_model, count_params
from .text import CHARSET


def parse_sources(specs: list[str]) -> list[tuple[str, float]]:
    out = []
    for s in specs:
        if ":" in s and s.rsplit(":", 1)[1].replace(".", "", 1).isdigit():
            p, w = s.rsplit(":", 1)
            out.append((p, float(w)))
        else:
            out.append((s, 1.0))
    return out


def output_lengths(model, widths: torch.Tensor, T: int) -> torch.Tensor:
    return torch.clamp(widths // 4, max=T)


@torch.no_grad()
def evaluate(model, loader, codec, device, max_batches: int | None = None, confusions=False):
    model.eval()
    score = OCRScore()
    examples = []
    t0, n = time.time(), 0
    for bi, (x, _, _, widths, texts) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        lens = output_lengths(model, widths, logits.shape[1])
        preds = codec.decode_greedy(logits.float(), lens)
        for ref, hyp in zip(texts, preds):
            score.add(ref, hyp, track_confusions=confusions)
            if len(examples) < 8 and ref != hyp:
                examples.append((ref, hyp))
        n += len(texts)
    model.train()
    return score, examples, (time.time() - t0) / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="crnn", choices=["crnn", "ctr"])
    ap.add_argument("--train", nargs="+", required=True, help="tsv[:weight] ...")
    ap.add_argument("--val", required=True)
    ap.add_argument("--height", type=int, default=48)
    ap.add_argument("--preproc", default="none", choices=["none", "norm", "binary"])
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch-chars", type=int, default=2400,
                    help="padded characters per batch (~64 lines of 37 chars)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--cnn-width", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256, help="LSTM hidden / transformer d_model")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--init", default=None, help="checkpoint to fine-tune from")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="", help="free text for the results table")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    codec = CTCCodec(CHARSET)

    # ---------------- data
    sources = parse_sources(args.train)
    all_rows, groups = [], []
    for path, w in sources:
        rows = read_tsv(path)
        groups.append((len(all_rows), len(rows), w))
        all_rows += rows
        print(f"train source {path}: {len(rows)} lines, weight {w}")
    train_ds = LineDataset(all_rows, codec, args.height, args.preproc, augment=True)
    if len(train_ds) != len(all_rows):  # rows with empty labels were dropped; recompute groups
        raise SystemExit("some training labels are empty after charset filtering — clean the tsv")
    val_ds = LineDataset(read_tsv(args.val), codec, args.height, args.preproc)
    print(f"val {args.val}: {len(val_ds)} lines")

    widths = [train_ds.approx_width(i) for i in range(len(train_ds))]
    sampler = BucketBatchSampler(widths, args.batch_chars, args.steps, groups, args.seed)
    train_dl = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate,
                          num_workers=args.workers, pin_memory=True, persistent_workers=True)
    val_dl = DataLoader(val_ds, batch_sampler=SequentialBuckets(
        [val_ds.approx_width(i) for i in range(len(val_ds))], args.batch_chars * 2),
        collate_fn=collate, num_workers=4)

    # ---------------- model
    kw = dict(height=args.height, cnn_width=args.cnn_width)
    if args.model == "crnn":
        kw.update(hidden=args.hidden, layers=args.layers)
    else:
        kw.update(d_model=args.hidden, layers=args.layers, ff=args.hidden * 4)
    model = build_model(args.model, codec.num_classes, **kw).to(device)
    model = model.to(memory_format=torch.channels_last)   # ~15% faster convs on tensor cores
    if args.init:
        ck = torch.load(args.init, map_location=device)
        model.load_state_dict(ck["model"])
        print("initialized from", args.init)
    n_params = count_params(model)
    print(f"{args.model}: {n_params / 1e6:.2f}M parameters")

    config = {"model": args.model, "model_kwargs": kw, "charset": CHARSET,
              "height": args.height, "preproc": args.preproc, "args": vars(args)}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = min(1000, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s / args.steps, 1))))

    log = open(out / "log.csv", "w", newline="", encoding="utf-8")
    logw = csv.writer(log)
    logw.writerow(["step", "train_loss", "val_cer", "val_wer", "lr", "elapsed_s"])

    best_cer, t0, run_loss = float("inf"), time.time(), 0.0
    model.train()
    for step, (x, targets, tlen, widths_b, _) in enumerate(itertools.islice(train_dl, args.steps), 1):
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        logp = F.log_softmax(logits.float(), -1).transpose(0, 1)      # T, B, C
        ilen = output_lengths(model, widths_b, logp.shape[0])
        loss = F.ctc_loss(logp, targets, ilen, tlen, blank=0, zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        run_loss = 0.98 * run_loss + 0.02 * loss.item() if step > 1 else loss.item()

        if step % 100 == 0:
            print(f"step {step:6d}  loss {run_loss:.3f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{(time.time() - t0) / step:.3f}s/step", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            score, ex, _ = evaluate(model, val_dl, codec, device)
            s = score.summary()
            print(f"  VAL step {step}: {s}")
            for r, h in ex[:3]:
                print(f"    ref: {r}\n    hyp: {h}")
            logw.writerow([step, round(run_loss, 4), s["CER"], s["WER"],
                           sched.get_last_lr()[0], round(time.time() - t0)])
            log.flush()
            ck = {"model": model.state_dict(), "config": config, "step": step, "val": s}
            torch.save(ck, out / "last.pt")
            if s["CER"] < best_cer:
                best_cer = s["CER"]
                torch.save(ck, out / "best.pt")

    # final full evaluation of the best checkpoint
    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
    score, _, sec_per_line = evaluate(model, val_dl, codec, device)
    s = score.summary()
    size_mb = (out / "best.pt").stat().st_size / 1e6
    res = Path("experiments/results.csv")
    res.parent.mkdir(exist_ok=True)
    new = not res.exists()
    with open(res, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "name", "model", "params_M", "train", "val", "preproc", "steps",
                        "val_CER", "val_WER", "ms_per_line", "size_MB", "note"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), args.name, args.model,
                    round(n_params / 1e6, 2), " ".join(args.train), args.val, args.preproc,
                    args.steps, s["CER"], s["WER"], round(sec_per_line * 1000, 2),
                    round(size_mb, 1), args.note])
    print("FINAL", s, f"{sec_per_line * 1000:.2f} ms/line (batched)", f"{size_mb:.1f} MB")


if __name__ == "__main__":
    main()
