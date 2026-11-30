"""Measure how our synthetic lines differ from real photographed lines (written by the team).

The generator (`uzreader.synth`) only helps if its lines look like the real crops the
model will see. This script computes the same simple image statistics on a sample of
real lines and a sample of synthetic lines, puts them side by side, and flags every
statistic where the synthetic median is far from the real one. Each flag points at a
generator setting to change (see the "knob" column). After changing the generator,
regenerate, re-run this script, and record the new data version in the results table.

All statistics are measured after scaling the line to the model's input height (48 px),
because that is what the model sees:
    text_band    share of the image height taken by the main body of the letters (rows with
                 at least 1/4 of the busiest row's ink, about the x-height). Low = big margins
    px_per_char  image width / number of characters (font width, letter spacing)
    paper        brightness of the background (90th percentile)
    ink          brightness of the text strokes (5th percentile)
    contrast     paper - ink
    uneven_light brightest minus darkest background over 8 vertical strips, / paper
    sharpness    variance of the Laplacian / contrast^2 (low = blurry)
    noise        std of (image - 3x3 median) on background pixels
    ink_cover    ink pixels / pixels inside the text band (stroke weight)

Use only train lines as the real sample. Tuning the generator to val or test photos
would leak them into training.

Usage:
    python scripts/synth_vs_real.py --real data/real/train.tsv --synth data/synth/val/labels.tsv --script latin
Output: experiments/synth_vs_real/<script>/report.md and samples.png
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uzreader.preprocess import sauvola  # noqa: E402
from uzreader.text import normalize, script_of  # noqa: E402

H = 48
STATS = {   # name -> generator setting in src/uzreader/synth.py that moves it
    "text_band": "render_line: pad_top / pad_bot, neighbour-line leak",
    "px_per_char": "fonts (width), data.light_augment horizontal stretch",
    "paper": "_paper: base brightness",
    "ink": "render_line: ink_level",
    "contrast": "_paper base vs ink_level",
    "uneven_light": "_paper gradient, _shadow",
    "sharpness": "render_line: blur / motion blur / low-res probability and strength",
    "noise": "render_line: Gaussian noise std, JPEG quality",
    "ink_cover": "render_line: erode / dilate (ink weight), font weight",
}


def read_rows(tsv: Path, script: str | None) -> list[tuple[Path, str]]:
    rows = []
    for line in tsv.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        text = normalize(parts[1])
        s = parts[3].strip() if len(parts) > 3 and parts[3].strip() else script_of(text)
        if script and s != script:
            continue
        rows.append((tsv.parent / parts[0], text))
    return rows


def to_height(gray: np.ndarray, h: int = H) -> np.ndarray:
    ih, iw = gray.shape
    w = max(int(round(iw * h / max(ih, 1))), 4)
    return cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA if ih > h else cv2.INTER_CUBIC)


def line_stats(gray: np.ndarray, text: str) -> dict[str, float]:
    g = to_height(gray)
    gf = g.astype(np.float32)
    ink_mask = sauvola(g, window=max(15, (H // 2) | 1)) == 0

    rows = ink_mask.mean(1)
    on = np.where(rows > 0.25 * max(rows.max(), 1e-6))[0]
    top, bot = (on[0], on[-1]) if len(on) else (0, H - 1)
    band = ink_mask[top:bot + 1]

    paper = float(np.percentile(gf, 90))
    ink = float(np.percentile(gf, 5))
    contrast = max(paper - ink, 1.0)
    strips = [np.percentile(s, 90) for s in np.array_split(gf, 8, axis=1) if s.size]
    lap = cv2.Laplacian(gf, cv2.CV_32F)
    resid = gf - cv2.medianBlur(g, 3).astype(np.float32)
    bg = ~cv2.dilate(ink_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return {
        "text_band": (bot - top + 1) / H,
        "px_per_char": g.shape[1] / max(len(text), 1),
        "paper": paper,
        "ink": ink,
        "contrast": contrast,
        "uneven_light": (max(strips) - min(strips)) / max(paper, 1.0),
        "sharpness": float(lap.var()) / contrast ** 2,
        "noise": float(resid[bg].std()) if bg.any() else 0.0,
        "ink_cover": float(band.mean()) if band.size else 0.0,
    }


def collect(rows: list[tuple[Path, str]], n: int, rng: random.Random) -> tuple[list[dict], list[np.ndarray]]:
    rows = rng.sample(rows, min(n, len(rows)))
    stats, imgs = [], []
    for path, text in rows:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None or img.size == 0:
            continue
        stats.append(line_stats(img, text))
        imgs.append(img)
    return stats, imgs


def compare(real: list[dict], synth: list[dict]) -> list[dict]:
    """Per statistic: real and synthetic p10 / median / p90, and whether they differ.
    'differs' = the synthetic median lies outside the middle half (p25..p75) of real lines."""
    out = []
    for name, knob in STATS.items():
        r = np.array([s[name] for s in real])
        s = np.array([x[name] for x in synth])
        r25, r75 = np.percentile(r, [25, 75])
        sm = float(np.median(s))
        verdict = "ok" if r25 <= sm <= r75 else ("synth higher" if sm > r75 else "synth lower")
        out.append({"stat": name, "real": np.percentile(r, [10, 50, 90]),
                    "synth": np.percentile(s, [10, 50, 90]), "verdict": verdict, "knob": knob})
    return out


def report_md(table: list[dict], n_real: int, n_synth: int, args) -> str:
    def fmt(v):
        return " / ".join(f"{x:.3g}" for x in v)
    lines = [f"# Synthetic vs real lines ({args.script or 'all scripts'})", "",
             f"Real: {n_real} lines from {', '.join(args.real)}. "
             f"Synthetic: {n_synth} lines from {args.synth}. Seed {args.seed}. "
             f"Values are p10 / median / p90 at {H} px line height.", "",
             "| statistic | real | synthetic | verdict | generator setting |",
             "|---|---|---|---|---|"]
    for row in table:
        mark = "" if row["verdict"] == "ok" else "**"
        lines.append(f"| {row['stat']} | {fmt(row['real'])} | {fmt(row['synth'])} | "
                     f"{mark}{row['verdict']}{mark} | {row['knob']} |")
    lines += ["", "`samples.png`: top block real lines, bottom block synthetic lines, all at the same height."]
    return "\n".join(lines) + "\n"


def montage(real: list[np.ndarray], synth: list[np.ndarray], k: int = 12, width: int = 900) -> np.ndarray:
    def block(imgs):
        rows = []
        for img in imgs[:k]:
            g = to_height(img)[:, :width]
            rows.append(np.pad(g, ((2, 2), (0, width - g.shape[1])), constant_values=255))
        return np.vstack(rows) if rows else np.full((H, width), 255, np.uint8)
    sep = np.zeros((6, width), np.uint8)
    return np.vstack([block(real), sep, block(synth)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--real", nargs="+", default=["data/real/train.tsv"])
    ap.add_argument("--synth", default="data/synth/val/labels.tsv")
    ap.add_argument("--script", choices=["latin", "cyrillic"], default=None)
    ap.add_argument("--n", type=int, default=1500, help="max lines sampled from each side")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: experiments/synth_vs_real/<script or all>")
    args = ap.parse_args(argv)

    if any(Path(p).name == "test.tsv" for p in args.real):
        print("refusing to tune the generator on test.tsv (it must stay unseen)", file=sys.stderr)
        return 1
    real_rows = [r for t in args.real for r in read_rows(Path(t), args.script)]
    synth_rows = read_rows(Path(args.synth), args.script)
    if not real_rows or not synth_rows:
        print(f"no lines: real={len(real_rows)} synthetic={len(synth_rows)}", file=sys.stderr)
        return 1

    rng = random.Random(args.seed)
    real, real_imgs = collect(real_rows, args.n, rng)
    synth, synth_imgs = collect(synth_rows, args.n, rng)
    table = compare(real, synth)

    out = Path(args.out or f"experiments/synth_vs_real/{args.script or 'all'}")
    out.mkdir(parents=True, exist_ok=True)
    md = report_md(table, len(real), len(synth), args)
    (out / "report.md").write_text(md, encoding="utf-8")
    cv2.imwrite(str(out / "samples.png"), montage(real_imgs, synth_imgs))
    print(md)
    print(f"written: {out / 'report.md'}, {out / 'samples.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
