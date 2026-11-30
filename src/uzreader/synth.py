"""Synthetic Uzbek text-line generator (written by the team).

Renders a sentence fragment with a random font, then degrades it to look like a
phone photo of a printed page: paper texture, uneven light / shadow, ink weight,
slight rotation + perspective, blur, noise, JPEG artifacts, low resolution.

Usage:
    python -m uzreader.synth --n 200000 --out data/synth/train
    python -m uzreader.synth --n 5000 --out data/synth/val --seed 1
"""
from __future__ import annotations

import argparse
import math
import random
import re
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .text import OKINA, TUTUQ, latin_to_cyrillic, normalize

ROOT = Path(__file__).resolve().parents[2]
SYSTEM_FONT_DIRS = ["/usr/share/fonts", "/usr/local/share/fonts", "C:/Windows/Fonts",
                    "/Library/Fonts", "/System/Library/Fonts"]
REQUIRED = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" \
           "абвгдежзийклмнопрстуфхчшъьэюяўқғҳЎҚҒҲ" + "«»—"
# ʻ / ʼ are drawn with whatever look-alike the font has (books print oʻ as o' or o‘ too)
OKINA_LOOKS = [OKINA, "\u2018", "'", "\u2019", "`"]
TUTUQ_LOOKS = [TUTUQ, "\u2019", "'"]
SKIP_FONT_WORDS = ("Emoji", "Symbol", "Math", "Mono", "Nerd", "Hair", "Thin", "CJK",
                   "Condensed", "Compressed", "Icons", "Awesome")


def usable_fonts(dirs: list[str] | None = None) -> list[str]:
    """All fonts (project fonts/ first, then system) that contain every required glyph."""
    from fontTools.ttLib import TTFont  # lazy: only needed when generating data

    dirs = dirs or [str(ROOT / "fonts")] + SYSTEM_FONT_DIRS
    found: list[str] = []
    for d in dirs:
        p = Path(d)
        if not p.exists():
            continue
        for f in sorted(list(p.rglob("*.ttf")) + list(p.rglob("*.otf"))):
            if any(w.lower() in f.name.lower() for w in SKIP_FONT_WORDS):
                continue
            try:
                cmap = TTFont(f, lazy=True, fontNumber=0).getBestCmap() or {}
            except Exception:
                continue
            if all(ord(c) in cmap for c in REQUIRED) and any(ord(c) in cmap for c in "'\u2019"):
                found.append(str(f))
    # one entry per file name (system and project may both have DejaVu)
    uniq = {Path(f).name: f for f in reversed(found)}
    return sorted(uniq.values())


def font_family(path: str) -> str:
    return re.split(r"[-\[.]", Path(path).stem)[0].replace("Display", "").replace("Book", "")


@lru_cache(maxsize=512)
def _cmap(path: str) -> frozenset[int]:
    from fontTools.ttLib import TTFont
    return frozenset((TTFont(path, lazy=True, fontNumber=0).getBestCmap() or {}).keys())


def visual_text(text: str, font_path: str, rng: np.random.Generator) -> str:
    """Replace canonical ʻ/ʼ by a glyph the font has; one style per line, like real print."""
    cmap = _cmap(font_path)
    ok = [c for c in OKINA_LOOKS if ord(c) in cmap]
    tu = [c for c in TUTUQ_LOOKS if ord(c) in cmap]
    o, t = ok[int(rng.integers(len(ok)))], tu[int(rng.integers(len(tu)))]
    return text.replace(OKINA, o).replace(TUTUQ, t)


# ---------------------------------------------------------------------------
# Text sampling
# ---------------------------------------------------------------------------
class TextSampler:
    def __init__(self, corpus_dir: Path, rng: random.Random, cyr_ratio: float = 0.5):
        self.rng = rng
        self.cyr_ratio = cyr_ratio
        self.lat = (corpus_dir / "sentences_latin.txt").read_text(encoding="utf-8").splitlines()
        cyr_file = corpus_dir / "sentences_cyrillic.txt"
        self.cyr = cyr_file.read_text(encoding="utf-8").splitlines() if cyr_file.exists() else []

    def sample(self) -> str:
        r = self.rng
        cyr = r.random() < self.cyr_ratio
        if cyr and self.cyr and r.random() < 0.7:
            s = r.choice(self.cyr)              # real Cyrillic sentence
        else:
            s = r.choice(self.lat)
            if cyr:
                s = latin_to_cyrillic(s)        # transliterated -> more Cyrillic variety
        words = s.split()
        target = r.choice([r.randint(3, 20), r.randint(20, 55), r.randint(40, 75)])
        start = r.randrange(len(words))
        out: list[str] = []
        for w in words[start:] + words[:start]:
            if sum(map(len, out)) + len(out) + len(w) > target and out:
                break
            out.append(w)
        text = " ".join(out)
        u = r.random()
        if u < 0.04:
            text = text.upper()                 # headings
        elif u < 0.06:
            text = f"{r.randint(1, 999)}. {text}"   # numbered lists / page numbers
        elif u < 0.08 and len(text) > 6:
            text = f"«{text}»"
        elif u < 0.12:
            text = text + "-"                   # hyphenated line end, very common in books
        return normalize(text)


# ---------------------------------------------------------------------------
# Rendering + degradation
# ---------------------------------------------------------------------------
@lru_cache(maxsize=512)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _paper(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = rng.uniform(170, 250)
    img = np.full((h, w), base, np.float32)
    # low-frequency texture (paper fibres / uneven tone)
    small = rng.normal(0, rng.uniform(2, 10), (max(h // 8, 2), max(w // 8, 2))).astype(np.float32)
    img += cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    # linear illumination gradient (lamp on one side)
    gx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    gy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    ang = rng.uniform(0, 2 * math.pi)
    img += (math.cos(ang) * gx + math.sin(ang) * gy) * rng.uniform(-40, 40)
    return img


def _shadow(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Soft dark band, like the shadow of a hand or a phone."""
    h, w = img.shape
    mask = np.zeros((h, w), np.float32)
    x0 = rng.integers(-w // 2, w)
    pts = np.array([[x0, 0], [x0 + rng.integers(w // 6, w), 0],
                    [x0 + rng.integers(w // 6, w) + rng.integers(-w // 4, w // 4), h],
                    [x0 + rng.integers(-w // 4, w // 4), h]], np.int32)
    cv2.fillPoly(mask, [pts], 1.0)
    k = int(max(h, w) * rng.uniform(0.05, 0.3)) | 1
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    return img * (1 - mask * rng.uniform(0.2, 0.6))


def render_line(text: str, font_path: str, rng: np.random.Generator) -> np.ndarray:
    text = visual_text(text, font_path, rng)
    size = int(rng.integers(24, 56))
    font = _font(font_path, size)
    left, top, right, bottom = font.getbbox(text)
    asc, desc = font.getmetrics()
    pad_x = int(rng.integers(2, 20))
    pad_top = int(rng.integers(0, max(size // 3, 1)))
    pad_bot = int(rng.integers(0, max(size // 3, 1)))
    w = right - left + 2 * pad_x
    h = asc + desc + pad_top + pad_bot
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    draw.text((pad_x - left, pad_top), text, font=font, fill=255)
    # parts of the neighbouring lines above/below (line segmentation is never perfect)
    if rng.random() < 0.3:
        other = "".join(rng.permutation(list(text)))
        line_h = asc + desc
        vis = int(rng.integers(2, max(size // 4, 3)))          # how many px leak in
        if rng.random() < 0.5:   # descenders of the line above
            draw.text((pad_x - left + int(rng.integers(-30, 30)), vis - line_h), other, font=font, fill=255)
        else:                    # ascenders/caps of the line below
            draw.text((pad_x - left + int(rng.integers(-30, 30)), h - vis), other, font=font, fill=255)
    ink = np.asarray(canvas, np.float32) / 255.0

    # ink weight: thinner (faded print) or thicker (ink spread)
    r = rng.random()
    if r < 0.2:
        ink = cv2.erode(ink, np.ones((2, 2), np.uint8))
    elif r < 0.4:
        ink = cv2.dilate(ink, np.ones((2, 2), np.uint8))

    paper = _paper(h, w, rng)
    ink_level = rng.uniform(0, 90)
    img = paper * (1 - ink) + ink_level * ink
    if rng.random() < 0.35:
        img = _shadow(img, rng)

    # geometry: small rotation + perspective (phone not parallel to page)
    if rng.random() < 0.7:
        m = 0.04 * h
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + rng.uniform(-m, m, (4, 2)).astype(np.float32)
        ang = rng.uniform(-1.5, 1.5)
        rot = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        dst = cv2.transform(dst[None], rot)[0].astype(np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # optics + sensor
    r = rng.random()
    if r < 0.4:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), rng.uniform(0.3, 1.4))
    elif r < 0.55:
        k = int(rng.integers(3, 7))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
        img = cv2.filter2D(img, -1, kernel / max(kernel.sum(), 1e-6))
    if rng.random() < 0.5:   # low resolution capture
        f = rng.uniform(0.4, 0.9)
        small = cv2.resize(img, (max(int(w * f), 8), max(int(h * f), 8)), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    img = img + rng.normal(0, rng.uniform(0, 12), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        q = int(rng.integers(30, 95))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if rng.random() < 0.1:
        img = 255 - img if rng.random() < 0.1 else img   # rare inverted text (captions)
    return img


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
_W: dict = {}


def _init(corpus: str, fonts: list[str], cyr_ratio: float, seed: int) -> None:
    _W["fonts"] = fonts
    _W["corpus"] = Path(corpus)
    _W["cyr_ratio"] = cyr_ratio
    _W["seed"] = seed
    groups: dict[str, list[str]] = {}
    for f in fonts:
        groups.setdefault(font_family(f), []).append(f)
    _W["families"] = list(groups.values())


def _job(idx: int) -> tuple[str, str] | None:
    if "sampler" not in _W:
        _W["sampler"] = TextSampler(_W["corpus"], random.Random(_W["seed"] * 1_000_003 + idx),
                                    _W["cyr_ratio"])
    rng = np.random.default_rng(_W["seed"] * 1_000_003 + idx)
    sampler: TextSampler = _W["sampler"]
    sampler.rng.seed(_W["seed"] * 1_000_003 + idx)
    text = sampler.sample()
    if not text:
        return None
    fams = _W["families"]                      # uniform over families, then over files
    fam = fams[int(rng.integers(len(fams)))]
    font = fam[int(rng.integers(len(fam)))]
    try:
        img = render_line(text, font, rng)
    except Exception:
        return None
    # store at fixed height 64 to keep the dataset small; the loader rescales anyway
    h, w = img.shape
    nw = max(int(w * 64 / h), 8)
    img = cv2.resize(img, (nw, 64), interpolation=cv2.INTER_AREA)
    name = f"{idx:07d}.png"
    cv2.imwrite(str(_W["out"] / name), img)
    return name, text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--out", default="data/synth/train")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--cyr-ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    fonts = usable_fonts()
    fams = sorted({font_family(f) for f in fonts})
    print(f"{len(fonts)} usable font files in {len(fams)} families: {', '.join(fams)}")
    _W["out"] = out / "img"

    from tqdm import tqdm
    workers = args.workers or max(1, (__import__("os").cpu_count() or 2) - 2)
    rows = []
    with Pool(workers, initializer=_init_with_out,
              initargs=(args.corpus, fonts, args.cyr_ratio, args.seed, str(out / "img"))) as pool:
        for res in tqdm(pool.imap_unordered(_job, range(args.n), chunksize=64), total=args.n):
            if res:
                rows.append(res)
    rows.sort()
    with open(out / "labels.tsv", "w", encoding="utf-8") as f:
        for name, text in rows:
            f.write(f"img/{name}\t{text}\n")
    (out / "fonts.txt").write_text("\n".join(fonts) + "\n")
    print(f"wrote {len(rows)} lines to {out}")


def _init_with_out(corpus, fonts, cyr_ratio, seed, out):
    _init(corpus, fonts, cyr_ratio, seed)
    _W["out"] = Path(out)


if __name__ == "__main__":
    main()
