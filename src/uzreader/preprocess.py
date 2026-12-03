"""Image preprocessing for phone photos of printed pages (written by the team).

Pipeline (page level):  to_gray -> remove_shadows -> deskew -> [binarize] -> segment_lines
Line level variants used in the experiments (`line_preproc`):
    none   : raw grayscale
    norm   : shadow / illumination removal + contrast stretch
    binary : norm + Sauvola binarization

OpenCV is used only for basic operations (resize, blur, morphology, rotation).
Deskew (projection-profile search) and Sauvola thresholding are implemented here.
"""
from __future__ import annotations

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def limit_size(img: np.ndarray, max_side: int = 2500) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


# ---------------------------------------------------------------------------
# Illumination / shadow removal
# ---------------------------------------------------------------------------
def remove_shadows(gray: np.ndarray, kernel_frac: float = 0.03) -> np.ndarray:
    """Estimate the paper background (text removed by a morphological closing +
    median blur) and divide it out. Shadows and lamp gradients become flat white."""
    h, w = gray.shape
    k = max(int(min(h, w) * kernel_frac) | 1, 7)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.medianBlur(bg, k if k < 255 else 255)
    norm = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1) * 255
    norm = np.clip(norm, 0, 255)
    return contrast_stretch(norm.astype(np.uint8))


def contrast_stretch(gray: np.ndarray, lo_pct: float = 1, hi_pct: float = 99) -> np.ndarray:
    lo, hi = np.percentile(gray, [lo_pct, hi_pct])
    if hi - lo < 10:
        return gray
    out = (gray.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Binarization
# ---------------------------------------------------------------------------
def sauvola(gray: np.ndarray, window: int = 25, k: float = 0.2, r: float = 128.0) -> np.ndarray:
    """Sauvola local threshold T = m * (1 + k * (s / r - 1)), with mean m and std s of
    a window around every pixel computed in O(1) per pixel from integral images.
    Returns uint8 image: text = 0 (black), background = 255."""
    g = gray.astype(np.float64)
    h, w = g.shape
    window = max(3, window | 1)
    pad = window // 2
    gp = np.pad(g, pad + 1, mode="reflect")
    I1 = gp.cumsum(0).cumsum(1)
    I2 = (gp ** 2).cumsum(0).cumsum(1)

    def box(I):
        a = I[window:window + h, window:window + w]
        b = I[:h, window:window + w]
        c = I[window:window + h, :w]
        d = I[:h, :w]
        return a - b - c + d

    n = window * window
    mean = box(I1) / n
    var = np.maximum(box(I2) / n - mean ** 2, 0)
    T = mean * (1 + k * (np.sqrt(var) / r - 1))
    return np.where(g > T, 255, 0).astype(np.uint8)


def otsu(gray: np.ndarray) -> np.ndarray:
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return b


# ---------------------------------------------------------------------------
# Deskew
# ---------------------------------------------------------------------------
def estimate_skew(binary: np.ndarray, max_angle: float = 10.0, step: float = 0.25) -> float:
    """Rotate the (downscaled) ink mask over candidate angles; the correct angle makes
    text lines horizontal, which maximises the variance of the row-sum profile."""
    ink = (binary < 128).astype(np.uint8) * 255
    h, w = ink.shape
    s = 800 / max(h, w)
    if s < 1:
        ink = cv2.resize(ink, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    h, w = ink.shape
    center = (w / 2, h / 2)

    def score(a: float) -> float:
        M = cv2.getRotationMatrix2D(center, a, 1.0)
        rot = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_NEAREST)
        prof = rot.sum(1, dtype=np.float64)
        return float(np.var(prof))

    coarse = np.arange(-max_angle, max_angle + 1e-6, 1.0)
    best = max(coarse, key=score)
    fine = np.arange(best - 1, best + 1 + 1e-6, step)
    return float(max(fine, key=score))


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 1e-3:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    border = 255 if img.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


# ---------------------------------------------------------------------------
# Page-level pipeline
# ---------------------------------------------------------------------------
def preprocess_page(img: np.ndarray, deskew: bool = True) -> dict:
    """Returns every intermediate image so the app can show before/after."""
    gray = limit_size(to_gray(img))
    flat = remove_shadows(gray)
    binary = sauvola(flat, window=max(15, (min(flat.shape) // 60) | 1))
    angle = estimate_skew(binary) if deskew else 0.0
    if angle:
        gray, flat, binary = rotate(gray, angle), rotate(flat, angle), rotate(binary, angle)
        binary = np.where(binary > 127, 255, 0).astype(np.uint8)
    return {"gray": gray, "flat": flat, "binary": binary, "angle": angle}


def _runs(active: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open intervals of consecutive true values."""
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return [(int(start), int(stop)) for start, stop in zip(edges[::2], edges[1::2])]


def segment_lines(page: dict) -> list[dict]:
    """Return {'crop', 'box'} records in reading order.

    Boxes are half-open (x0, y0, x1, y1) in deskewed page coordinates.
    Read top to bottom per column, left column first on a clear two-column page.
    """
    flat = page["flat"]
    ink = page["binary"] < 128
    width = ink.shape[1]
    columns = [(0, width)]
    # A clear gutter is wide, nearly central, and empty for the full page.
    for left, right in sorted(_runs(~ink.any(axis=0)), key=lambda gap: gap[0] - gap[1]):
        mid = (left + right) // 2
        if right - left < width * 0.05 or not 0.33 * width < mid < 0.67 * width:
            continue
        lhs, rhs = _line_boxes(ink[:, :mid]), _line_boxes(ink[:, mid:])
        if (len(lhs) >= 3 and len(rhs) >= 3
                and min(lhs[-1][3], rhs[-1][3]) > max(lhs[0][1], rhs[0][1])):
            columns = [(0, mid), (mid, width)]
            break

    result = []
    for offset, right in columns:
        for x0, y0, x1, y1 in _line_boxes(ink[:, offset:right]):
            x0, x1 = x0 + offset, x1 + offset
            result.append({"crop": flat[y0:y1, x0:x1].copy(), "box": (x0, y0, x1, y1)})
    return result


def _line_boxes(ink: np.ndarray) -> list[tuple[int, int, int, int]]:
    height, width = ink.shape
    profile = ink.sum(axis=1)
    radius = height // 300
    window = 2 * radius + 1
    smooth = np.convolve(profile, np.ones(window) / window, mode="same")
    bands = [(top, bottom) for top, bottom in _runs(smooth >= max(2, width * 0.002))
             if bottom - top >= max(2, height * 0.004)]
    if not bands:
        return []

    typical_height = float(np.median([bottom - top for top, bottom in bands]))
    bands = [part for top, bottom in bands
             for part in _split_tall_band(smooth, top, bottom, typical_height)]

    result = []
    for index, (top, bottom) in enumerate(bands):
        rows, columns = np.nonzero(ink[top:bottom])
        if not len(rows):
            continue
        margin = max(1, round((bottom - top) * 0.12))
        x0, x1 = max(0, int(columns.min()) - margin), min(width, int(columns.max()) + 1 + margin)
        y0, y1 = max(0, top - margin), min(height, bottom + margin)
        if index:
            y0 = max(y0, (bands[index - 1][1] + top) // 2)
        if index + 1 < len(bands):
            y1 = min(y1, (bottom + bands[index + 1][0]) // 2)
        result.append((x0, y0, x1, y1))
    return result


def _split_tall_band(profile: np.ndarray, top: int, bottom: int,
                     typical_height: float) -> list[tuple[int, int]]:
    """Split unusually tall bands only where two ink peaks flank a deep valley."""
    if bottom - top < 1.65 * typical_height:
        return [(top, bottom)]
    minimum_part = max(2, round(0.55 * typical_height))
    start, stop = top + minimum_part, bottom - minimum_part
    if start > stop:
        return [(top, bottom)]
    cut = start + int(np.argmin(profile[start:stop + 1]))
    shoulder = min(profile[top:cut].max(), profile[cut:bottom].max())
    if profile[cut] >= 0.45 * shoulder:
        return [(top, bottom)]
    return (_split_tall_band(profile, top, cut, typical_height)
            + _split_tall_band(profile, cut, bottom, typical_height))


# ---------------------------------------------------------------------------
# Line-level preprocessing (applied to every crop before recognition)
# ---------------------------------------------------------------------------
def line_preproc(gray: np.ndarray, mode: str = "none") -> np.ndarray:
    if mode == "none":
        return gray
    flat = remove_shadows(gray, kernel_frac=0.5)
    if mode == "norm":
        return flat
    if mode == "binary":
        return sauvola(flat, window=max(15, (gray.shape[0] // 2) | 1))
    raise ValueError(mode)
