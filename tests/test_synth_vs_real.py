import importlib.util
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

_spec = importlib.util.spec_from_file_location(
    "synth_vs_real", Path(__file__).resolve().parents[1] / "scripts" / "synth_vs_real.py")
svr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(svr)

TEXT = "Bugun havo yaxshi"


def line(margin: int = 6, blur: int = 0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((40 + 2 * margin, 420), 235, np.uint8)
    cv2.putText(img, TEXT, (8, 30 + margin), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 30, 2, cv2.LINE_AA)
    img = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (blur, blur), 0) if blur else img


def test_stats_react_to_blur_and_margin():
    sharp, blurry = svr.line_stats(line(), TEXT), svr.line_stats(line(blur=7), TEXT)
    assert blurry["sharpness"] < sharp["sharpness"]
    tight, loose = svr.line_stats(line(margin=2), TEXT), svr.line_stats(line(margin=40), TEXT)
    assert loose["text_band"] < tight["text_band"]
    assert 150 < sharp["paper"] <= 255 and sharp["ink"] < 120


def write_set(root: Path, **kw) -> Path:
    (root / "img").mkdir(parents=True)
    rows = []
    for i in range(20):
        cv2.imwrite(str(root / f"img/{i}.png"), line(seed=i, **kw))
        rows.append(f"img/{i}.png\t{TEXT}\tp{i}\tlatin")
    (root / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root / "labels.tsv"


def test_report_flags_what_differs(tmp_path):
    real = write_set(tmp_path / "real")
    synth = write_set(tmp_path / "synth", blur=7)
    out = tmp_path / "out"
    assert svr.main(["--real", str(real), "--synth", str(synth), "--script", "latin",
                     "--out", str(out)]) == 0
    md = (out / "report.md").read_text(encoding="utf-8")
    sharp_row = next(l for l in md.splitlines() if l.startswith("| sharpness"))
    assert "synth lower" in sharp_row
    assert (out / "samples.png").is_file()


def test_refuses_test_split(tmp_path):
    t = tmp_path / "test.tsv"
    t.write_text("", encoding="utf-8")
    assert svr.main(["--real", str(t), "--synth", str(t)]) == 1
