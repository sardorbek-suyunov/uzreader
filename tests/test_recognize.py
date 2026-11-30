"""Recognizer loading/inference with a tiny untrained model (CPU, a second or two)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")

from uzreader.models import CTCCodec, build_model  # noqa: E402
from uzreader.recognize import Recognizer  # noqa: E402
from uzreader.text import CHARSET  # noqa: E402


@pytest.fixture
def tiny_ckpt(tmp_path):
    codec = CTCCodec(CHARSET)
    kw = {"height": 48, "cnn_width": 8, "hidden": 16, "layers": 1}
    model = build_model("crnn", codec.num_classes, **kw)
    config = {"model": "crnn", "model_kwargs": kw, "charset": CHARSET, "height": 48,
              "preproc": "none", "args": {}}
    path = tmp_path / "tiny.pt"
    torch.save({"model": model.state_dict(), "config": config, "step": 0, "val": {}}, path)
    return path


@pytest.mark.parametrize("decode", ["greedy", "beam"])
def test_recognizer_returns_one_string_per_line_in_order(tiny_ckpt, decode):
    rec = Recognizer(tiny_ckpt, device="cpu", decode=decode, beam=3)
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 255, (30, w), dtype=np.uint8) for w in (300, 80, 500)]
    imgs.append(rng.integers(0, 255, (40, 200, 3), dtype=np.uint8))   # BGR input works too
    out = rec(imgs)
    assert len(out) == 4 and all(isinstance(t, str) for t in out)
    assert rec([]) == []
