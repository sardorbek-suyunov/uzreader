"""Write a tiny UNTRAINED checkpoint, to build and test the app before real weights exist.

It has the same format as a training run's best.pt (built like the fixture in
tests/test_recognize.py), so `Recognizer` loads it the normal way. Its random weights read
nothing: the app's output is gibberish, and the app shows a warning banner because the
checkpoint has 0 training steps. Nothing is trained here.

    python -m app.dev_checkpoint                       # -> runs/dev_untrained/best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_OUT = Path("runs/dev_untrained/best.pt")      # runs/**/*.pt is ignored by git


def make_untrained_checkpoint(path: str | Path = DEFAULT_OUT) -> Path:
    import torch

    from uzreader.models import CTCCodec, build_model
    from uzreader.text import CHARSET

    kw = {"height": 48, "cnn_width": 8, "hidden": 16, "layers": 1}
    model = build_model("crnn", CTCCodec(CHARSET).num_classes, **kw)
    config = {"model": "crnn", "model_kwargs": kw, "charset": CHARSET, "height": 48,
              "preproc": "none", "args": {"note": "untrained development checkpoint"}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config, "step": 0, "val": {}}, path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    path = make_untrained_checkpoint(ap.parse_args().out)
    print(f"wrote {path.as_posix()} (untrained: output will be gibberish)")


if __name__ == "__main__":
    main()
