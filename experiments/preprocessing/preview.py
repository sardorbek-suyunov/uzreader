"""Export preprocessing stages for the report. Reused (disclosed): Pillow, NumPy."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from uzreader.preprocess import preprocess_page, segment_lines


def save_stages(photo: Path, out: Path) -> int:
    with Image.open(photo) as image:
        original = ImageOps.exif_transpose(image).convert("RGB")
    page = preprocess_page(np.asarray(original.convert("L")))
    lines = segment_lines(page)
    boxed = Image.fromarray(page["gray"]).convert("RGB")
    draw = ImageDraw.Draw(boxed)
    stroke = max(1, round(max(boxed.size) * 0.0015))
    for line in lines:
        x0, y0, x1, y1 = line["box"]
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(225, 35, 45), width=stroke)

    out.mkdir(parents=True, exist_ok=True)
    original.thumbnail((2500, 2500))
    original.save(out / "01-original.png")
    Image.fromarray(page["flat"]).save(out / "02-flat.png")
    Image.fromarray(page["binary"]).save(out / "03-binary.png")
    boxed.save(out / "04-boxes.png")
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    args = parser.parse_args()
    out = Path("experiments/preprocessing/output") / args.photo.stem
    count = save_stages(args.photo, out)
    print(f"{count} lines. Saved report images to {out}")


if __name__ == "__main__":
    main()
