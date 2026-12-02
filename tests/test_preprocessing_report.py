import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.preprocessing.preview import save_stages


def test_report_stages(tmp_path):
    photo = tmp_path / "page.png"
    page = Image.new("RGB", (420, 200), "white")
    draw = ImageDraw.Draw(page)
    for y in (20, 75, 130):
        draw.text((20, y), "Printed Uzbek text", fill="black", font=ImageFont.load_default(size=28))
    page.save(photo)
    out = tmp_path / "report"
    assert save_stages(photo, out) == 3
    assert {p.name for p in out.iterdir()} == {"01-original.png", "02-flat.png",
                                               "03-binary.png", "04-boxes.png"}
    with Image.open(out / "04-boxes.png") as boxes, Image.open(out / "02-flat.png") as flat:
        assert boxes.size == flat.size
        assert np.any(np.all(np.asarray(boxes) == (225, 35, 45), axis=2))
