from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from tools.label_page import LabelPage
from uzreader.split import read_labels


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "саҳифа.png"
    image = Image.new("L", (560, 260), 255)
    draw = ImageDraw.Draw(image)
    for y in (34, 110, 182):
        draw.text((45, y), "A printed Uzbek line", fill=0, font=ImageFont.load_default(size=30))
    image.save(path)
    return path


def test_save_skip_resume_and_correct(photo, tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    session = LabelPage.open(photo, "cyr_test_01", "cyrillic", "Shohrux", raw)
    assert len(session.boxes) == 3
    session.save(0, "ў қ ғ ҳ")
    session.hint(1, "split")
    session.skip(1)
    with monkeypatch.context() as patch:
        patch.delattr("tools.label_page.segment_lines")
        session = LabelPage.open(photo, "cyr_test_01", "cyrillic", "Shohrux", raw)
    assert session.next_pending() == 2
    assert session.labels[0] == "ў қ ғ ҳ"
    assert session.hints["1"] == ["split"]
    session.save(0, "Қўлланма")
    session.save(2, "oʻ gʻ o' g‘")
    assert session.next_pending() == 3
    tsv = raw / "cyrillic" / "labels.tsv"
    rows, warnings = read_labels(tsv)
    assert not warnings
    assert [(r.image.name, r.text, r.page_id, r.script, r.labeler) for r in rows] == [
        ("cyr_test_01_01.png", "Қўлланма", "cyr_test_01", "cyrillic", "Shohrux"),
        ("cyr_test_01_03.png", "oʻ gʻ o' g‘", "cyr_test_01", "cyrillic", "Shohrux"),
    ]
    assert all(np.any(np.asarray(Image.open(r.image)) < 128) for r in rows)
    session.skip(0)
    assert len(read_labels(tsv)[0]) == 1
    assert not rows[0].image.exists()


def test_rejects_wrong_script_and_changed_photo(photo, tmp_path):
    raw = tmp_path / "raw"
    with pytest.raises(ValueError, match="page ID"):
        LabelPage.open(photo, "lat_sample", "cyrillic", "Shohrux", raw)
    session = LabelPage.open(photo, "lat_sample", "latin", "Shohrux", raw)
    with pytest.raises(ValueError, match="one line"):
        session.save(0, "first\tsecond")
    photo.write_bytes(b"changed")
    with pytest.raises(ValueError, match="different photo"):
        LabelPage.open(photo, "lat_sample", "latin", "Shohrux", raw)
