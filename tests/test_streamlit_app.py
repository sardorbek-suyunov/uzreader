"""Public web app (deploy/streamlit), with a tiny untrained checkpoint (gibberish text, real pipeline)."""
import importlib.util
import io
import threading
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

pytest.importorskip("torch")
pytest.importorskip("streamlit")

from app.dev_checkpoint import make_untrained_checkpoint  # noqa: E402
from app.server import load_recognizer  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "deploy" / "streamlit" / "streamlit_app.py"


def load_app_module():
    spec = importlib.util.spec_from_file_location("uzreader_streamlit_app", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)          # main() runs only under `streamlit run`
    return module


web = load_app_module()


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return make_untrained_checkpoint(tmp_path_factory.mktemp("ckpt") / "best.pt")


@pytest.fixture(scope="module")
def reader(ckpt):
    recognizer, _ = load_recognizer(ckpt, device="cpu")
    return recognizer, threading.Lock()


def page_with_three_lines() -> Image.Image:
    page = Image.new("L", (460, 230), 255)
    draw = ImageDraw.Draw(page)
    for x, y in [(32, 22), (46, 82), (35, 149)]:
        draw.text((x, y), "A printed Uzbek line", fill=0, font=ImageFont.load_default(size=24))
    return page


def encode(image: Image.Image, fmt: str = "PNG", **kw) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=fmt, **kw)
    return buf.getvalue()


def test_model_download_is_checked_and_kept(tmp_path):
    import hashlib

    release = tmp_path / "release" / "best.pt"
    release.parent.mkdir()
    release.write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()
    cache = tmp_path / "cache"

    path = web.fetch_model(release.as_uri(), good, cache)
    assert path.read_bytes() == b"weights"
    release.unlink()                                  # second call: the kept copy, no download
    assert web.fetch_model(release.as_uri(), good, cache) == path

    release.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="SHA-256"):
        web.fetch_model(release.as_uri(), "0" * 64, cache)
    assert sorted(p.name for p in cache.iterdir()) == [path.name]     # nothing half-written left


def test_a_photo_is_one_page_with_one_text_line_per_found_line(reader):
    result = web.read_document(encode(page_with_three_lines()), *reader)
    assert result["kind"] == "image" and result["page_count"] == 1
    (page,) = result["pages"]
    assert page["lines"] == 3 and result["text"] == page["text"]
    assert list(page["images"]) == list(web.STEPS)
    assert page["images"]["Lines"].shape[2] == 3


def test_pdf_pages_are_read_in_order_and_cut_at_max_pdf_pages(reader, monkeypatch):
    pytest.importorskip("pypdfium2")
    page = page_with_three_lines()
    data = encode(page, "PDF", save_all=True, append_images=[page, page], resolution=72)
    calls = []
    monkeypatch.setattr(web, "MAX_PDF_PAGES", 2)
    result = web.read_document(data, *reader, progress=lambda done, total: calls.append((done, total)))
    assert result["kind"] == "pdf" and result["page_count"] == 3 and len(result["pages"]) == 2
    assert calls == [(0, 2), (1, 2)]
    assert result["text"] == "\n\n".join(p["text"] for p in result["pages"])


def test_bad_files_get_the_same_readable_error_as_the_local_app(reader):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as err:
        web.read_document(b"not an image", *reader)
    assert "JPG or PNG" in err.value.detail


def test_script_switch_keeps_lines():
    assert web.in_script("Salom\ndunyo", "Cyrillic") == "Салом\nдунё"
    assert web.in_script("Салом\nдунё", "Latin") == "Salom\ndunyo"
    assert web.in_script("as read", "As read") == "as read"


def test_page_starts_with_the_convert_button_disabled(ckpt, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("UZREADER_CKPT", str(ckpt))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "UzReader"
    (button,) = [b for b in at.button if b.label == "Convert to text"]
    assert button.disabled
