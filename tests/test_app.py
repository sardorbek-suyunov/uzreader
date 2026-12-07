"""Demo web app, with a tiny untrained checkpoint (its text is gibberish; the pipeline is real)."""
import io

import pytest
from PIL import Image, ImageDraw, ImageFont

pytest.importorskip("torch")
pytest.importorskip("httpx")            # FastAPI's TestClient needs it (dev extra)
from fastapi.testclient import TestClient  # noqa: E402

from app.dev_checkpoint import make_untrained_checkpoint  # noqa: E402
from app.server import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    ckpt = make_untrained_checkpoint(tmp_path_factory.mktemp("ckpt") / "best.pt")
    return TestClient(create_app(ckpt, device="cpu", max_upload_mb=1))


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


def test_page_and_model_info(client):
    page = client.get("/").text
    assert "UzReader" in page and "Convert to text" in page and "application/pdf" in page
    assert client.get("/static/app.js").status_code == 200
    info = client.get("/api/info").json()
    assert info["untrained"] and info["model"] == "crnn" and info["decode"] == "greedy"
    assert info["max_upload_mb"] == 1 and info["max_pdf_pages"] >= 1


def test_read_returns_one_text_per_line_and_the_preprocessing_images(client):
    r = client.post("/api/read", files={"photo": ("page.png", encode(page_with_three_lines()), "image/png")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["lines"]) == 3
    assert d["text"] == "\n".join(line["text"] for line in d["lines"])
    assert set(d["images"]) == {"gray", "flat", "binary", "lines"}
    assert d["images"]["binary"].startswith("data:image/png;base64,")
    assert set(d["ms"]) == {"preprocess", "segment", "recognize"}


def test_phone_rotation_is_applied_like_the_labeling_tool(client):
    # Stored sideways with EXIF orientation 6 ("rotate 90° clockwise to view"), as phones do.
    sideways = page_with_three_lines().transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[0x0112] = 6
    data = encode(sideways, "JPEG", quality=95, exif=exif)
    d = client.post("/api/read", files={"photo": ("phone.jpg", data, "image/jpeg")}).json()
    assert d["size"] == [460, 230] and len(d["lines"]) == 3


def test_bad_uploads_get_a_readable_error(client):
    r = client.post("/api/read", files={"photo": ("notes.txt", b"not an image", "text/plain")})
    assert r.status_code == 400 and "JPG or PNG" in r.json()["detail"]
    big = b"\xff" * 1_000_001
    assert client.post("/api/read", files={"photo": ("big.jpg", big, "image/jpeg")}).status_code == 413


def pdf_of(*pages: Image.Image) -> bytes:
    # resolution=72: one image pixel becomes one PDF point, so a page is 460 x 230 pt.
    return encode(pages[0], "PDF", save_all=True, append_images=list(pages[1:]), resolution=72)


def test_pdf_pages_go_through_the_same_steps_as_a_photo(client):
    pytest.importorskip("pypdfium2")
    data = pdf_of(page_with_three_lines(), page_with_three_lines())
    r = client.post("/api/read", files={"photo": ("scan.pdf", data, "application/pdf")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["kind"] == "pdf" and d["page_count"] == 2 and len(d["pages"]) == 2
    assert [line["page"] for line in d["lines"]] == [1, 1, 1, 2, 2, 2]
    assert d["text"] == "\n\n".join(page["text"] for page in d["pages"])
    assert set(d["pages"][1]["images"]) == {"gray", "flat", "binary", "lines"}
    # Rendered so that the long side is PDF_SIDE pixels, the size preprocessing works at.
    assert max(d["pages"][0]["size"]) == 2500


def test_long_pdfs_are_cut_at_max_pdf_pages(client, monkeypatch):
    pytest.importorskip("pypdfium2")
    monkeypatch.setattr("app.server.MAX_PDF_PAGES", 1)
    data = pdf_of(page_with_three_lines(), page_with_three_lines())
    d = client.post("/api/read", files={"photo": ("scan.pdf", data, "application/pdf")}).json()
    assert d["page_count"] == 2 and len(d["pages"]) == 1


def test_broken_pdf_gets_a_readable_error(client):
    pytest.importorskip("pypdfium2")
    r = client.post("/api/read", files={"photo": ("broken.pdf", b"%PDF-1.4\nnot really", "application/pdf")})
    assert r.status_code == 400 and "PDF" in r.json()["detail"]


def test_cyrillic_to_latin(client):
    r = client.post("/api/latin", json={"text": "Ўзбек тили\nҚишлоқ хўжалиги"})
    assert r.json()["text"] == "Oʻzbek tili\nQishloq xoʻjaligi"


def test_latin_to_cyrillic(client):
    r = client.post("/api/cyrillic", json={"text": "Oʻzbek tili\nQishloq xoʻjaligi"})
    assert r.json()["text"] == "Ўзбек тили\nҚишлоқ хўжалиги"


def test_hosted_mode_is_reported_to_the_page(client, tmp_path):
    assert client.get("/api/info").json()["hosted"] is False
    ckpt = make_untrained_checkpoint(tmp_path / "best.pt")
    hosted = TestClient(create_app(ckpt, device="cpu", hosted=True))
    assert hosted.get("/api/info").json()["hosted"] is True


def test_missing_checkpoint_fails_at_start(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        create_app(tmp_path / "missing.pt")
