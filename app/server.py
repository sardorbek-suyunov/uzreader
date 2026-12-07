"""UzReader demo web app: photo or PDF -> preprocessing -> line segmentation -> recognizer -> text.

Written by the team. Reused (disclosed): FastAPI, Uvicorn and python-multipart (web
server and upload parsing), Pillow (opening photos and applying their EXIF rotation),
OpenCV (resizing, drawing boxes, JPEG/PNG encoding), pypdfium2 (Apache-2.0/BSD-3-Clause,
Google's PDFium: turning PDF pages into images; nothing else of the PDF is used).

Design notes:
- The model is loaded once, in `create_app`, before the server accepts any request; a
  wrong checkpoint path fails at start-up, not in the middle of a demo. The app never trains.
- A photo is opened exactly like the labeling tool opens it (tools/label_page.py: Pillow,
  EXIF rotation applied, grayscale), then `preprocess_page` and `segment_lines` run as in
  the labeling tool. So the line crops the model sees here are made the same way as our
  labelled real lines.
- /api/read is a plain `def`, so FastAPI runs it in a worker thread and the page stays
  responsive; a lock lets only one request use the model at a time.
- A PDF is read page by page: each page is rendered to an image and then goes through
  exactly the same steps as a photo. A PDF's own text layer is never used, so the text
  always comes from our model. At most MAX_PDF_PAGES pages are read.
- Cyrillic <-> Latin runs on the server with the team's `cyrillic_to_latin` and
  `latin_to_cyrillic` rather than a second copy of the rules in JavaScript.
- Images go back to the browser as downscaled data: URLs; nothing is written to disk.
"""
from __future__ import annotations

import base64
import io
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from uzreader.preprocess import preprocess_page, segment_lines
from uzreader.text import cyrillic_to_latin, latin_to_cyrillic

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_MB = 20
PREVIEW_SIDE = 1400          # longest side of the before/after images sent to the browser
MAX_PDF_PAGES = 10           # a PDF page takes about 1-3 s on a laptop CPU
PDF_SIDE = 2500              # longest side of a rendered PDF page (preprocess.limit_size)


def load_recognizer(ckpt: str | Path, lm: str | Path | None = None, device: str | None = None,
                    beam: int = 10, alpha: float = 0.5, beta: float = 1.0):
    """Recognizer (greedy, or beam search + LM when an LM is given) and facts for the page."""
    import torch

    from uzreader.recognize import Recognizer

    ckpt = Path(ckpt)
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt} (see README 'Run the demo')")
    if lm is not None and not Path(lm).is_file():
        raise FileNotFoundError(f"language model not found: {lm}")
    if lm is None:
        rec = Recognizer(ckpt, device=device)
    else:
        rec = Recognizer(ckpt, device=device, decode="beam", beam=beam, lm=lm, alpha=alpha, beta=beta)
    # Recognizer keeps only the config; read the training step and val score for the header.
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    info = {
        "checkpoint": ckpt.as_posix(),
        "model": rec.config["model"],
        "params": rec.num_params,
        "preproc": rec.preproc,
        "decode": "greedy" if lm is None else f"beam {beam} + LM",
        "device": str(rec.device),
        "step": int(ck.get("step", 0)),
        "val": ck.get("val") or {},
        "untrained": int(ck.get("step", 0)) == 0,
    }
    return rec, info


def open_photo(data: bytes) -> np.ndarray:
    """Grayscale page, upright as the phone showed it (same steps as the labeling tool)."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            return np.asarray(ImageOps.exif_transpose(image).convert("L"))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Could not open this file. Use a JPG or PNG photo or a PDF "
                                 "(export iPhone HEIC photos as JPG first).") from exc


def is_pdf(data: bytes) -> bool:
    return data[:1024].lstrip().startswith(b"%PDF-")


def open_pdf(data: bytes, max_pages: int = MAX_PDF_PAGES) -> tuple[list[np.ndarray], int]:
    """Grayscale images of the first `max_pages` pages, and the file's page count.

    Each page is rendered so that its longest side is PDF_SIDE pixels, the size
    `preprocess_page` works at (`limit_size`), whatever the page's size in points.
    """
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise HTTPException(501, "PDF support needs the pypdfium2 package: "
                                 "uv pip install pypdfium2") from exc
    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        raise HTTPException(400, "Could not open this PDF. It may be damaged or password-protected.") from exc
    try:
        count = len(pdf)
        if count == 0:
            raise HTTPException(400, "This PDF has no pages.")
        pages = []
        for index in range(min(count, max_pages)):
            page = pdf[index]
            scale = min(PDF_SIDE / max(page.get_size()), 6.0)
            image = page.render(scale=scale, grayscale=True).to_pil()
            pages.append(np.asarray(image.convert("L")))
            page.close()
        return pages, count
    finally:
        pdf.close()


def data_url(img: np.ndarray, fmt: str = ".jpg") -> str:
    h, w = img.shape[:2]
    s = PREVIEW_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    params = [cv2.IMWRITE_JPEG_QUALITY, 85] if fmt == ".jpg" else []
    ok, buf = cv2.imencode(fmt, img, params)
    if not ok:
        raise RuntimeError(f"could not encode a {fmt} preview")
    mime = "image/jpeg" if fmt == ".jpg" else "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def draw_boxes(gray: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Line boxes, numbered in reading order, on the deskewed page."""
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    t = max(2, round(max(gray.shape) / 600))
    for i, (x0, y0, x1, y1) in enumerate(boxes, 1):
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (40, 110, 230), t)
        cv2.putText(out, str(i), (x0 + t, max(y0 - t, 12 * t)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35 * t, (20, 60, 200), max(1, t // 2), cv2.LINE_AA)
    return out


class TextIn(BaseModel):
    text: str


def create_app(ckpt: str | Path, lm: str | Path | None = None, device: str | None = None,
               beam: int = 10, alpha: float = 0.5, beta: float = 1.0,
               max_upload_mb: float = MAX_UPLOAD_MB, hosted: bool = False) -> FastAPI:
    """`hosted`: the app runs on a public server (deploy/huggingface), not on the user's
    own computer. Only the page's privacy note changes; the pipeline is the same."""
    recognizer, info = load_recognizer(ckpt, lm, device, beam, alpha, beta)
    info = {**info, "max_upload_mb": max_upload_mb, "max_pdf_pages": MAX_PDF_PAGES, "hosted": hosted}
    model_lock = threading.Lock()
    max_bytes = int(max_upload_mb * 1e6)

    app = FastAPI(title="UzReader", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def always_revalidate(request, call_next):
        # The browser checks the page files on every load, so an updated page never runs
        # with a stale cached script or stylesheet.
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/info")
    def model_info() -> dict:
        return info

    def read_page(gray: np.ndarray, number: int) -> dict:
        t0 = time.perf_counter()
        page = preprocess_page(gray)
        t1 = time.perf_counter()
        lines = segment_lines(page)
        t2 = time.perf_counter()
        with model_lock:
            texts = recognizer([line["crop"] for line in lines])
        t3 = time.perf_counter()
        boxes = [tuple(int(v) for v in line["box"]) for line in lines]
        return {
            "page": number,
            "text": "\n".join(texts),
            "lines": [{"text": t, "box": b, "page": number} for t, b in zip(texts, boxes)],
            "angle": round(float(page["angle"]), 2),
            "size": [int(page["gray"].shape[1]), int(page["gray"].shape[0])],
            "images": {
                "gray": data_url(page["gray"]),
                "flat": data_url(page["flat"]),
                "binary": data_url(page["binary"], ".png"),
                "lines": data_url(draw_boxes(page["gray"], boxes)),
            },
            "ms": {"preprocess": round(1000 * (t1 - t0)), "segment": round(1000 * (t2 - t1)),
                   "recognize": round(1000 * (t3 - t2))},
        }

    @app.post("/api/read")
    def read(photo: UploadFile = File(...)) -> dict:
        data = photo.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"The file is larger than {max_upload_mb:g} MB.")
        if is_pdf(data):
            grays, page_count = open_pdf(data, MAX_PDF_PAGES)
        else:
            grays, page_count = [open_photo(data)], 1
        pages = [read_page(gray, number) for number, gray in enumerate(grays, 1)]

        first = pages[0]
        return {
            "kind": "pdf" if is_pdf(data) else "image",
            "page_count": page_count,                 # pages in the file
            "pages": pages,                           # pages read (at most MAX_PDF_PAGES)
            # Pages are separated by an empty line in the text.
            "text": "\n\n".join(page["text"] for page in pages),
            "lines": [line for page in pages for line in page["lines"]],
            # The first page's view, as before PDF support (one photo = one page).
            "angle": first["angle"],
            "size": first["size"],
            "images": first["images"],
            "ms": {key: sum(page["ms"][key] for page in pages) for key in first["ms"]},
        }

    @app.post("/api/latin")
    def to_latin(body: TextIn) -> dict:
        return {"text": cyrillic_to_latin(body.text)}

    @app.post("/api/cyrillic")
    def to_cyrillic(body: TextIn) -> dict:
        # Line by line: latin_to_cyrillic normalizes its input, which joins lines into one.
        return {"text": "\n".join(latin_to_cyrillic(line) for line in body.text.split("\n"))}

    return app
