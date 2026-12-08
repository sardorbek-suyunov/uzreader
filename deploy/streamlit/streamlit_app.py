"""UzReader public web app, hosted for free on Streamlit Community Cloud.

Written by the team. Reused (disclosed): Streamlit (the web page and file upload), plus what
the local demo app reuses (app/server.py: Pillow, OpenCV, pypdfium2) and PyTorch.

The page runs the same pipeline as the local demo app through the same functions:
open_photo / open_pdf -> preprocess_page -> segment_lines -> Recognizer (greedy decoding),
then cyrillic_to_latin / latin_to_cyrillic for the script switch. Only the page differs.

The trained model is not in git (runs/**/*.pt is ignored). On its first start the app
downloads best.pt from the GitHub release v1.0, checks its SHA-256 and keeps it for the life
of the server. A local runs/E1_crnn_synth/best.pt, or the file named by UZREADER_CKPT, is
used instead when present. The app never trains.

Deploy (deploy/streamlit/README.md): share.streamlit.io -> Create app -> repository
sardorbek-suyunov/uzreader, branch master, main file deploy/streamlit/streamlit_app.py,
Python 3.12. Streamlit Cloud installs deploy/streamlit/requirements.txt (CPU-only PyTorch)
and runs the app from the repository root.

Run it locally, from the repository root:
    uv run --no-project --python 3.12 --with-requirements deploy/streamlit/requirements.txt streamlit run deploy/streamlit/streamlit_app.py
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

REPO = Path(__file__).resolve().parents[2]
for _path in (REPO, REPO / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from fastapi import HTTPException  # noqa: E402  (open_photo/open_pdf raise it for bad files)

from app.server import (MAX_PDF_PAGES, MAX_UPLOAD_MB, PREVIEW_SIDE, draw_boxes,  # noqa: E402
                        is_pdf, load_recognizer, open_pdf, open_photo)
from uzreader.preprocess import preprocess_page, segment_lines  # noqa: E402
from uzreader.text import cyrillic_to_latin, latin_to_cyrillic  # noqa: E402

SOURCE = "https://github.com/sardorbek-suyunov/uzreader"
MODEL_URL = f"{SOURCE}/releases/download/v1.0/best.pt"
MODEL_SHA256 = "b0e0e4d73952467e896d399e4b2e83ce61cc3b40543a152ddc61ea887f007026"
LOCAL_CKPT = REPO / "runs" / "E1_crnn_synth" / "best.pt"
CACHE = Path(os.environ.get("UZREADER_CACHE", Path.home() / ".cache" / "uzreader"))

STEPS = ("Photo", "Shadows removed", "Binary", "Lines")      # same names as the local app
SCRIPTS = ("As read", "Latin", "Cyrillic")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_model(url: str = MODEL_URL, sha256: str = MODEL_SHA256, cache: Path = CACHE) -> Path:
    """The released checkpoint, downloaded once into `cache` and checked against its SHA-256."""
    target = cache / f"best-{sha256[:12]}.pt"
    if target.is_file() and sha256_of(target) == sha256:
        return target
    cache.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": "uzreader-web-app"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out)
        got = sha256_of(part)
        if got != sha256:
            raise RuntimeError(f"the downloaded model has SHA-256 {got}, expected {sha256}")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


def model_file() -> Path:
    if os.environ.get("UZREADER_CKPT"):
        return Path(os.environ["UZREADER_CKPT"])
    if LOCAL_CKPT.is_file():
        return LOCAL_CKPT
    return fetch_model()


@st.cache_resource(show_spinner="Loading the model. This takes a few seconds on the first visit.")
def get_reader():
    """Recognizer shared by every visitor; the lock lets one page use it at a time."""
    recognizer, info = load_recognizer(model_file(), device="cpu")
    return recognizer, info, threading.Lock()


def preview(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    scale = PREVIEW_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    return img


def read_page(gray: np.ndarray, recognizer, lock: threading.Lock) -> dict:
    """One page through the pipeline: its text and the image after each step."""
    start = time.perf_counter()
    page = preprocess_page(gray)
    lines = segment_lines(page)
    with lock:
        texts = recognizer([line["crop"] for line in lines])
    boxes = [tuple(int(v) for v in line["box"]) for line in lines]
    boxed = cv2.cvtColor(draw_boxes(page["gray"], boxes), cv2.COLOR_BGR2RGB)
    return {
        "text": "\n".join(texts),
        "lines": len(texts),
        "seconds": time.perf_counter() - start,
        "images": dict(zip(STEPS, (preview(page["gray"]), preview(page["flat"]),
                                   preview(page["binary"]), preview(boxed)))),
    }


def read_document(data: bytes, recognizer, lock: threading.Lock, progress=None) -> dict:
    """A photo is one page; a PDF is read page by page, at most MAX_PDF_PAGES pages.

    Raises HTTPException (from open_photo/open_pdf) with a readable message for bad files.
    `progress(done, total)` is called before each page.
    """
    if is_pdf(data):
        grays, page_count = open_pdf(data, MAX_PDF_PAGES)
    else:
        grays, page_count = [open_photo(data)], 1
    pages = []
    for number, gray in enumerate(grays):
        if progress:
            progress(number, len(grays))
        pages.append(read_page(gray, recognizer, lock))
    return {"kind": "pdf" if is_pdf(data) else "image", "page_count": page_count, "pages": pages,
            # Pages are separated by an empty line, as in the local app.
            "text": "\n\n".join(page["text"] for page in pages)}


def in_script(text: str, script: str) -> str:
    # Line by line: the converters normalize whitespace, which would join the lines.
    convert = {"Latin": cyrillic_to_latin, "Cyrillic": latin_to_cyrillic}.get(script)
    return text if convert is None else "\n".join(convert(line) for line in text.split("\n"))


TIPS = f"""
- Photograph one page or one column so that it fills the frame, straight on, flat and evenly lit.
- Printed text only: handwriting is not supported.
- A PDF is read page by page, at most {MAX_PDF_PAGES} pages. Its pages are read as images,
  so scanned PDFs work too.
- Files up to {MAX_UPLOAD_MB} MB. iPhone HEIC photos: export them as JPG first.
"""


def main() -> None:
    st.set_page_config(page_title="UzReader: Uzbek text from a photo or PDF", page_icon="📖",
                       layout="wide")
    st.title("UzReader")
    st.write("Turn a photo or PDF of a printed Uzbek page into text you can edit, copy and "
             "download, in Latin or Cyrillic script.")

    try:
        recognizer, info, lock = get_reader()
    except Exception as exc:  # noqa: BLE001  (shown on the page instead of a stack trace)
        st.error(f"The model could not be loaded, so the app cannot read pages right now. ({exc})")
        st.stop()

    source, result_col = st.columns([5, 6], gap="large")
    with source:
        upload = st.file_uploader("Photo or PDF of a printed page", type=["jpg", "jpeg", "png", "pdf"])
        convert = st.button("Convert to text", type="primary", disabled=upload is None,
                            width="stretch")

    result = st.session_state.get("result")
    if result is not None and (upload is None or result["file_id"] != upload.file_id):
        result = st.session_state["result"] = None            # a new file: old text goes away

    if convert and upload is not None:
        data = upload.getvalue()
        bar = st.progress(0.0, text="Reading the page…")

        def progress(done: int, total: int) -> None:
            label = "Reading the page…" if total == 1 else f"Reading page {done + 1} of {total}…"
            bar.progress(done / total, text=label)

        try:
            result = read_document(data, recognizer, lock, progress)
        except HTTPException as exc:
            bar.empty()
            with source:
                st.error(exc.detail)
            result = None
        else:
            bar.empty()
            result.update(file_id=upload.file_id, name=Path(upload.name).stem or "page")
            for key in (f"source-{upload.file_id}", f"edit-{upload.file_id}"):
                st.session_state.pop(key, None)              # read again: start from the new text
        st.session_state["result"] = result

    if result is None:
        with result_col:
            st.subheader("How to get good results")
            st.markdown(TIPS)
    else:
        show_result(result, source, result_col)

    st.divider()
    st.caption(
        "Your file is sent to this server only to be read; it is not saved. "
        f"The recognizer is our own CNN + BiLSTM model ({info['params'] / 1e6:.1f}M parameters), "
        "trained from scratch on synthetic Uzbek text lines; no pretrained models are used. "
        "A student project by Team 15 (Phoenix TM), IUT Artificial Intelligence course, Fall 2026. "
        f"[Source code and results on GitHub]({SOURCE})."
    )


def show_result(result: dict, source, result_col) -> None:
    pages = result["pages"]
    with source:
        if result["page_count"] > len(pages):
            st.info(f"This PDF has {result['page_count']} pages; the first {len(pages)} were read.")
        number = 1
        if len(pages) > 1:
            number = st.selectbox("Page", range(1, len(pages) + 1),
                                  format_func=lambda n: f"Page {n} of {len(pages)}")
        page = pages[number - 1]
        for tab, (step, image) in zip(st.tabs(list(page["images"])), page["images"].items()):
            with tab:
                st.image(image, caption=f"{step}, page {number}" if len(pages) > 1 else step,
                         width="stretch")

    with result_col:
        script = st.radio("Show the text in", SCRIPTS, horizontal=True)
        # Corrections are made in "As read" and kept outside the widget, because Streamlit
        # drops a widget's state while it is not shown. Latin and Cyrillic are converted
        # from the corrected text, as in the local app.
        source_key, edit_key = f"source-{result['file_id']}", f"edit-{result['file_id']}"
        source = st.session_state.setdefault(source_key, result["text"])
        if script == SCRIPTS[0]:
            def keep_correction() -> None:
                st.session_state[source_key] = st.session_state[edit_key]

            text = st.text_area("Text (correct any mistakes here before you copy or download it)",
                                value=source, height=460, key=edit_key, on_change=keep_correction)
        else:
            digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
            text = st.text_area(f"Text in {script} script, converted from “As read” with your corrections",
                                value=in_script(source, script), height=460,
                                key=f"view-{result['file_id']}-{script}-{digest}")
        lines = sum(page["lines"] for page in pages)
        seconds = sum(page["seconds"] for page in pages)
        if lines == 0:
            st.warning("No lines of text were found. Try a closer, straighter photo of the page.")
        st.caption(f"{lines} lines, {len(text)} characters, read in {seconds:.1f} s.")
        st.download_button("Download .txt", data=text.encode("utf-8"),
                           file_name=f"{result['name']}.txt", mime="text/plain")


if __name__ == "__main__":
    main()
