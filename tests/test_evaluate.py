"""Evaluation script: data reading, per-script scoring, report files, and the two system kinds."""
import csv

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from uzreader import evaluate as ev


def write_page(tmp_path, rows):
    """rows: (filename, text, extra columns...) -> labels.tsv with white line images."""
    (tmp_path / "img").mkdir(exist_ok=True)
    tsv = tmp_path / "labels.tsv"
    lines = ["# image\ttext\tpage_id\tscript\tlabeler"]
    for name, *cols in rows:
        Image.new("L", (120, 32), 255).save(tmp_path / "img" / name)
        lines.append("\t".join([f"img/{name}", *cols]))
    tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tsv


def fixed_system(name, images, outputs, size_mb=1.0):
    """A system that 'reads' fixed texts (looked up per image), so scores are known in advance."""
    lookup = {id(img): text for img, text in zip(images, outputs)}
    return ev.System(name, lambda imgs: [lookup[id(img)] for img in imgs], size_mb)


def test_read_lines_uses_script_column_else_guesses(tmp_path):
    tsv = write_page(tmp_path, [("a.png", "salom", "p1", "latin", "me"),
                                ("b.png", "Ўзбек тили")])
    with open(tsv, "a", encoding="utf-8") as f:
        f.write("broken row without tab\n\n")
    lines = ev.read_lines(tsv)
    assert [line.script for line in lines] == ["latin", "cyrillic"]
    assert lines[0].path == str(tmp_path / "img" / "a.png")


def test_missing_image_stops_the_run(tmp_path):
    tsv = write_page(tmp_path, [("a.png", "salom")])
    (tmp_path / "img" / "a.png").unlink()
    with pytest.raises(FileNotFoundError):
        ev.load_images(ev.read_lines(tsv))


def test_scores_are_normalized_and_split_by_script(tmp_path):
    tsv = write_page(tmp_path, [("a.png", "o'g'il", "p1", "latin"),
                                ("b.png", "ўзбек", "p2", "cyrillic")])
    lines = ev.read_lines(tsv)
    images = ev.load_images(lines)
    outputs = ["oʻgʻil", "узбек"]        # apostrophe style is not an error; ў->у is
    r = ev.evaluate(fixed_system("fake", images, outputs), lines, images)
    assert r.scores["latin"].cer == 0
    assert r.scores["cyrillic"].cer == pytest.approx(1 / 5)
    assert r.scores["all"].cer == pytest.approx(1 / 11)
    assert r.scores["all"].confusions[("ў", "у")] == 1
    assert r.hyps == outputs and r.ms_per_line >= 0


def test_report_files(tmp_path):
    tsv = write_page(tmp_path, [("a.png", "salom", "p1", "latin"),
                                ("b.png", "ўзбек", "p2", "cyrillic")])
    lines = ev.read_lines(tsv)
    images = ev.load_images(lines)
    r = ev.evaluate(fixed_system("fake", images, ["salom", "узбек"], 2.5), lines, images)
    paths = ev.write_report([r], lines, tmp_path / "out", "dev", ["a note"], warning="Not real")
    assert [p.name for p in paths] == ["dev.md", "dev.csv", "dev_confusions.csv", "dev_predictions.tsv"]
    md = paths[0].read_text(encoding="utf-8")
    assert "> **Not real**" in md and "CER % cyrillic" in md and "ў→у 1" in md
    with open(paths[1], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(row["script"], row["CER"]) for row in rows] == [("all", "0.1"), ("latin", "0.0"),
                                                             ("cyrillic", "0.2")]
    assert rows[0]["size_mb"] == "2.5"


def test_default_name_and_real_data_check():
    assert ev.default_name("data/real/test.tsv") == "real_test"
    assert ev.default_name("data/synth/val/labels.tsv") == "synth_val"
    assert ev.is_real_data("data/real/test.tsv")
    assert not ev.is_real_data("data/synth/val/labels.tsv")


def test_end_to_end_with_untrained_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from uzreader.models import CTCCodec, build_model
    from uzreader.text import CHARSET

    kw = {"height": 48, "cnn_width": 8, "hidden": 16, "layers": 1}
    config = {"model": "crnn", "model_kwargs": kw, "charset": CHARSET, "height": 48,
              "preproc": "none", "args": {}}
    ckpt = tmp_path / "tiny" / "best.pt"
    ckpt.parent.mkdir()
    torch.save({"model": build_model("crnn", CTCCodec(CHARSET).num_classes, **kw).state_dict(),
                "config": config, "step": 0, "val": {}}, ckpt)
    tsv = write_page(tmp_path, [("a.png", "salom", "p1", "latin"),
                                ("b.png", "ўзбек", "p2", "cyrillic")])
    paths = ev.main(["--tsv", str(tsv), "--ckpt", str(ckpt), "--no-tesseract",
                     "--out", str(tmp_path / "out"), "--name", "e2e"])
    md = paths[0].read_text(encoding="utf-8")
    assert "| tiny greedy |" in md and "Not the real result" in md


def test_tesseract_rows_load_only_the_requested_models():
    # tessdata_best uzb and uzb_cyrl load each other by default; "~" switches that off
    assert ev.tesseract_lang_arg("uzb") == "uzb+~uzb_cyrl"
    assert ev.tesseract_lang_arg("uzb_cyrl") == "uzb_cyrl+~uzb"
    assert ev.tesseract_lang_arg("uzb+uzb_cyrl") == "uzb+uzb_cyrl"


def test_tesseract_model_must_be_installed(tmp_path):
    pytest.importorskip("pytesseract")
    info = ev.TesseractInfo("tesseract", "5", tmp_path, ["uzb"])
    with pytest.raises(RuntimeError, match="uzb_cyrl"):
        ev.tesseract_system("uzb+uzb_cyrl", info)


@pytest.fixture
def tesseract(monkeypatch):
    pytest.importorskip("pytesseract")
    monkeypatch.delenv("TESSDATA_PREFIX", raising=False)    # find_tesseract may set it
    info = ev.find_tesseract()
    if info is None or not {"uzb", "uzb_cyrl"} <= set(info.langs):
        pytest.skip("Tesseract with uzb and uzb_cyrl is not installed")
    return info


def test_tesseract_reads_a_clean_latin_line(tesseract):
    page = Image.new("L", (420, 60), 255)
    ImageDraw.Draw(page).text((10, 10), "Salom dunyo", fill=0, font=ImageFont.load_default(size=32))
    lines = [ev.Line("mem", "Salom dunyo", "latin")]
    r = ev.evaluate(ev.tesseract_system("uzb", tesseract), lines, [np.asarray(page)])
    assert r.scores["all"].cer < 0.3, r.hyps
    both = ev.tesseract_system("uzb+uzb_cyrl", tesseract).size_mb
    assert 1 < r.system.size_mb < both       # size counts only the files actually loaded
