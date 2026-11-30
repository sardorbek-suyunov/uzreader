import json
from pathlib import Path

from uzreader.split import main, read_labels

LAT = "Bugun havo juda yaxshi edi"
CYR = "Бугун ҳаво жуда яхши эди"


def make_pages(root: Path, prefix: str, n_pages: int, lines_per_page: int, text: str,
               script: str = "") -> Path:
    """A labelling-tool style folder: img/<page>_<k>.png + labels.tsv."""
    (root / "img").mkdir(parents=True, exist_ok=True)
    rows = []
    for p in range(n_pages):
        page = f"{prefix}{p:03d}"
        for k in range(lines_per_page):
            name = f"img/{page}_{k:02d}.png"
            (root / name).write_bytes(b"")
            rows.append(f"{name}\t{text} {k}\t{page}\t{script}\tkamoliddin")
    tsv = root / "labels.tsv"
    tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return tsv


def read_split(out: Path, split: str) -> list[list[str]]:
    lines = (out / f"{split}.tsv").read_text(encoding="utf-8").splitlines()
    return [l.split("\t") for l in lines if l and not l.startswith("#")]


def test_every_page_in_exactly_one_split_and_both_scripts_everywhere(tmp_path):
    lat = make_pages(tmp_path / "raw/latin", "lat", 20, 30, LAT, "latin")
    cyr = make_pages(tmp_path / "raw/cyr", "cyr", 20, 30, CYR)          # script guessed
    out = tmp_path / "real"
    assert main([str(lat), str(cyr), "--out", str(out)]) == 0

    page_split = {}
    total = 0
    for split in ("train", "val", "test"):
        rows = read_split(out, split)
        total += len(rows)
        for img, text, page, script, labeler in rows:
            assert page_split.setdefault(page, split) == split       # never in two splits
            assert (out / img).is_file()                             # path relative to out
        assert {r[3] for r in rows} == {"latin", "cyrillic"}
    assert total == 40 * 30
    shares = [len(read_split(out, s)) / total for s in ("train", "val", "test")]
    assert abs(shares[0] - 0.70) < 0.05 and abs(shares[1] - 0.15) < 0.05


def test_rerun_with_more_pages_never_moves_old_pages(tmp_path):
    raw = tmp_path / "raw/latin"
    out = tmp_path / "real"
    main([str(make_pages(raw, "lat", 10, 20, LAT)), "--out", str(out)])
    before = {p: v["split"] for p, v in json.loads((out / "split.json").read_text("utf-8"))["pages"].items()}

    main([str(make_pages(raw, "lat", 25, 20, LAT)), "--out", str(out), "--seed", "7"])
    after = json.loads((out / "split.json").read_text("utf-8"))["pages"]
    assert len(after) == 25
    assert all(after[p]["split"] == s for p, s in before.items())


def test_rows_without_page_id_or_image_are_dropped(tmp_path):
    root = tmp_path / "raw"
    (root / "img").mkdir(parents=True)
    (root / "img/a.png").write_bytes(b"")
    (root / "labels.tsv").write_text(
        "# comment\n"
        f"img/a.png\t{LAT}\tp1\tlatin\n"
        f"img/b.png\t{LAT}\t\tlatin\n"        # no page_id
        f"img/a.png\t   \tp1\tlatin\n",       # empty text
        encoding="utf-8")
    rows, problems = read_labels(root / "labels.tsv")
    assert len(rows) == 1 and len(problems) == 2

    (root / "labels.tsv").write_text(f"img/a.png\t{LAT}\tp1\nimg/missing.png\t{LAT}\tp2\n", "utf-8")
    out = tmp_path / "real"
    assert main([str(root / "labels.tsv"), "--out", str(out)]) == 0
    pages = json.loads((out / "split.json").read_text("utf-8"))["pages"]
    assert list(pages) == ["p1"]
