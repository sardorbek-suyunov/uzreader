"""Split the team's real labelled lines into train / val / test BY PAGE (written by the team).

Why by page: lines from one page share the font, paper, lighting and camera angle. If
some lines of a page were in train and others in test, the test score would measure
"have I seen this page before" instead of "can I read a new photo". So every page goes
to exactly one split.

Why a manifest: `data/real/split.json` records which split each page went to. Running
the script again after more pages are labelled keeps every old page where it was and
only places the new pages. Without this, a re-run could move a test page into train
after models were already compared on it, and the test set would no longer be unseen.
Delete the manifest only if you really want to start the split over.

How new pages are placed: separately for each script (Latin, Cyrillic), in a seeded
random order, each page goes to the split that is furthest below its target share of
lines (default 70/15/15). So both scripts end up in every split, and the line counts,
not just page counts, follow the target.

Input: one or more `labels.tsv` files from the labelling tool, with rows
    <image path relative to that tsv> \t <text> \t <page_id> \t [script] \t [labeler]
page_id is required. If script is missing, it is guessed from the page's text.

Output (paths rewritten relative to --out):
    data/real/train.tsv  data/real/val.tsv  data/real/test.tsv  data/real/split.json

Usage:
    python -m uzreader.split                                  # every data/raw/**/labels.tsv
    python -m uzreader.split data/raw/latin/labels.tsv data/raw/cyrillic/labels.tsv
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .text import CHARSET, normalize, script_of

SPLITS = ("train", "val", "test")
HEADER = "# image\ttext\tpage_id\tscript\tlabeler"


@dataclass
class Row:
    image: Path          # absolute path of the line image
    text: str            # as typed by the labeler (normalize() runs when training/scoring)
    page_id: str
    script: str          # 'latin' | 'cyrillic' | '' (unknown, decided per page)
    labeler: str
    source: str          # "<tsv>:<line no>", for error messages


def read_labels(tsv: Path) -> tuple[list[Row], list[str]]:
    """Rows of one labelling-tool tsv, plus a list of problems found in it."""
    rows, problems = [], []
    for no, line in enumerate(tsv.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        where = f"{tsv}:{no}"
        if len(parts) < 3 or not parts[2].strip():
            problems.append(f"{where}: no page_id, cannot split this line by page")
            continue
        if not normalize(parts[1]):
            problems.append(f"{where}: empty text")
            continue
        script = parts[3].strip().lower() if len(parts) > 3 else ""
        if script not in ("", "latin", "cyrillic"):
            problems.append(f"{where}: unknown script {script!r}, guessing from the text")
            script = ""
        rows.append(Row(image=(tsv.parent / parts[0]).resolve(), text=parts[1],
                        page_id=parts[2].strip(), script=script,
                        labeler=parts[4].strip() if len(parts) > 4 else "", source=where))
    return rows, problems


def page_scripts(rows: list[Row]) -> dict[str, str]:
    """One script per page: the labelled one if given, else the majority of its lines."""
    votes: dict[str, Counter] = {}
    for r in rows:
        s = r.script or script_of(normalize(r.text))
        votes.setdefault(r.page_id, Counter())[s] += 1
    out = {}
    for page, c in votes.items():
        c.pop("mixed", None)
        out[page] = c.most_common(1)[0][0] if c else "mixed"
    return out


def assign_pages(page_lines: dict[str, int], page_script: dict[str, str],
                 fixed: dict[str, str], fractions: dict[str, float], seed: int) -> dict[str, str]:
    """page_id -> split. Pages in `fixed` keep their split; the rest are placed one by
    one into the split furthest below its target share of lines, per script."""
    assign = {p: s for p, s in fixed.items() if p in page_lines}
    rng = random.Random(seed)
    for script in sorted(set(page_script.values())):
        pages = [p for p in page_lines if page_script[p] == script]
        lines = {s: 0 for s in SPLITS}
        for p in pages:
            if p in assign:
                lines[assign[p]] += page_lines[p]
        new = sorted(p for p in pages if p not in assign)
        rng.shuffle(new)
        for p in new:
            total = sum(lines.values()) + page_lines[p]
            # deficit = lines this split should have after adding p, minus what it has
            best = max(SPLITS, key=lambda s: (fractions[s] * total - lines[s], -SPLITS.index(s)))
            assign[p] = best
            lines[best] += page_lines[p]
    return assign


def write_split(rows: list[Row], out_dir: Path, split: str, assign: dict[str, str],
                page_script: dict[str, str]) -> int:
    chosen = sorted((r for r in rows if assign[r.page_id] == split),
                    key=lambda r: (r.page_id, str(r.image)))
    with open(out_dir / f"{split}.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write(HEADER + "\n")
        for r in chosen:
            rel = Path(os.path.relpath(r.image, out_dir)).as_posix()
            text = r.text.replace("\t", " ")
            f.write(f"{rel}\t{text}\t{r.page_id}\t{page_script[r.page_id]}\t{r.labeler}\n")
    return len(chosen)


def summary_table(rows: list[Row], assign: dict[str, str], page_script: dict[str, str]) -> str:
    scripts = sorted(set(page_script.values()))
    lines = ["| split | " + " | ".join(f"{s} pages / lines" for s in scripts) + " | total lines | share |",
             "|---" * (len(scripts) + 3) + "|"]
    n_all = len(rows)
    for split in SPLITS:
        cells, n_split = [], 0
        for s in scripts:
            pages = {p for p, sp in assign.items() if sp == split and page_script.get(p) == s}
            n = sum(1 for r in rows if r.page_id in pages)
            n_split += n
            cells.append(f"{len(pages)} / {n}")
        lines.append(f"| {split} | " + " | ".join(cells) + f" | {n_split} | {n_split / max(n_all, 1):.0%} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="*", help="labels.tsv files (default: data/raw/**/labels.tsv)")
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--fractions", type=float, nargs=3, default=(0.70, 0.15, 0.15),
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-image-check", action="store_true",
                    help="do not drop rows whose image file is missing")
    args = ap.parse_args(argv)

    inputs = [Path(p) for p in args.inputs] or sorted(Path("data/raw").rglob("labels.tsv"))
    if not inputs:
        print("no labels.tsv given and none found under data/raw/", file=sys.stderr)
        return 1
    if abs(sum(args.fractions) - 1) > 1e-6:
        print("--fractions must add up to 1", file=sys.stderr)
        return 1
    fractions = dict(zip(SPLITS, args.fractions))

    rows, problems = [], []
    for tsv in inputs:
        r, p = read_labels(tsv)
        rows += r
        problems += p

    # the same image listed twice (e.g. a tsv given twice) would count double
    seen: dict[Path, Row] = {}
    for r in rows:
        if r.image in seen:
            problems.append(f"{r.source}: image already listed at {seen[r.image].source}, skipped")
        else:
            seen[r.image] = r
    rows = list(seen.values())

    if not args.no_image_check:
        missing = [r for r in rows if not r.image.is_file()]
        problems += [f"{r.source}: image not found: {r.image}" for r in missing]
        rows = [r for r in rows if r.image.is_file()]

    # characters the model cannot output: usually typos or a wrong keyboard layout
    allowed = set(CHARSET)
    for r in rows:
        bad = sorted({c for c in normalize(r.text) if c not in allowed})
        if bad:
            problems.append(f"{r.source}: characters outside CHARSET {bad} (check the label)")

    if not rows:
        print("\n".join(problems), file=sys.stderr)
        print("no usable rows", file=sys.stderr)
        return 1

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "split.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    old_pages = old.get("pages", {})
    fixed = {p: v["split"] for p, v in old_pages.items()}

    page_script = page_scripts(rows)
    page_lines = Counter(r.page_id for r in rows)
    assign = assign_pages(dict(page_lines), page_script, fixed, fractions, args.seed)

    gone = sorted(set(old_pages) - set(page_lines))
    if gone:
        problems.append(f"{len(gone)} page(s) in split.json have no rows now, kept in the "
                        f"manifest so they return to the same split: {', '.join(gone)}")
    for split in ("val", "test"):
        for s in sorted(set(page_script.values()) - {"mixed"}):
            if not any(sp == split and page_script[p] == s for p, sp in assign.items()):
                problems.append(f"{split} has no {s} pages yet (label more {s} pages)")

    for split in SPLITS:
        write_split(rows, out_dir, split, assign, page_script)
    pages = dict(old_pages)
    for p in page_lines:
        pages[p] = {"split": assign[p], "script": page_script[p], "lines": page_lines[p]}
    manifest = {"seed": args.seed, "fractions": fractions,
                "note": "page_id -> split. Old pages never move; delete this file to re-split.",
                "pages": dict(sorted(pages.items()))}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    new = sum(1 for p in page_lines if p not in fixed)
    print(f"{len(rows)} lines on {len(page_lines)} pages ({new} new pages placed) -> {out_dir}")
    print(summary_table(rows, assign, page_script))
    if problems:
        print(f"\n{len(problems)} warning(s):")
        print("\n".join("  " + p for p in problems))
    return 0


if __name__ == "__main__":
    sys.exit(main())
