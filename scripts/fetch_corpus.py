"""Download Uzbek TEXT corpora used only as sentence sources for synthetic line images.

Reused (disclosed): Leipzig Corpora Collection, Uzbek Wikipedia 2021 + Uzbek news
crawl 2011 (100K sentences each), CC BY. https://wortschatz.uni-leipzig.de/en/download
No images are reused — every training image is rendered by our generator or photographed by us.

Output: data/corpus/sentences_latin.txt, data/corpus/sentences_cyrillic.txt
"""
from __future__ import annotations

import argparse
import io
import random
import sys
import tarfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uzreader.text import CHARSET, normalize, script_of  # noqa: E402

SOURCES = [
    "https://downloads.wortschatz-leipzig.de/corpora/uzb_wikipedia_2021_100K.tar.gz",
    "https://downloads.wortschatz-leipzig.de/corpora/uzb_newscrawl_2011_100K.tar.gz",
]


def read_sentences(url: str, cache: Path) -> list[str]:
    path = cache / url.rsplit("/", 1)[-1]
    if not path.exists():
        print("downloading", url)
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    out = []
    with tarfile.open(path) as tar:
        for m in tar.getmembers():
            if m.name.endswith("-sentences.txt"):
                f = tar.extractfile(m)
                for line in io.TextIOWrapper(f, encoding="utf-8", errors="ignore"):
                    parts = line.rstrip("\n").split("\t", 1)
                    if len(parts) == 2:
                        out.append(parts[1])
    return out


def clean(s: str) -> str | None:
    s = normalize(s)
    if len(s) < 8:
        return None
    allowed = set(CHARSET)
    bad = sum(c not in allowed for c in s)
    if bad > 0:          # drop sentences with characters outside our alphabet
        return None
    if sum(c.isdigit() for c in s) > len(s) * 0.3:
        return None
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/corpus")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, set[str]] = {"latin": set(), "cyrillic": set()}
    for url in SOURCES:
        for s in read_sentences(url, out):
            c = clean(s)
            if c:
                sc = script_of(c)
                if sc in buckets:
                    buckets[sc].add(c)
    for name, sents in buckets.items():
        lst = sorted(sents)
        random.Random(0).shuffle(lst)
        (out / f"sentences_{name}.txt").write_text("\n".join(lst) + "\n", encoding="utf-8")
        print(f"{name}: {len(lst)} sentences")


if __name__ == "__main__":
    main()
