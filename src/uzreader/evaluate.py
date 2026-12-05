"""Score our recognizers and the Tesseract baseline on the same line images (written by the team).

Every system reads exactly the same in-memory line crops, and every output is scored by
`metrics.OCRScore`, which runs `text.normalize()` on the reference and the hypothesis. So
the rows of the table differ only in the system, never in the data or the scoring.

Systems
    ours       each --ckpt through `recognize.Recognizer`: greedy, plus beam and beam+LM
               when --lm is given. beam/alpha/beta come from flags; they are chosen on
               the synthetic validation set by the model owner, never searched here.
    tesseract  uzb, uzb_cyrl and uzb+uzb_cyrl through pytesseract, one line per call
               (--psm 7 = "the image is one text line"), each crop padded with a fixed
               10 px white border because Tesseract misreads text that touches the edge.
               The tessdata_best uzb and uzb_cyrl files each load the other one as well
               (`tessedit_load_sublangs` in their built-in config), so plain `-l uzb` is
               really both models. To measure each script's model alone, the uzb row runs
               `-l uzb+~uzb_cyrl` and the uzb_cyrl row `-l uzb_cyrl+~uzb` ("~" = do not load).

Reported per system: CER, WER and line accuracy, overall and per script (4th tsv column,
or `text.script_of` when it is missing), ms per line, size in MB, and the most frequent
character confusions. Written to experiments/eval/<name>.md and <name>.csv, plus
<name>_confusions.csv and <name>_predictions.tsv for error analysis.

ms/line is recognition time only: images are already in memory, and every system gets one
warm-up call first. Our model reads lines in batches (as in the app); pytesseract starts
one Tesseract process per line, so its time includes that process start.

Team decision: models are trained on synthetic data only and chosen on the synthetic
validation set (data/synth/val/labels.tsv). Real photographed lines are only the final test
set: data/real/test.tsv is run once, when the final model is chosen. Never use its numbers
to choose a model, a decoding setting or a Tesseract option.

Usage (from the repo root):
    python -m uzreader.evaluate --ckpt runs/E1_crnn_synth/best.pt          # data/real/test.tsv
    python -m uzreader.evaluate --tsv data/synth/val/labels.tsv --limit 300 --ckpt runs/E1_crnn_synth/best.pt
    python -m uzreader.evaluate --ckpt runs/A/best.pt runs/B/best.pt --lm runs/lm/char5.pkl.gz
    python -m uzreader.evaluate --ckpt runs/A/best.pt --no-tesseract

Reused (disclosed): Tesseract OCR 5 (Apache-2.0) with the tessdata_best `uzb` and `uzb_cyrl`
models, called through pytesseract. It is only the baseline we compare against; README
"Tesseract baseline" says how to install it on Windows.
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .metrics import OCRScore
from .text import normalize, script_of

TESS_LANGS = ("uzb", "uzb_cyrl", "uzb+uzb_cyrl")
UZ_MODELS = ("uzb", "uzb_cyrl")      # these load each other unless excluded with "~"
TESS_BORDER = 10                    # px of white padding around each crop for Tesseract
TESS_WINDOWS_CMD = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
SCRIPT_ORDER = ("latin", "cyrillic", "mixed")
CHUNK = 512                          # lines per call; bounds the Recognizer's tensor memory
TOP_CONFUSIONS = 10                  # per system in the Markdown table (50 in the csv)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class Line:
    path: str       # image path (relative to the cwd if the tsv path was)
    text: str       # label as typed; OCRScore normalizes it
    script: str     # 'latin' | 'cyrillic' | 'mixed'


def read_lines(tsv: str | Path) -> list[Line]:
    """Rows of a labels.tsv, read with the same rules as `data.read_tsv`, keeping the script.

    The script is the 4th column (the labeling tool writes it for the whole page); synthetic
    tsvs have only two columns, so then it is guessed from the text.
    """
    tsv = Path(tsv)
    lines = []
    for row in tsv.read_text(encoding="utf-8").splitlines():
        if not row.strip() or row.startswith("#"):
            continue
        parts = row.split("\t")
        if len(parts) < 2:
            continue
        script = parts[3].strip().lower() if len(parts) > 3 else ""
        lines.append(Line(str(tsv.parent / parts[0]), parts[1],
                          script or script_of(normalize(parts[1]))))
    return lines


def load_gray(path: str) -> np.ndarray | None:
    """Grayscale image, or None. cv2.imread cannot open non-ASCII paths on Windows;
    decoding the file's bytes can."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


def load_images(lines: Sequence[Line]) -> list[np.ndarray]:
    """Load every line once. A missing image stops the run: scoring a blank stand-in
    would quietly raise every system's CER."""
    images, missing = [], []
    for line in lines:
        img = load_gray(line.path)
        if img is None:
            missing.append(line.path)
        images.append(img)
    if missing:
        raise FileNotFoundError(f"{len(missing)} line image(s) missing or unreadable, "
                                f"e.g. {', '.join(missing[:3])}")
    return images


def default_name(tsv: str | Path) -> str:
    """data/real/test.tsv -> real_test, data/synth/val/labels.tsv -> synth_val."""
    p = Path(tsv)
    if p.name == "labels.tsv":
        return f"{p.parent.parent.name}_{p.parent.name}"
    return f"{p.parent.name}_{p.stem}"


def is_real_data(tsv: str | Path) -> bool:
    return Path("data/real").resolve() in Path(tsv).resolve().parents


def cpu_name() -> str:
    """Readable CPU model for the report (ms/line depends on it)."""
    try:
        if platform.system() == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        for row in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if row.startswith("model name"):
                return row.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------
@dataclass
class System:
    name: str
    read: Callable[[Sequence[np.ndarray]], list[str]]   # line images -> one string each, in order
    size_mb: float                                       # files the system loads to run
    params: int | None = None                            # trainable parameters (our models only)


def file_mb(*paths: str | Path) -> float:
    """Size on disk, in MB of 10^6 bytes (as train.py writes to results.csv)."""
    return sum(Path(p).stat().st_size for p in paths) / 1e6


def model_systems(ckpt: str | Path, device: str = "cpu", lm_path: str | Path | None = None,
                  lm=None, beam: int = 10, alpha: float = 0.5, beta: float = 1.0) -> list[System]:
    """Greedy, and with an LM also beam and beam+LM, for one checkpoint."""
    from .recognize import Recognizer       # imports torch; only needed when a model is scored

    ckpt = Path(ckpt)
    name = ckpt.parent.name if ckpt.stem == "best" else f"{ckpt.parent.name}/{ckpt.stem}"
    greedy = Recognizer(ckpt, device=device, decode="greedy")
    size, params = file_mb(ckpt), greedy.num_params
    systems = [System(f"{name} greedy", greedy, size, params)]
    if lm_path is not None:
        systems.append(System(f"{name} beam{beam}",
                              Recognizer(ckpt, device=device, decode="beam", beam=beam),
                              size, params))
        systems.append(System(f"{name} beam{beam}+LM",
                              Recognizer(ckpt, device=device, decode="beam", beam=beam,
                                         lm=lm, alpha=alpha, beta=beta),
                              file_mb(ckpt, lm_path), params))
    return systems


@dataclass
class TesseractInfo:
    cmd: str
    version: str
    tessdata: Path      # folder the models are loaded from
    langs: list[str]    # models available there


def find_tesseract(cmd: str | None = None, tessdata: str | None = None) -> TesseractInfo | None:
    """Locate the Tesseract binary and its models; None if the binary is not installed.

    The models folder is, in order: `tessdata`, ./tessdata (README setup), $TESSDATA_PREFIX,
    else Tesseract's own default. A chosen folder is exported as TESSDATA_PREFIX, which the
    Tesseract processes started by pytesseract inherit (pytesseract would keep the quotes
    of a quoted --tessdata-dir path on Windows, so a path with spaces would break).
    """
    if cmd and not Path(cmd).is_file():
        raise FileNotFoundError(f"Tesseract binary not found: {cmd}")
    for candidate in (cmd, os.environ.get("TESSERACT_CMD"), shutil.which("tesseract"),
                      TESS_WINDOWS_CMD):
        if candidate and Path(candidate).is_file():
            cmd = str(candidate)
            break
    else:
        return None

    folder = tessdata or ("tessdata" if Path("tessdata").is_dir() else None)
    if folder:
        os.environ["TESSDATA_PREFIX"] = str(Path(folder).resolve())
    listing = subprocess.run([cmd, "--list-langs"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
    out = listing.stdout + listing.stderr
    found = re.search(r'languages in "(.+?)"', out)
    langs = [w.strip() for w in out.splitlines()[1:] if w.strip()]
    version = subprocess.run([cmd, "--version"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
    first = (version.stdout or version.stderr).splitlines()
    return TesseractInfo(cmd, first[0].replace("tesseract", "").strip() if first else "?",
                         Path(found.group(1)) if found else Path(folder or "."), langs)


def tesseract_lang_arg(lang: str) -> str:
    """The -l value that loads exactly the requested models: uzb -> uzb+~uzb_cyrl."""
    wanted = lang.split("+")
    return "+".join(wanted + [f"~{m}" for m in UZ_MODELS if m not in wanted])


def tesseract_system(lang: str, info: TesseractInfo) -> System:
    import pytesseract

    models = lang.split("+")
    missing = [m for m in models if m not in info.langs]
    if missing:
        raise RuntimeError(f"Tesseract has no {', '.join(missing)} model in {info.tessdata}. "
                           "See README 'Tesseract baseline'.")
    pytesseract.pytesseract.tesseract_cmd = info.cmd
    arg, b = tesseract_lang_arg(lang), TESS_BORDER

    def read(images: Sequence[np.ndarray]) -> list[str]:
        out = []
        for img in images:
            img = cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
            out.append(pytesseract.image_to_string(img, lang=arg, config="--psm 7").strip())
        return out

    size = file_mb(*(info.tessdata / f"{m}.traineddata" for m in models))
    return System(f"Tesseract {lang}", read, size)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
@dataclass
class Result:
    system: System
    scores: dict[str, OCRScore]     # 'all' and one per script
    ms_per_line: float
    hyps: list[str]


def evaluate(system: System, lines: Sequence[Line], images: Sequence[np.ndarray],
             chunk: int = CHUNK) -> Result:
    system.read(images[:1])                      # warm-up: lazy loading, thread pools, caches
    hyps: list[str] = []
    t0 = time.perf_counter()
    for s in range(0, len(images), chunk):
        hyps += system.read(images[s:s + chunk])
    seconds = time.perf_counter() - t0
    if len(hyps) != len(lines):
        raise RuntimeError(f"{system.name} returned {len(hyps)} texts for {len(lines)} lines")
    scores = {"all": OCRScore()}
    for line, hyp in zip(lines, hyps):
        scores["all"].add(line.text, hyp, track_confusions=True)
        scores.setdefault(line.script, OCRScore()).add(line.text, hyp)
    return Result(system, scores, 1000 * seconds / max(len(lines), 1), hyps)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def scripts_in(lines: Sequence[Line]) -> list[str]:
    present = {line.script for line in lines}
    return [s for s in SCRIPT_ORDER if s in present] + sorted(present - set(SCRIPT_ORDER))


def _pct(x: float) -> str:
    return f"{100 * x:.2f}"


def _md_char(c: str) -> str:
    if c == "":
        return "∅"
    if c == " ":
        return "␣"
    return "\\" + c if c in "\\`*_[]|<>#" else c


def results_table(results: Sequence[Result], scripts: Sequence[str]) -> str:
    head = ["System", "CER %", "WER %", "Line acc %"]
    head += [f"CER % {s}" for s in scripts] + [f"WER % {s}" for s in scripts]
    head += ["ms/line", "Size MB", "Params"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        a = r.scores["all"]
        cells = [r.system.name, _pct(a.cer), _pct(a.wer), _pct(a.exact / max(a.lines, 1))]
        cells += [_pct(r.scores[s].cer) if s in r.scores else "" for s in scripts]
        cells += [_pct(r.scores[s].wer) if s in r.scores else "" for s in scripts]
        cells += [f"{r.ms_per_line:.1f}", f"{r.system.size_mb:.1f}",
                  f"{r.system.params / 1e6:.2f}M" if r.system.params else ""]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_report(results: Sequence[Result], lines: Sequence[Line], out_dir: str | Path,
                 name: str, notes: Sequence[str], warning: str = "") -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scripts = scripts_in(lines)
    paths = [out / f"{name}.md", out / f"{name}.csv",
             out / f"{name}_confusions.csv", out / f"{name}_predictions.tsv"]

    md = [f"# Evaluation: {name}", ""]
    if warning:
        md += [f"> **{warning}**", ""]
    md += [f"- {n}" for n in notes]
    md += ["", "Every output is scored by `uzreader.metrics.OCRScore` after "
           "`uzreader.text.normalize()`. CER and WER are corpus-level (total edits / total "
           "reference length). Line acc is the share of lines read exactly.",
           "", "## Results", "", results_table(results, scripts), "",
           "## Most frequent character confusions", "",
           "`ref→hyp count`; ∅ is a missing or extra character, ␣ a space.", "",
           "| System | Confusions |", "|---|---|"]
    for r in results:
        top = r.scores["all"].confusions.most_common(TOP_CONFUSIONS)
        md.append(f"| {r.system.name} | "
                  + ", ".join(f"{_md_char(a)}→{_md_char(b)} {n}" for (a, b), n in top) + " |")
    paths[0].write_text("\n".join(md) + "\n", encoding="utf-8")

    with open(paths[1], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "script", "lines", "CER", "WER", "line_acc",
                    "ms_per_line", "size_mb", "params"])
        for r in results:
            for script in ["all", *scripts]:
                if script in r.scores:
                    s = r.scores[script].summary()
                    w.writerow([r.system.name, script, s["lines"], s["CER"], s["WER"],
                                s["line_acc"], round(r.ms_per_line, 2),
                                round(r.system.size_mb, 2), r.system.params or ""])

    with open(paths[2], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "ref", "hyp", "count"])
        for r in results:
            for (a, b), n in r.scores["all"].confusions.most_common(50):
                w.writerow([r.system.name, a, b, n])

    with open(paths[3], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["system", "image", "script", "reference", "hypothesis"])
        for r in results:
            for line, hyp in zip(lines, r.hyps):
                w.writerow([r.system.name, line.path, line.script,
                            normalize(line.text), normalize(hyp)])
    return paths


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description="Score our checkpoints and Tesseract on one labels.tsv.")
    ap.add_argument("--tsv", default="data/real/test.tsv")
    ap.add_argument("--ckpt", nargs="+", default=[], help="our checkpoints, e.g. runs/<name>/best.pt")
    ap.add_argument("--lm", help="character LM (.pkl.gz); adds beam and beam+LM rows per checkpoint")
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.5, help="LM weight (chosen on synthetic val, not here)")
    ap.add_argument("--beta", type=float, default=1.0, help="per-character bonus (chosen on synthetic val)")
    ap.add_argument("--device", default="cpu", help="cpu by default: the demo laptop and Tesseract run on CPU")
    ap.add_argument("--tesseract", nargs="+", default=list(TESS_LANGS), metavar="LANG")
    ap.add_argument("--no-tesseract", action="store_true")
    ap.add_argument("--tesseract-cmd", help="path to tesseract(.exe); found automatically if omitted")
    ap.add_argument("--tessdata-dir", help="folder with uzb/uzb_cyrl .traineddata (default ./tessdata)")
    ap.add_argument("--limit", type=int, help="score only the first N lines (quick development runs)")
    ap.add_argument("--out", default="experiments/eval")
    ap.add_argument("--name", help="output file name (default from --tsv, e.g. real_test)")
    args = ap.parse_args(argv)

    tsv = Path(args.tsv)
    if not tsv.is_file():
        ap.error(f"{tsv} does not exist. While data/real/ is not ready, pass "
                 "--tsv data/synth/val/labels.tsv (synthetic scores are not the real result).")
    langs = [] if args.no_tesseract else args.tesseract
    if not args.ckpt and not langs:
        ap.error("nothing to score: give --ckpt and/or leave Tesseract on")

    lines = read_lines(tsv)[: args.limit]
    if not lines:
        ap.error(f"{tsv} has no labelled lines")
    images = load_images(lines)
    warning = "" if is_real_data(tsv) else (
        f"Not the real result: {tsv.as_posix()} is not under data/real/ (synthetic or "
        "development data). The real comparison is data/real/test.tsv.")
    if warning:
        print("WARNING:", warning)
    if tsv.resolve() == Path("data/real/test.tsv").resolve():
        print("Test set: final comparison only. Do not use these numbers to choose settings.")

    # Build every system first, so a missing model or binary fails before any long run.
    systems: list[System] = []
    notes = []
    counts = ", ".join(f"{s} {sum(line.script == s for line in lines)}" for s in scripts_in(lines))
    notes.append(f"Data: `{tsv.as_posix()}`, {len(lines)} lines ({counts})"
                 + (f", first {args.limit} only" if args.limit else ""))
    notes.append(f"Date: {datetime.now():%Y-%m-%d %H:%M}; CPU: {cpu_name()}")
    if langs:
        info = find_tesseract(args.tesseract_cmd, args.tessdata_dir)
        if info is None:
            raise SystemExit("Tesseract is not installed (see README 'Tesseract baseline'), "
                             "or pass --no-tesseract.")
        systems += [tesseract_system(lang, info) for lang in langs]
        notes.append(f"Tesseract {info.version}, models from `{info.tessdata}`; `--psm 7`, "
                     f"{TESS_BORDER} px white border; one process per line (pytesseract), "
                     "so ms/line includes process start")
        notes.append("Tesseract uzb / uzb_cyrl rows use that model alone (`-l uzb+~uzb_cyrl`, "
                     "`-l uzb_cyrl+~uzb`): by default each tessdata_best file also loads the "
                     "other, so plain `-l uzb` would already be uzb+uzb_cyrl")
    if args.ckpt:
        lm = None
        if args.lm:
            from .lm import CharNgramLM
            lm = CharNgramLM.load(args.lm)         # loaded once, shared by every checkpoint
            notes.append(f"Decoding: beam {args.beam}; LM `{Path(args.lm).as_posix()}`, "
                         f"alpha {args.alpha}, beta {args.beta}; LM file counted in beam+LM size")
        for ckpt in args.ckpt:
            systems += model_systems(ckpt, args.device, args.lm, lm, args.beam, args.alpha, args.beta)
        notes.append(f"Our models: `{'`, `'.join(Path(c).as_posix() for c in args.ckpt)}` on "
                     f"{args.device}, lines read in batches; size = checkpoint file")
    notes.append("ms/line: recognition only (images already in memory), after one warm-up call")

    results = []
    for system in systems:
        print(f"scoring {system.name} on {len(lines)} lines ...", flush=True)
        r = evaluate(system, lines, images)
        print(f"  {r.scores['all'].summary()}  {r.ms_per_line:.1f} ms/line")
        results.append(r)

    paths = write_report(results, lines, args.out, args.name or default_name(tsv), notes, warning)
    print()
    print(results_table(results, scripts_in(lines)))
    print()
    print("wrote", ", ".join(p.as_posix() for p in paths))
    return paths


if __name__ == "__main__":
    main()
