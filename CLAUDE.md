# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

UzReader (Team 15, Phoenix TM): OCR for phone photos of printed Uzbek text in both Latin and Cyrillic script. It is a university AI course project (IUT, Fall 2026). The course documents (`Team-Project-Guidelines_*.pdf`, `Checkpoint-3.*`) sit in the parent folder, outside this repo.

Planned pipeline: photo → preprocessing (shadow removal, deskew, binarize) → line segmentation → line recognizer (CTC) → editable text in a local web app. Tesseract is only the baseline we compare against.

## Project constraints (they shape every code change)

The course grades how much of the work the team built from scratch, and it requires that every reused piece is disclosed:
- Models are trained from scratch in PyTorch. Do not add pretrained weights, and do not swap the recognizer for a library OCR engine.
- Levenshtein/CER/WER (`metrics.py`), Sauvola thresholding and projection-profile deskew (`preprocess.py`), and Latin↔Cyrillic transliteration (`text.py`) are written by hand on purpose. Do not replace them with library calls. OpenCV is used only for basic operations.
- Reused data, fonts and tools must be named in the module docstring, as in the "Reused (disclosed)" notes in `scripts/fetch_corpus.py` and `scripts/fetch_fonts.py`. Training images are only synthetic (our generator) or photographed by the team.
- Every experiment is scored with the same metrics (CER/WER) on the same validation/test set, so that rows in the results table can be compared.

## Environment and commands

Run every command from the repo root: scripts use relative paths (`data/`, `runs/`, `experiments/`, `fonts/`).

`.venv` is a **Linux** uv environment (Python 3.12, built on the Linux GPU machine used for training). It does not work on Windows. To set up on a new machine:
```
uv venv && uv pip install -e .
```

Data preparation (each step's output is the next step's input):
```
python scripts/fetch_corpus.py                                   # Leipzig corpora -> data/corpus/sentences_{latin,cyrillic}.txt
python scripts/fetch_fonts.py                                    # Google Fonts -> fonts/
python -m uzreader.synth --n 300000 --out data/synth/train
python -m uzreader.synth --n 6000 --out data/synth/val --seed 1  # always use a different seed for val
```

Training (the module docstring in `src/uzreader/train.py` has more examples):
```
python -m uzreader.train --name E1_crnn_synth --model crnn --train data/synth/train/labels.tsv --val data/synth/val/labels.tsv
python -m uzreader.train --name crnn_mix --model crnn --train data/synth/train/labels.tsv:0.7 data/real/train.tsv:0.3 --val data/real/val.tsv --init runs/E1_crnn_synth/best.pt
```
`--model` is `crnn` or `ctr` (CNN+Transformer). `--preproc` is `none|norm|binary`. `--hidden` and `--layers` are reused for the transformer's `d_model` and its encoder depth.

Inference and decoding (no training):
```
python -m uzreader.recognize --ckpt runs/<name>/best.pt line1.png line2.png
python -m uzreader.recognize --ckpt runs/<name>/best.pt --tsv data/real/val.tsv --decode beam --lm runs/lm/char5.pkl.gz
python -m uzreader.lm --order 5 --out runs/lm/char5.pkl.gz data/corpus/sentences_latin.txt data/corpus/sentences_cyrillic.txt
```

Tests (`pythonpath = src` is set in `pyproject.toml`): `pytest` runs all of them, and `pytest tests/test_decode_lm.py::test_beam_beats_greedy_by_summing_paths` runs one. Without a project environment on this Windows machine, run them through uv: `uv run --no-project --python 3.12 --with pytest --with numpy pytest`. Add `--with torch --with opencv-python-headless` to include `tests/test_recognize.py`, which is skipped without torch. There is no linter config.

`experiments/PLAN.md` lists the training and decoding runs with their commands, measured costs, and the outcome (E1–E3 done; final model E1 CRNN, greedy, chosen on synthetic val). `docs/TEAM_TASKS.md` lists each member's part and the shared interfaces. The web demo is in `app/` (`python -m app --ckpt runs/E1_crnn_synth/best.pt`); the public web app on Streamlit Community Cloud is `deploy/streamlit/streamlit_app.py`, which reuses `app.server`'s functions, so a change to the app's pipeline reaches both. The labeling tool is in `tools/label_page.py` and the evaluation script in `src/uzreader/evaluate.py`. `data/raw/` and `data/real/` stay empty until real pages are photographed and labeled; every real line is test data (`python -m uzreader.split --fractions 0 0 1`). Checkpoints are not in git.

**Never start a training run (`uzreader.train`) or another long compute job (large `uzreader.synth` generation, building the LM on the full corpus) without the user's explicit OK.** Big runs may go to a lab machine. Prepare the command and estimate the cost instead.

## Architecture

**`text.py` is the contract that ties the system together.**
- `normalize()` maps every apostrophe variant to a canonical oʻ/gʻ okina (U+02BB) or tutuq (U+02BC) and unifies quotes, dashes and whitespace. It runs on labels (`data.read_tsv`), on references and predictions (`metrics.OCRScore.add`), and in the synthetic generator. Any new data path or any baseline (Tesseract included) must go through it, or the CER comparisons become unfair.
- `CHARSET` is the model's output alphabet. Index i+1 is `CHARSET[i]`; index 0 is the CTC blank (`models.CTCCodec`). Each checkpoint stores its charset in `config.json`. Changing or reordering `CHARSET` makes every existing checkpoint unusable.
- `latin_to_cyrillic` produces the Cyrillic half of the synthetic data from Latin corpora (`--cyr-ratio`, default 0.5). `cyrillic_to_latin` is meant for the app.

**Data format.** Every dataset is a folder containing `labels.tsv` with lines of the form `<image path relative to the tsv>\t<text>`. Extra columns are ignored, and lines starting with `#` are comments. Real data is expected at `data/real/{train,val}.tsv`.

**Synthetic generator (`synth.py`).** It renders corpus fragments with fonts from `fonts/` plus the system fonts, keeping only fonts that contain every glyph in `REQUIRED`. It then adds photo degradations: paper texture, shadows, rotation/perspective, blur, noise and JPEG artifacts. `visual_text` draws the canonical ʻ/ʼ with whichever look-alike glyph the font has, so the model learns to read every variant while labels stay canonical. Generation runs in a multiprocessing pool.

**Models (`models.py`).** One shared `Backbone` (VGG-style CNN) turns a 1×48×W grayscale line into a B×C×(W/4) sequence: height is pooled ÷16 and then averaged away, width is pooled ÷4. A BiLSTM (`CRNN`) or a Transformer encoder (`CNNTransformer`) runs on top, followed by a linear layer to `num_classes`. The ÷4 width factor is assumed in `train.output_lengths` (`widths // 4`) and in `data.collate` (pads W to a multiple of 4, padding with white = 1.0). If you change the backbone's pooling, change both places.

**Batching (`data.py`).** Batches are sized by a padded-character budget (`--batch-chars`), not by a line count. Label length stands in for image width so the 300k images never need to be opened just to sort them. `BucketBatchSampler` takes `(offset, length, weight)` groups, which is how `path:weight` sources mix real and synthetic data at a fixed ratio within each batch. Training is step-based (`--steps`), not epoch-based.

**Training outputs.** Each run writes `runs/<name>/{best.pt,last.pt,log.csv,config.json}`. A checkpoint is `{"model", "config", "step", "val"}`, where `config` holds `model`, `model_kwargs`, `charset`, `height` and `preproc`, which is everything needed to rebuild the model for inference. Inference must apply the same `preproc` mode the model was trained with. When a run finishes, it appends one row to `experiments/results.csv`, which is the experiment comparison table for the report.

**Inference (`recognize.py`).** `Recognizer(checkpoint)` is the only supported way to run a trained model; the eval script and the web app call it. It rebuilds the model from the checkpoint's `config`, applies the training `preproc` and `height`, batches lines by a pixel budget, and returns one string per image in input order. Decoding is `greedy` (`CTCCodec.decode_greedy`) or `beam` (`decode.beam_search`, NumPy prefix beam search). Beam search can fuse a character LM (`lm.CharNgramLM`, Witten-Bell n-gram, pickled as `.pkl.gz`) with weights `alpha` (LM) and `beta` (per-character bonus). The LM is trained on the same corpus as the synthetic lines, so LM gains only count on real data.

**Preprocessing (`preprocess.py`).** `preprocess_page` returns every intermediate image (`gray`, `flat`, `binary`, `angle`) so the app can show before/after views. `line_preproc(mode)` is the per-line step used in both training and inference.

## Team ownership

Each member builds and commits their own part, each with their own Claude agent (details in `docs/TEAM_TASKS.md`):
- Sardorbek Suyunov (leader): recognition models, training, decoding, `recognize.py`
- Shohrux Shamuratov: Cyrillic data, preprocessing, line segmentation, labeling tool
- Kamoliddin Sharopov: Latin data, synthetic generator, real-data split
- Javohir Jo'rayev: evaluation, Tesseract baseline, web app

Stay inside the current user's part unless asked. Never write one member's code for another member to commit as their own.

## Commit conventions

Never add "Co-Authored-By" lines to commits. Do not include Claude attribution in commit messages or PR descriptions.
