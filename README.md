# UzReader

OCR for phone photos of printed Uzbek text, in both Latin and Cyrillic script.
Team 15 (Phoenix TM), Artificial Intelligence [202602-SOC4040], IUT, Fall 2026.

Pipeline: photo → shadow removal, deskew, binarization → line segmentation → line recognizer trained from scratch (CNN + BiLSTM or CNN + Transformer, CTC) → editable text. Tesseract is the baseline.

## Use it

- **Online, nothing to install:** https://uzreader.streamlit.app. Open it on a phone or a computer, choose a photo or a PDF of a printed Uzbek page and press **Convert to text**. It runs on Streamlit Community Cloud's free servers and sleeps when nobody has used it for a while; the page then shows a button to wake it up, which takes about a minute. Files are sent to that server only to be read and are not saved. How it is deployed: `deploy/streamlit/README.md`.
- **On your own computer:** download `best.pt` from the [v1.0 release](https://github.com/sardorbek-suyunov/uzreader/releases/tag/v1.0), put it at `runs/E1_crnn_synth/best.pt`, and follow [Run the demo](#run-the-demo). Then nothing leaves your computer.

## Status

| Part | Owner | State |
|---|---|---|
| Recognition models, training, decoding, inference API | Sardorbek Suyunov | done; runs E1–E3 trained, final model E1 CRNN chosen (`experiments/PLAN.md`) |
| Cyrillic data, preprocessing, line segmentation | Shohrux Shamuratov | preprocessing, line segmentation and labeling tool done; real Cyrillic pages to do |
| Latin data, synthetic data generator | Kamoliddin Sharopov | generator done (300k lines); by-page split and synthetic-vs-real comparison done; real Latin data to do (`docs/LATIN_DATA.md`) |
| Evaluation, Tesseract baseline, web app | Javohir Jo'rayev | evaluation script, Tesseract baseline and demo app done; E1–E3 trained on his GPU; real-test numbers wait for `data/real/test.tsv` |

## Results so far

Synthetic validation set (6,000 lines, Latin and Cyrillic, rendered with a different seed from the training set). Every system is scored after `normalize()` with the same CER/WER code.

| System | What changed | CER % | WER % | ms/line (CPU) | Size MB | Selected |
|---|---|---|---|---|---|---|
| Tesseract 5 `uzb+uzb_cyrl` (baseline) | best of 3 Tesseract setups | 32.43 | 41.71 | 159 | 17.3 | |
| E2 CNN+Transformer (ours) | Transformer encoder instead of BiLSTM | 1.15 | 3.09 | 12.6 | 17.6 | |
| E3 CRNN (ours) | + illumination normalization | 0.96 | 2.48 | 11.9 | 15.4 | |
| **E1 CRNN (ours)** | CNN + BiLSTM, CTC, synthetic data only | **0.92** | **2.42** | 12.0 | 15.4 | ✔ |

E1 is the final model: lowest error, and E3's preprocessing step gave no gain. All three of our models were trained from scratch for 20,000 steps on synthetic lines only (training curves: `experiments/figures/training_curves.png`). Full table with per-script numbers and confusions: `experiments/eval/synth_val.md`. Synthetic lines are cleaner than real photos, so the real-photo test (`data/real/test.tsv`) is the number that counts.

## Install

Python 3.10+:
```
uv venv
uv pip install -e ".[dev]"
```

## Use

Run everything from the repo root.

```
python scripts/fetch_corpus.py                                    # text corpus for synthetic lines
python scripts/fetch_fonts.py                                     # fonts for synthetic lines
python -m uzreader.synth --n 300000 --out data/synth/train
python -m uzreader.synth --n 6000 --out data/synth/val --seed 1
python -m uzreader.split                                          # labelled pages -> data/real/{train,val,test}.tsv, by page
python scripts/synth_vs_real.py --script latin                    # where synthetic lines differ from real train lines
python -m uzreader.train --name E1_crnn_synth --model crnn --train data/synth/train/labels.tsv --val data/synth/val/labels.tsv
python -m uzreader.recognize --ckpt runs/E1_crnn_synth/best.pt line.png
python -m uzreader.evaluate --ckpt runs/E1_crnn_synth/best.pt          # our model vs Tesseract on data/real/test.tsv
pytest
```

## Run the demo

The web app (`app/`) reads a photo of a printed page, or a PDF, and returns the text in an editable box. It shows the preprocessing steps next to the text, and it can show the text in Latin or Cyrillic. It runs on a laptop CPU and needs no internet. It only loads saved weights and never trains.

**1. Install** (once, from the repo root, in PowerShell):
```powershell
uv venv
uv pip install -e .
```
On Windows this installs the CPU build of PyTorch, which is all the demo needs. The commands below call `.venv\Scripts\python` directly, so the venv does not have to be activated.

If `.venv` was copied from the Linux training machine it does not work on Windows. Without making a new venv, uv can start the app with everything it needs (step 3 then becomes this one command, from the repo root):
```powershell
$env:PYTHONPATH = "src"; uv run --no-project --python 3.12 --with torch --with numpy --with opencv-python-headless --with pillow --with fastapi --with "uvicorn[standard]" --with python-multipart --with pypdfium2 python -m app --ckpt runs/E1_crnn_synth/best.pt --device cpu
```

**2. Put the weights in place.** Checkpoints are not in git. Download `best.pt` of the final model from the [v1.0 release](https://github.com/sardorbek-suyunov/uzreader/releases/tag/v1.0) into `runs/E1_crnn_synth/`, or copy the chosen run's folder from the training machine so that `runs/<name>/best.pt` exists. Use the model the team chose on the synthetic validation set (for example `runs/E1_crnn_synth/best.pt`). If the demo uses beam search with the language model, copy `runs/lm/char5.pkl.gz` too.

**3. Start the app:**
```powershell
.venv\Scripts\python -m app --ckpt runs/<name>/best.pt
.venv\Scripts\python -m app --ckpt runs/<name>/best.pt --lm runs/lm/char5.pkl.gz --alpha 0.5 --beta 1.0   # beam search + LM
```
Pass the `--alpha`/`--beta` values chosen on synthetic val. The checkpoint and LM can also come from environment variables: `$env:UZREADER_CKPT = "runs/<name>/best.pt"`, then `.venv\Scripts\python -m app` (`UZREADER_LM` for the LM). The model loads once, before the server starts. A wrong path stops the app with an error right away.

**4. Open the browser** at http://127.0.0.1:8000 once the console prints `UzReader demo: open http://127.0.0.1:8000`. Add `--open` to open it automatically, or `--port 8001` if port 8000 is taken. Ctrl+C stops the server.

In the page:
- Choose or drop a JPG/PNG photo or a PDF, then press **Convert to text** (or Ctrl+Enter). iPhone HEIC photos must be exported as JPG first.
- A PDF is read page by page, at most 10 pages. Each page is turned into an image and goes through exactly the same steps as a photo; the PDF's own text layer is never used. The page text is separated by an empty line, and ‹ › switch pages in the image view.
- The numbered steps show the deskewed page (1), the shadow-removed page (2), the binary page (3) and the numbered line boxes (4).
- Edit the text in **Original**. **Latin** and **Cyrillic** show it converted with our `cyrillic_to_latin` and `latin_to_cyrillic` and are read-only, so switching views never loses an edit.
- **Copy** and **Download .txt** take the text that is shown. **Clear** starts over.

**Without trained weights** (to work on the app): `.venv\Scripts\python -m app.dev_checkpoint` writes an untrained `runs/dev_untrained/best.pt`. Start the app with it. The page shows a yellow "untrained" banner, and its text is gibberish.

Before presenting, run the exact start command on the presentation laptop and keep a few sample photos on it.

## Evaluation and the Tesseract baseline

`python -m uzreader.evaluate` scores our checkpoints and Tesseract on the same line images with the same metrics (`uzreader.metrics.OCRScore`, after `uzreader.text.normalize()`). It reports CER, WER and line accuracy, overall and per script, plus ms/line, size in MB and the most frequent character confusions. Results go to `experiments/eval/<name>.md` and `.csv`, with `_confusions.csv` and `_predictions.tsv` for error analysis.

```
python -m uzreader.evaluate --ckpt runs/A/best.pt runs/B/best.pt                     # data/real/test.tsv
python -m uzreader.evaluate --ckpt runs/A/best.pt --lm runs/lm/char5.pkl.gz          # + beam and beam+LM rows
python -m uzreader.evaluate --tsv data/synth/val/labels.tsv --ckpt runs/A/best.pt runs/B/best.pt   # synthetic val: choose between our models
```

- Team decision: models are trained on synthetic data only and chosen on the synthetic validation set (`data/synth/val/labels.tsv`), including decoding settings (`--alpha`, `--beta`). Real photographed lines are only the final test set: `data/real/test.tsv` is run once, when the final model is chosen, and never used to choose anything.
- Any TSV outside `data/real/` is marked "Not the real result" in the report. Synthetic val scores pick between our models, but they don't show how well a model reads real photos.
- Our models run on CPU by default (`--device`), like the demo laptop and Tesseract. ms/line is recognition time only, after one warm-up call. Tesseract runs one process per line through pytesseract, so its time includes starting that process.
- The `tessdata_best` `uzb` and `uzb_cyrl` models each load the other by default. So the `uzb` row runs `-l uzb+~uzb_cyrl` and the `uzb_cyrl` row runs `-l uzb_cyrl+~uzb`, to measure each model on its own. The `uzb+uzb_cyrl` row loads both.

### Installing Tesseract on Windows

Install Tesseract 5 (the UB Mannheim build) with winget:
```powershell
winget install --id UB-Mannheim.TesseractOCR --exact
```
It goes to `C:\Program Files\Tesseract-OCR\`, which the evaluation script finds by itself. It is not added to `PATH`. A binary elsewhere can be passed with `--tesseract-cmd` or the `TESSERACT_CMD` environment variable.

The installer only ships English. Download the Uzbek models from [tessdata_best](https://github.com/tesseract-ocr/tessdata_best) into a `tessdata/` folder at the repo root. This needs no admin rights, and git ignores the folder. Run from the repo root:
```powershell
New-Item -ItemType Directory -Force tessdata
$ProgressPreference = "SilentlyContinue"   # makes Invoke-WebRequest much faster
foreach ($m in "uzb", "uzb_cyrl") { Invoke-WebRequest "https://github.com/tesseract-ocr/tessdata_best/raw/main/$m.traineddata" -OutFile "tessdata\$m.traineddata" }
```
Check that Tesseract sees both models (it should list `uzb` and `uzb_cyrl`):
```powershell
$env:TESSDATA_PREFIX = "$PWD\tessdata"; & "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs
```
The evaluation script uses `./tessdata` automatically (or `--tessdata-dir`). We use `tessdata_best` because it is Tesseract's most accurate model set, which makes it the strongest baseline. The Tesseract tests in `tests/test_evaluate.py` are skipped when Tesseract or these models are missing.

## What we built and what we reused

Built by the team: the synthetic line generator, the preprocessing (shadow removal, Sauvola binarization, projection-profile deskew), Latin↔Cyrillic transliteration and text normalization, both recognition models and their training (no pretrained weights), CTC greedy and beam-search decoding, the character n-gram language model, and CER/WER from scratch.

Reused:
- **Text corpus:** Leipzig Corpora Collection, Uzbek Wikipedia 2021 and Uzbek news crawl 2011, 100K sentences each (CC BY). Used only as sentence sources for synthetic lines and for the character LM.
- **Fonts:** Google Fonts (OFL/UFL), used only to render synthetic lines.
- **Baseline:** Tesseract OCR 5 (Apache-2.0, UB Mannheim Windows build) with the `tessdata_best` `uzb` and `uzb_cyrl` models, called through pytesseract, for comparison only.
- **Libraries:** PyTorch, NumPy, OpenCV (basic image operations only), Pillow, fontTools, FastAPI/uvicorn and python-multipart (demo app), pypdfium2 (demo app: turns PDF pages into images; Apache-2.0/BSD-3-Clause), Streamlit (the public web app's page, `deploy/streamlit`), pytesseract.
