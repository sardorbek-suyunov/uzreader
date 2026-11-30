# UzReader

OCR for phone photos of printed Uzbek text, in both Latin and Cyrillic script.
Team 15 (Phoenix TM), Artificial Intelligence [202602-SOC4040], IUT, Fall 2026.

Pipeline: photo → shadow removal, deskew, binarization → line segmentation → line recognizer trained from scratch (CNN + BiLSTM or CNN + Transformer, CTC) → editable text. Tesseract is the baseline.

## Status

| Part | Owner | State |
|---|---|---|
| Recognition models, training, decoding, inference API | Sardorbek Suyunov | code done; training runs pending (`experiments/PLAN.md`) |
| Cyrillic data, preprocessing, line segmentation | Shohrux Shamuratov | preprocessing done; segmentation, labeling tool, real data to do |
| Latin data, synthetic data generator | Kamoliddin Sharopov | generator done (300k lines); by-page split and synthetic-vs-real comparison done; real Latin data to do (`docs/LATIN_DATA.md`) |
| Evaluation, Tesseract baseline, web app | Javohir Jo'rayev | to do |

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
pytest
```

Demo app: see `app/` (in progress).

## What we built and what we reused

Built by the team: the synthetic line generator, the preprocessing (shadow removal, Sauvola binarization, projection-profile deskew), Latin↔Cyrillic transliteration and text normalization, both recognition models and their training (no pretrained weights), CTC greedy and beam-search decoding, the character n-gram language model, and CER/WER from scratch.

Reused:
- **Text corpus:** Leipzig Corpora Collection, Uzbek Wikipedia 2021 and Uzbek news crawl 2011, 100K sentences each (CC BY). Used only as sentence sources for synthetic lines and for the character LM.
- **Fonts:** Google Fonts (OFL/UFL), used only to render synthetic lines.
- **Baseline:** Tesseract OCR (`uzb`, `uzb_cyrl`), for comparison only.
- **Libraries:** PyTorch, NumPy, OpenCV (basic image operations only), Pillow, fontTools, FastAPI/uvicorn, pytesseract.
