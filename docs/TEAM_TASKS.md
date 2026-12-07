# Team tasks and interfaces

Each member builds their own part, following the split in Checkpoint 3. This file states what each part must deliver and the interfaces between parts, so the pieces fit together. Hand your section, plus `CLAUDE.md`, to your own Claude agent.

## Shared contract (do not change without telling the team)

| What | Rule |
|---|---|
| Line labels | A dataset is a folder with `labels.tsv`: `<image path relative to the tsv>\t<text>\t[page_id]\t[script]\t[labeler]`. Only the first two columns are read by training. |
| Text form | Labels are typed as printed; `uzreader.text.normalize()` makes them canonical. Every system (ours, Tesseract, uzocr-8b if used) is scored only after `normalize()`. |
| Alphabet | `uzreader.text.CHARSET` is the model's output alphabet. Changing it invalidates all trained models (owner: Sardorbek). |
| Real data split | Team decision (December 2026): models are trained and chosen on synthetic data only, and **every real line is test data**: `python -m uzreader.split --fractions 0 0 1` → `data/real/test.tsv`. Real lines are never used for training or model selection. |
| Running our model | Only via `uzreader.recognize.Recognizer(checkpoint)`; it returns one string per line image. Do not rebuild models from checkpoints by hand. |
| Metrics | `uzreader.metrics.OCRScore` (CER, WER, line accuracy, confusions). |

## Sardorbek Suyunov (leader): recognition models and training

Done: CRNN and CNN+Transformer CTC models, training script, greedy and beam-search decoding, character n-gram LM, `Recognizer` inference API and CLI, unit tests.
Done since: runs E1–E3 (trained on Javohir's GPU because lab access came too late), model selection on synthetic val, training curves (`scripts/plot_runs.py`). Final model: **E1 CRNN, greedy decoding**; the reasons are in `experiments/PLAN.md` under "Outcome".
Next: the final real-test number for E1 once `data/real/test.tsv` exists, and the recognition part of the report and slides.

## Shohrux Shamuratov: Cyrillic data, preprocessing, line segmentation

1. `segment_lines(...)` in `src/uzreader/preprocess.py`. Input is the output of `preprocess_page` (deskewed `gray`/`flat`/`binary`). Output is the line crops (or their boxes) in reading order, as grayscale arrays with a small margin above and below each line. It is used both for building the dataset and in the app.
2. A labeling tool in `tools/`: page photo → `preprocess_page` → `segment_lines` → show each crop → type the text → save crops and `labels.tsv` rows (with `page_id`, `script`, `labeler`).
3. Photograph and label Cyrillic pages. Target together with Kamoliddin: 1,500+ real lines.
4. Before/after examples of preprocessing for the report.

## Kamoliddin Sharopov: Latin data and the synthetic generator

1. Photograph and label Latin pages with the shared labeling tool, in the same format.
2. Improve `src/uzreader/synth.py` by comparing synthetic lines against real ones (blur, lighting, fonts, line height). Note what changed: a regenerated synthetic set is a new "data version" row in the results table.
3. Write the split script that builds `data/real/{train,val,test}.tsv` by page, with Shohrux.

## Javohir Jo'rayev: evaluation, baselines, web app

1. An evaluation script (`tools/` or `src/uzreader/evaluate.py`) that scores every system on `data/real/test.tsv`: our checkpoints via `Recognizer`, plus Tesseract (`uzb`, `uzb_cyrl`, and both) through `pytesseract`, all through `normalize()`. Report CER/WER overall and per script, ms per line, and model size, plus a confusion analysis (e.g. ў→у, қ→к, oʻ→o).
2. The local web app in `app/` (FastAPI and uvicorn are already dependencies): upload a photo → `preprocess_page` → `segment_lines` → `Recognizer` → editable text, with a Cyrillic→Latin toggle (`cyrillic_to_latin`) and before/after preprocessing images. It loads saved weights and never trains.
3. README "run the demo" steps.

## Everyone

Commit your own work under your own name. List every reused dataset, model, piece of code or tool in the README "Reused" section.
