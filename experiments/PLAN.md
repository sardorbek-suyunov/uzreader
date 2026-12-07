# Experiment plan: recognition models (owner: Sardorbek)

Nothing here runs automatically. Each run is started by hand, on the lab machine or wherever is chosen.

## Before running on a new machine

1. `git clone` the repo, then `uv venv && uv pip install -e .`. The lab PCs (Dell Alienware Aurora, 24-core CPU, 64 GB RAM, 12 GB GDDR7 GPU, which matches an RTX 5070) have a Blackwell GPU. It needs a PyTorch build for CUDA 12.8 or newer, and the default Windows wheel is CPU-only, so install it explicitly: `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`. Check with `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"`.
2. Synthetic data is not in git. Either copy `data/synth/` over (300k + 6k PNGs) or rebuild it:
   `python scripts/fetch_corpus.py && python scripts/fetch_fonts.py`, then
   `python -m uzreader.synth --n 300000 --out data/synth/train` and
   `python -m uzreader.synth --n 6000 --out data/synth/val --seed 1`.
3. Set `--workers` to the machine's CPU cores minus 2 or so. The default is 12; Windows does better with 4 to 8.

## Outcome (December 2026)

Lab access did not come in time, so E1–E3 were trained on Javohir's laptop (RTX 5050 Laptop GPU, 8 GB, Windows, PyTorch 2.11 + cu128, `--workers 6`), 20,000 steps each, on synthetic data only:

| Run | Model | Preproc | Params | Train time | Best step | Synthetic-val CER | WER | Line acc |
|---|---|---|---|---|---|---|---|---|
| E1 | CRNN | none | 3.84M | 61 min | 18,000 | **0.90%** | 2.34% | 95.7% |
| E2 | CNN+Transformer | none | 4.39M | 47 min | 20,000 | 1.10% | 2.93% | 94.8% |
| E3 | CRNN | norm | 3.84M | 48 min | 18,000 | 0.92% | 2.39% | 95.7% |

Numbers from `experiments/results.csv`; curves in `experiments/figures/training_curves.png` (`python scripts/plot_runs.py`). The full comparison with Tesseract, per script and with confusions, is `experiments/eval/synth_val.md` (best Tesseract setup: 32.4% CER).

**Final model: E1 (CRNN, no preprocessing), greedy decoding.** It has the lowest CER; E3 is within noise of it but adds a preprocessing step for no gain; E2 is worse on every measure and its checkpoint is larger. The choice was fixed on synthetic val before any real test line was read.

Not run, and why:
- E4 (binarization) and E7 (capacity / learning rate): left out for time. Each would be one more ~1 h run on the same laptop.
- E5 and E6 (training on real lines): dropped. The team did not collect enough real lines to train on, so every real line goes to the test set (`python -m uzreader.split --fractions 0 0 1`).
- D0–D2 (beam search + character LM): skipped. The LM is trained on the corpus that also produced the synthetic lines, so tuning it on synthetic val would overstate its gain, and there is no real val set to tune it on.

Notes from the runs:
- E1 and E3 exited with code 127 after printing `FINAL`. Everything (checkpoints, `log.csv`, the `results.csv` row) is written before that line, so the results are complete; it is most likely the Windows DataLoader workers failing during shutdown.
- E1 slowed from ~0.13 to ~0.21 s/step after step ~10,000 because the 8 GB GPU ran out of memory and the NVIDIA driver started spilling into system RAM. This costs speed only. To avoid it, turn off "CUDA – Sysmem Fallback Policy" in the NVIDIA Control Panel or lower `--batch-chars`.

## Cost estimate (measured)

On the RTX 5050 Laptop GPU (8 GB), a 20,000-step run including the 10 evaluations takes about 47–48 minutes for either model (≈ 0.14 s/step); E1 took 61 minutes because of the memory spill described above. An earlier aborted attempt on an RTX 4080 Laptop GPU showed 0.21 s/step, but that figure included warm-up.

## Runs

All runs write `runs/<name>/` and add a row to `experiments/results.csv`.

| # | Question | Command (from repo root) |
|---|---|---|
| E1 | Baseline: CRNN, synthetic only | `python -m uzreader.train --name E1_crnn_synth --model crnn --train data/synth/train/labels.tsv --val data/synth/val/labels.tsv --steps 20000 --eval-every 2000 --note "synthetic only, no preprocessing"` |
| E2 | Architecture: CNN+Transformer | same as E1 with `--name E2_ctr_synth --model ctr --hidden 256 --layers 4` |
| E3 | Preprocessing: illumination normalization | E1 with `--name E3_crnn_norm --preproc norm` |
| E4 | Preprocessing: Sauvola binarization | E1 with `--name E4_crnn_binary --preproc binary` |
| E5 | Data: add our real lines (needs `data/real/`) | `python -m uzreader.train --name E5_crnn_mix --model crnn --train data/synth/train/labels.tsv:0.7 data/real/train.tsv:0.3 --val data/real/val.tsv --init runs/E1_crnn_synth/best.pt --steps 10000` |
| E6 | Best architecture + preprocessing from E1–E4, with real data | like E5 with the winning `--model` / `--preproc` |
| E7 | Capacity / learning rate | best setup with `--cnn-width 64`, or `--hidden 384`, or `--lr 5e-4` (one change per run) |

Decoding experiments (inference only, minutes on any machine):

| # | Question | Command |
|---|---|---|
| D0 | Build the character LM (CPU, a few minutes, a few GB RAM) | `python -m uzreader.lm --order 5 --out runs/lm/char5.pkl.gz data/corpus/sentences_latin.txt data/corpus/sentences_cyrillic.txt` (try `--order 4/6`, compare the held-out bits/char) |
| D1 | Greedy vs beam | `python -m uzreader.recognize --ckpt runs/<best>/best.pt --tsv data/real/val.tsv --decode beam --note beam10` |
| D2 | Beam + LM, tune alpha/beta on val | add `--lm runs/lm/char5.pkl.gz --alpha 0.3 --beta 0.5` (try a small grid) |

## Rules for a fair comparison

- With no real val set, models and decoding settings are chosen on synthetic val (`data/synth/val`, 6,000 lines, a different seed from train), with speed (ms/line) and checkpoint size as tie-breakers.
- `data/real/test.tsv` (all real lines) is read once, at the end, by the already-chosen model and by Tesseract, for the final table only. Nothing is tuned on it.
- The LM is trained on the corpus that also produced the synthetic lines, so LM results on synthetic val are optimistic. Report LM results on real data only.
- Synthetic val is cleaner than real photos, so the real-test CER will be higher. The gap between the two is a result to report, not a number to hide.
