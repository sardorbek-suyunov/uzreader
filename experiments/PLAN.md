# Experiment plan: recognition models (owner: Sardorbek)

Nothing here runs automatically. Each run is started by hand, on the lab machine or wherever is chosen.

## Before running on a new machine

1. `git clone` the repo, then `uv venv && uv pip install -e .`. The lab PCs (Dell Alienware Aurora, 24-core CPU, 64 GB RAM, 12 GB GDDR7 GPU, which matches an RTX 5070) have a Blackwell GPU. It needs a PyTorch build for CUDA 12.8 or newer, and the default Windows wheel is CPU-only, so install it explicitly: `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`. Check with `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"`.
2. Synthetic data is not in git. Either copy `data/synth/` over (300k + 6k PNGs) or rebuild it:
   `python scripts/fetch_corpus.py && python scripts/fetch_fonts.py`, then
   `python -m uzreader.synth --n 300000 --out data/synth/train` and
   `python -m uzreader.synth --n 6000 --out data/synth/val --seed 1`.
3. Set `--workers` to the machine's CPU cores minus 2 or so. The default is 12; Windows does better with 4 to 8.

## Cost estimate

The only measurement so far: E1 (CRNN, 3.84M parameters, `--batch-chars 2400`, 20 workers) ran at about **0.21 s/step** in an earlier attempt on the team leader's laptop (RTX 4080 Laptop GPU, 12 GB, under Linux). That attempt was stopped at step ~100, so the figure includes warm-up. At that speed 20,000 steps take **about 70 minutes**. A desktop or server GPU in the lab should be faster; an older lab GPU may be slower. A ~300-step timing run on the lab machine gives its real speed. CNN+Transformer is expected to be somewhat slower; this has not been measured. GPU memory use has not been measured either, but with batches of about 64 lines of 48 px height these models should need only a few GB.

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

- Synthetic-val CER is only a sanity check. Compare E1–E4 on `data/real/val.tsv` too (`python -m uzreader.recognize --ckpt ... --tsv data/real/val.tsv`) as soon as real data exists.
- Choose models and decoding settings on `data/real/val.tsv`. Run `data/real/test.tsv` once at the end, for the final table only.
- The LM is trained on the corpus that also produced the synthetic lines, so LM results on synthetic val are optimistic. Report LM results on real data only.
- Final choice: by real-test CER, with speed (ms/line) and checkpoint size as tie-breakers, as promised in Checkpoint 3.
