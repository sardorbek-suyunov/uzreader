# Evaluation: synth_val

> **Not the real result: data/synth/val/labels.tsv is not under data/real/ (synthetic or development data). The real comparison is data/real/test.tsv.**

- Data: `data/synth/val/labels.tsv`, 6000 lines (latin 2969, cyrillic 3011, mixed 20)
- Date: 2026-12-03 20:34; CPU: Intel(R) Core(TM) i7-14650HX
- Tesseract v5.4.0.20240606, models from `C:\Users\admin\uzreader\tessdata`; `--psm 7`, 10 px white border; one process per line (pytesseract), so ms/line includes process start
- Tesseract uzb / uzb_cyrl rows use that model alone (`-l uzb+~uzb_cyrl`, `-l uzb_cyrl+~uzb`): by default each tessdata_best file also loads the other, so plain `-l uzb` would already be uzb+uzb_cyrl
- Our models: `runs/E1_crnn_synth/best.pt`, `runs/E2_ctr_synth/best.pt`, `runs/E3_crnn_norm/best.pt` on cpu, lines read in batches; size = checkpoint file
- ms/line: recognition only (images already in memory), after one warm-up call

Every output is scored by `uzreader.metrics.OCRScore` after `uzreader.text.normalize()`. CER and WER are corpus-level (total edits / total reference length). Line acc is the share of lines read exactly.

## Results

| System | CER % | WER % | Line acc % | CER % latin | CER % cyrillic | CER % mixed | WER % latin | WER % cyrillic | WER % mixed | ms/line | Size MB | Params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tesseract uzb | 61.86 | 71.21 | 22.85 | 30.74 | 93.97 | 68.79 | 40.73 | 100.68 | 86.21 | 138.3 | 13.0 |  |
| Tesseract uzb_cyrl | 59.42 | 73.52 | 20.47 | 89.90 | 27.99 | 43.95 | 107.58 | 40.57 | 62.07 | 67.3 | 4.3 |  |
| Tesseract uzb+uzb_cyrl | 32.43 | 41.71 | 42.57 | 32.80 | 32.05 | 34.39 | 41.57 | 41.81 | 58.62 | 159.2 | 17.3 |  |
| E1_crnn_synth greedy | 0.92 | 2.42 | 95.62 | 0.74 | 1.10 | 5.73 | 2.13 | 2.67 | 10.34 | 12.0 | 15.4 | 3.84M |
| E2_ctr_synth greedy | 1.15 | 3.09 | 94.50 | 0.86 | 1.43 | 6.37 | 2.60 | 3.54 | 17.24 | 12.6 | 17.6 | 4.39M |
| E3_crnn_norm greedy | 0.96 | 2.48 | 95.53 | 0.77 | 1.15 | 3.18 | 2.22 | 2.72 | 6.90 | 11.9 | 15.4 | 3.84M |

## Most frequent character confusions

`ref→hyp count`; ∅ is a missing or extra character, ␣ a space.

| System | Confusions |
|---|---|
| Tesseract uzb | ␣→∅ 5429, а→a 4601, а→∅ 3694, и→∅ 3201, a→∅ 2974, i→∅ 2679, р→p 1605, н→∅ 1586, л→∅ 1557, l→∅ 1402 |
| Tesseract uzb_cyrl | a→а 5021, ␣→∅ 4066, a→∅ 3448, i→∅ 3124, а→∅ 2559, и→∅ 2093, o→∅ 1939, l→∅ 1581, n→п 1500, r→∅ 1404 |
| Tesseract uzb+uzb_cyrl | ␣→∅ 4924, а→∅ 3049, a→∅ 3038, i→∅ 2677, и→∅ 2576, l→∅ 1415, н→∅ 1314, r→∅ 1306, o→∅ 1304, n→∅ 1250 |
| E1_crnn_synth greedy | ␣→∅ 111, а→∅ 44, i→∅ 34, a→∅ 31, р→∅ 30, и→∅ 29, о→∅ 25, л→∅ 23, н→∅ 23, o→∅ 22 |
| E2_ctr_synth greedy | ␣→∅ 178, а→∅ 77, и→∅ 61, i→∅ 55, н→∅ 52, a→∅ 48, р→∅ 39, о→∅ 37, л→∅ 37, .→∅ 34 |
| E3_crnn_norm greedy | ␣→∅ 105, и→∅ 37, а→∅ 35, a→∅ 34, i→∅ 29, р→∅ 27, .→∅ 24, н→∅ 24, о→∅ 22, o→∅ 21 |
