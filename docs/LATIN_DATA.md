# Real Latin data: how we photograph, label and split it (owner: Kamoliddin)

Real photographed lines do three jobs: they are the only honest test set, they let us pick models on `data/real/val.tsv`, and they show what the synthetic generator gets wrong. Shohrux collects the Cyrillic half the same way.

## Target

- Team target: **1,500+ real lines**, so **about 750+ Latin lines**.
- Count **pages**, not only lines: the split is by page, so val and test each need several Latin pages. Aim for **30+ Latin pages** of 20–40 lines each rather than 10 dense pages.
- Variety matters more than volume. Each new source adds fonts and paper the model hasn't seen.

## What to photograph

| Mix in | Examples |
|---|---|
| Different printed sources | school textbooks, novels, newspapers, magazines, brochures, printed notices |
| Different fonts | serif and sans, bold and italic headings, small print (footnotes, captions) |
| Different paper | matte, glossy (glare), thin newsprint (text showing through), yellowed |
| Different conditions | daylight, a desk lamp from one side, a hand or phone shadow, slight tilt (up to ~15°), a page curving near the spine |

Take photos the way an app user would: hand-held phone, the whole page or half of it, text in focus. Don't use a scanner, and don't stage perfect shots.

Skip:
- handwriting
- pages that are mostly tables or formulas
- anything personal (IDs, forms with names, other people's documents)
- the same page twice

Write the source down for each page (book title or newspaper and date). The report needs it.

## Names and folders

- `page_id`: `lat_<source>_<nn>`, for example `lat_tarix7_003` or `lat_xalqsozi-2026-11-20_01`. Each page_id must be unique across the team, which the `lat_` / `cyr_` prefix guarantees.
- Page photos: `data/raw/latin/pages/<page_id>.jpg`. Phone photos are 3–5 MB each, so **agree with the team before committing them**. The line crops and `labels.tsv` are small and do go in git.
- The labelling tool (Shohrux, `tools/`) writes the line crops and the `labels.tsv` rows: `<crop>\t<text>\t<page_id>\tlatin\tkamoliddin`.

## Labelling rules (same for both scripts)

1. Type **exactly what is printed**: same capitals, punctuation, numbers, and the hyphen at a line end ("bilim-").
2. Any apostrophe is fine (o', o‘, oʻ): `normalize()` makes them canonical. Don't spend time on it.
3. **Don't fix the print.** If the book has a typo, the label keeps the typo.
4. Don't expand abbreviations ("t.y." stays "t.y.").
5. A line that is cut off, smudged or unreadable: **skip it**, don't guess.
6. A crop that holds two lines, or half a line, is a segmentation error: skip it and tell Shohrux.

## After labelling: split, then compare with synthetic data

```
python -m uzreader.split                       # all data/raw/**/labels.tsv -> data/real/{train,val,test}.tsv
python scripts/synth_vs_real.py --real data/real/train.tsv --synth data/synth/val/labels.tsv --script latin
```

- `uzreader.split` puts each page in exactly one split (70/15/15 by lines, Latin and Cyrillic in every split). It writes `data/real/split.json`. **Commit that file:** it pins each page to its split, so later runs only place new pages and never move an old test page into train. It also warns about labels with characters outside the alphabet; fix those labels first.
- `synth_vs_real.py` compares image statistics of real train lines with synthetic ones. Every row marked "synth higher/lower" names the generator setting to change in `src/uzreader/synth.py`. After a change, regenerate the synthetic set and re-run the comparison. Each regenerated set is a **new data version** row in `experiments/results.csv`, so write down what changed.
- Never use `test.tsv` for any of this. The script refuses it.

## For the report and the Q&A

- Number of pages and lines per source, time spent, and the split table that `uzreader.split` prints.
- The before/after table from `synth_vs_real.py` for each generator change, with `samples.png`.
- Be ready to explain: why we split by page and not by line, why the manifest never moves old pages, and what each statistic measures.
