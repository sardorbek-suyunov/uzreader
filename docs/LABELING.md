# Label a page

Take photos and record their sources using the [real data guide](LATIN_DATA.md).
Run the labeler from the repository root with Windows Python and Tkinter.

```powershell
$env:PYTHONPATH = "src"
uv run --no-project --python 3.12 --with numpy --with opencv-python-headless --with pillow python -m tools.label_page
```

If UzReader is already installed in your active Python environment, run
`python -m tools.label_page`.

1. Browse to a photo, enter a unique page ID such as `lat_tarix7_003` or
   `cyr_roman_01`, select the matching script, and enter your labeler name.
   Click **Open page**.
2. Type exactly what is printed. Use your normal Uzbek keyboard or paste
   characters such as ў қ ғ ҳ and oʻ gʻ. Any apostrophe style is fine.
3. **Enter** saves the crop and text and goes to the first unfinished line.
   **Skip** (Esc) marks an unreadable or bad crop as done without a label.
   **Back** (Alt+Left) opens the preceding crop, with its saved text if any.
   Enter replaces its label. Skip removes its label and output crop.
4. For a crop containing two lines, click **Split hint**. For one printed
   line broken across crops, click **Merge hint**. The hint is recorded with
   the line index in the local session JSON. Skip the bad crop and share the
   page ID, line number, and hint with Shohrux.

Run one labeler window per checkout. To resume, reopen the same photo with
the same page ID and script in that checkout. The local `.labeling/` cache
preserves crop coordinates, skips, and hints. Keep this cache locally for
as long as you may need to resume or edit that page.

Commit the labeled PNGs in `data/raw/<script>/img/` and the corresponding
`labels.tsv`. Keep source photos under the ignored `pages/` folder or
outside the repository. Each UTF-8 TSV row has relative image path,
transcription, page ID, script, and labeler, in that order.

## Export report images

Run from the repository root.

```powershell
$env:PYTHONPATH = "src"
uv run --no-project --python 3.12 --with numpy --with opencv-python-headless --with pillow python -m experiments.preprocessing.preview "path/to/page.jpg"
```

The four images are written to `experiments/preprocessing/output/<photo-stem>/`.
The boxes are drawn on the deskewed grayscale page so the coordinates
align with the flattened and binary stages. The output directory is ignored.
