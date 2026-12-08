# Public web app on Streamlit Community Cloud

https://uzreader.streamlit.app runs `streamlit_app.py` from this folder. Visitors choose a photo or a PDF of a printed Uzbek page, press **Convert to text**, see each processing step and the lines that were found, switch the text between Latin and Cyrillic, correct it and download it.

The page is new, but the work behind it is the same as in the local demo app (`app/`): the same functions open the file (`open_photo`, `open_pdf`), clean the page (`preprocess_page`), find the lines (`segment_lines`) and read them (`Recognizer`, greedy decoding). Streamlit Community Cloud hosts it for free from the public GitHub repository.

## Files

- `streamlit_app.py`: the page.
- `requirements.txt`: the Python packages Streamlit Cloud installs. It sits next to the entrypoint, so Streamlit Cloud uses it rather than the root `pyproject.toml`. PyTorch is the CPU-only build.
- `.streamlit/config.toml`: the 20 MB upload limit and the colours of the local app.

The trained model is not in git. On its first start the app downloads `best.pt` from the [v1.0 release](https://github.com/sardorbek-suyunov/uzreader/releases/tag/v1.0), checks its SHA-256 (`b0e0e4d7…f007026`) and keeps it until the server restarts. For a new model, make a new release and change `MODEL_URL` and `MODEL_SHA256` in `streamlit_app.py`.

## Deploy (once)

Needs: the repository is public, and the v1.0 release has `best.pt` attached.

1. Go to https://share.streamlit.io and sign in with the GitHub account that owns the repository.
2. **Create app** → deploy a public app from GitHub.
3. Repository `sardorbek-suyunov/uzreader`, branch `master`, main file path `deploy/streamlit/streamlit_app.py`.
4. App URL: `uzreader` (gives https://uzreader.streamlit.app; if it is taken, pick another and update the links in the root README).
5. Advanced settings → Python version **3.12**. No secrets are needed.
6. **Deploy.** The first build installs PyTorch and takes a few minutes. After that, every push to `master` updates the app.

A free app sleeps when nobody has used it for a while. The next visitor sees a button to wake it up, which takes about a minute (the model is downloaded again).

## Run it locally

From the repository root, with uv installed:
```powershell
uv run --no-project --python 3.12 --with-requirements deploy/streamlit/requirements.txt streamlit run deploy/streamlit/streamlit_app.py
```
It uses `runs/E1_crnn_synth/best.pt` if that file exists, or the file named by `UZREADER_CKPT`; otherwise it downloads the release model. uv prints a warning that it ignores the `--extra-index-url` line; that is fine on Windows, where the normal PyTorch build is already CPU-only. Tests: `tests/test_streamlit_app.py`.
