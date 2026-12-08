---
title: UzReader
emoji: 📖
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: OCR for printed Uzbek text, Latin and Cyrillic
---

# UzReader: read printed Uzbek text from a photo or PDF

Choose a phone photo (JPG or PNG) or a PDF of a printed Uzbek page, in Latin or Cyrillic script, and press **Convert to text**. You get the text back, can edit it, switch it between Latin and Cyrillic, and copy or download it. The page also shows each processing step: the cleaned-up page, the black-and-white page, and the lines that were found.

Tips for good results: photograph one page or one column so that it fills the frame, straight on, flat and evenly lit. A PDF is read page by page, at most 10 pages. Your file is sent to this server only to be read; it is not stored.

This is a student project (Team 15, Phoenix TM, IUT Artificial Intelligence course, Fall 2026). The recognizer is our own CNN + BiLSTM model with CTC, trained from scratch on synthetic Uzbek text lines; no pretrained models are used. Source code, training code, results and the list of everything we reused: https://github.com/sardorbek-suyunov/uzreader

## How this Space is built

**Not in use.** Hugging Face runs Docker Spaces only with a paid PRO plan (checked on 2026-12-07), so the public app runs on Streamlit Community Cloud instead (`deploy/streamlit/`). These files are kept for a team that has PRO: they start the custom page of the local demo app, which Streamlit cannot show.

This Space contains only a `Dockerfile` and this `README.md`; both are kept in the GitHub repository under `deploy/huggingface/`. At build time the Dockerfile downloads the released code (git tag `v1.0`) from GitHub and the trained model (`best.pt`) from the GitHub release, checks the model's SHA-256, and starts the same web app as the local demo (`python -m app ... --hosted`) on free CPU hardware. A free Space sleeps after about two days without visitors; the first visit then wakes it, which takes about a minute.

To publish a new version: make a new GitHub release with its tag and `best.pt`, then change `UZREADER_REF`, `MODEL_URL` and `MODEL_SHA256` in the Dockerfile here and in the Space.
