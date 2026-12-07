# UzReader public web app, for a Hugging Face Docker Space (free CPU hardware).
#
# The Space holds only this file and README.md. At build time it downloads the released
# code (git tag UZREADER_REF) from GitHub and the trained model from that GitHub release,
# and checks the model's SHA-256, so the web app runs exactly the released version.
# Nothing is trained here. See deploy/huggingface/README.md in the GitHub repository.
#
# Reused (disclosed): the python:3.12-slim image, PyTorch (CPU build), NumPy, OpenCV,
# Pillow, FastAPI, Uvicorn, python-multipart and pypdfium2, as in the local demo.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir numpy opencv-python-headless pillow fastapi "uvicorn[standard]" \
       python-multipart pypdfium2

# Hugging Face runs Docker Spaces as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user
WORKDIR /home/user

ARG UZREADER_REF=v1.0
ARG MODEL_URL=https://github.com/sardorbek-suyunov/uzreader/releases/download/v1.0/best.pt
ARG MODEL_SHA256=b0e0e4d73952467e896d399e4b2e83ce61cc3b40543a152ddc61ea887f007026
RUN git clone --depth 1 --branch "$UZREADER_REF" https://github.com/sardorbek-suyunov/uzreader.git uzreader
WORKDIR /home/user/uzreader
RUN mkdir -p runs/E1_crnn_synth \
    && python -c "import urllib.request, sys; urllib.request.urlretrieve(sys.argv[1], 'runs/E1_crnn_synth/best.pt')" "$MODEL_URL" \
    && echo "$MODEL_SHA256  runs/E1_crnn_synth/best.pt" | sha256sum -c -

ENV PYTHONPATH=src UZREADER_HOSTED=1 OMP_NUM_THREADS=2
EXPOSE 7860
CMD ["python", "-m", "app", "--ckpt", "runs/E1_crnn_synth/best.pt", "--device", "cpu", \
     "--host", "0.0.0.0", "--port", "7860", "--hosted"]
