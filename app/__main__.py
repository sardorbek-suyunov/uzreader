"""Start the UzReader demo: python -m app --ckpt runs/<name>/best.pt [--lm runs/lm/char5.pkl.gz]

The checkpoint and LM can also come from the UZREADER_CKPT and UZREADER_LM environment
variables; a flag on the command line wins. The server listens on 127.0.0.1 only (this
computer) unless --host says otherwise, and the model is loaded once before it starts. It
never trains. The public web app (deploy/huggingface) runs it with --host 0.0.0.0 --hosted.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m app", description="UzReader demo web app")
    ap.add_argument("--ckpt", default=os.environ.get("UZREADER_CKPT"),
                    help="trained checkpoint (default: $UZREADER_CKPT)")
    ap.add_argument("--lm", default=os.environ.get("UZREADER_LM") or None,
                    help="character LM; turns on beam search + LM (default: $UZREADER_LM)")
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    ap.add_argument("--hosted", action="store_true", default=os.environ.get("UZREADER_HOSTED") == "1",
                    help="running on a public server: the page says files are sent to it "
                         "(default: $UZREADER_HOSTED=1)")
    args = ap.parse_args()
    if not args.ckpt:
        ap.error("give --ckpt runs/<name>/best.pt or set UZREADER_CKPT "
                 "(python -m app.dev_checkpoint makes an untrained one for development)")

    import uvicorn

    from .server import create_app

    try:
        app = create_app(args.ckpt, args.lm, args.device, args.beam, args.alpha, args.beta,
                         hosted=args.hosted)
    except FileNotFoundError as exc:
        sys.exit(f"error: {exc}")
    url = f"http://{args.host}:{args.port}"
    print(f"UzReader demo: open {url} in a browser (Ctrl+C stops it)", flush=True)
    if args.open:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
