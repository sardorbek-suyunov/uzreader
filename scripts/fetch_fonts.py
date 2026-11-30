"""Download free (OFL / UFL) fonts with Latin + Cyrillic (incl. ў қ ғ ҳ ʻ) coverage.

Reused (disclosed): Google Fonts repository, https://github.com/google/fonts
Fonts are only used to RENDER synthetic training lines. Files that lack a required
glyph are rejected automatically by uzreader.synth.usable_fonts().
"""
from pathlib import Path

import requests

BASE = "https://github.com/google/fonts/raw/main/"
FONTS = [
    "ofl/ptserif/PT_Serif-Web-Regular.ttf", "ofl/ptserif/PT_Serif-Web-Bold.ttf",
    "ofl/ptserif/PT_Serif-Web-Italic.ttf", "ofl/ptsans/PT_Sans-Web-Regular.ttf",
    "ofl/ptsans/PT_Sans-Web-Bold.ttf", "ofl/oldstandardtt/OldStandard-Regular.ttf",
    "ofl/oldstandardtt/OldStandard-Bold.ttf", "ofl/literata/Literata%5Bopsz,wght%5D.ttf",
    "ofl/lora/Lora%5Bwght%5D.ttf", "ofl/ebgaramond/EBGaramond%5Bwght%5D.ttf",
    "ofl/ibmplexserif/IBMPlexSerif-Regular.ttf", "ofl/ibmplexsans/IBMPlexSans%5Bwdth,wght%5D.ttf",
    "ofl/merriweather/Merriweather%5Bopsz,wdth,wght%5D.ttf",
    "ofl/sourceserif4/SourceSerif4%5Bopsz,wght%5D.ttf", "ofl/notoserif/NotoSerif%5Bwdth,wght%5D.ttf",
    "ofl/opensans/OpenSans%5Bwdth,wght%5D.ttf", "ofl/cormorantgaramond/CormorantGaramond%5Bwght%5D.ttf",
    "ofl/alegreya/Alegreya%5Bwght%5D.ttf", "ofl/ptmono/PTM55FT.ttf", "ofl/spectral/Spectral-Regular.ttf",
    "ofl/vollkorn/Vollkorn%5Bwght%5D.ttf", "ofl/montserrat/Montserrat%5Bwght%5D.ttf",
    "ofl/roboto/Roboto%5Bwdth,wght%5D.ttf", "ofl/firasans/FiraSans-Regular.ttf",
    "ufl/ubuntu/Ubuntu-Regular.ttf", "ofl/cousine/Cousine-Regular.ttf",
]

out = Path(__file__).resolve().parents[1] / "fonts"
out.mkdir(exist_ok=True)
for p in FONTS:
    name = p.rsplit("/", 1)[-1].replace("%5B", "[").replace("%5D", "]")
    dst = out / name
    if dst.exists():
        continue
    r = requests.get(BASE + p, timeout=60)
    r.raise_for_status()
    dst.write_bytes(r.content)
    print("ok", name)
