"""UzReader: OCR for photographed Uzbek text (Latin + Cyrillic)."""
import sys

# On Windows, output redirected to a file or pipe uses the ANSI code page (cp1252), which
# cannot encode Cyrillic or ʻ/ʼ: printing a sample prediction would crash a training run
# that logs to a file. Force UTF-8 for every uzreader command.
for _stream in (sys.stdout, sys.stderr):
    if (getattr(_stream, "encoding", "") or "").lower().replace("-", "") != "utf8" \
            and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass
