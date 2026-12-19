"""Page-text filters applied at load time (shards built before a filter existed stay usable).

`utf8_as_cp1252`: UTF-8 Japanese that a PDF producer decoded as cp1252/latin-1 (e.g. "æ—¥æœ¬" = "日本").
The build-time quality score counts Latin-1 letters as valid, so these pages pass as clean (about 0.06 % of NDL pages).
"""
from __future__ import annotations

import re

_CJK = re.compile(r"[぀-ヿ㐀-鿿]")


def utf8_as_cp1252(text: str) -> bool:
    """True if a substantial part of `text` is UTF-8 Japanese mis-decoded as cp1252 (re-decoding yields CJK)."""
    hi = sum(1 for c in text if 0xC0 <= ord(c) <= 0xFF)
    if hi < 20 or hi < 0.1 * len(text):
        return False
    fixed = text.encode("cp1252", errors="ignore").decode("utf-8", errors="ignore")
    return len(_CJK.findall(fixed)) >= 10
