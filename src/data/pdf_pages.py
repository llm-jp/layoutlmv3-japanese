"""PDF -> per-page (224x224 JPEG, text lines, quality signals) with MuPDF.

Coordinate contract (why text and image agree): everything is expressed in the
frame of `page.rect`, which MuPDF defines AFTER applying /Rotate and the crop
box (origin moved to 0,0).  `page.get_pixmap(matrix=...)` renders that same
frame and `page.get_text(...)` returns bboxes in that frame, so normalizing a
text bbox by `page.rect` lines up with the squashed render for rotated pages
too.

Rendering is squashed: x and y use separate zoom factors so the pixmap is
exactly `ss*size` square, then PIL downsizes to `size` (anti-aliasing).
"""
from __future__ import annotations

import io
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pymupdf
from PIL import Image

logger = logging.getLogger(__name__)

# "format error: cmsOpenProfileFromMem failed" etc. are harmless noise.
pymupdf.TOOLS.mupdf_display_errors(False)
if hasattr(pymupdf.TOOLS, "mupdf_display_warnings"):
    pymupdf.TOOLS.mupdf_display_warnings(False)

# ---- character classes (code point ranges) -------------------------------
_VALID_RANGES = [
    (0x21, 0x7E),          # ASCII printable (incl. digits; space is stripped before counting)
    (0xA0, 0xFF),          # Latin-1
    (0x370, 0x4FF),        # Greek / Cyrillic (math, names)
    (0x2000, 0x206F),      # general punctuation
    (0x2100, 0x2BFF),      # letterlike, arrows, math, enclosed alnum, shapes (Japanese docs use them)
    (0x3000, 0x30FF),      # CJK symbols/punct, hiragana, katakana
    (0x31F0, 0x31FF),      # katakana extension
    (0x3200, 0x33FF),      # enclosed CJK, CJK compatibility
    (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2FA1F),  # ideographs
    (0xFF00, 0xFFEF),      # full/half-width forms (excludes U+FFFD)
]
_HIRA = [(0x3040, 0x309F)]
_KANA = [(0x30A0, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)]
_KANJI = [(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2FA1F)]
_PUA = [(0xE000, 0xF8FF), (0xF0000, 0x10FFFF)]


def _regex(ranges: list[tuple[int, int]]) -> re.Pattern[str]:
    return re.compile("[" + "".join(f"\\U{a:08x}-\\U{b:08x}" for a, b in ranges) + "]")


_VALID_RE, _HIRA_RE, _KANA_RE = _regex(_VALID_RANGES), _regex(_HIRA), _regex(_KANA)
_KANJI_RE, _PUA_RE = _regex(_KANJI), _regex(_PUA)
_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")

# ---- thresholds for flags (raw signals are stored so these can be recalibrated)
SCAN_IMAGE_COVER = 0.8      # image covers >= 80% of the page ...
INVISIBLE_FRAC = 0.5        # ... or >= 50% of glyphs are render-mode 3 (OCR layer)
LOW_TEXT_CHARS = 30
MOJI_VALID_FRAC = 0.8       # < 80% chars in valid classes
MOJI_BAD_FRAC = 0.05        # U+FFFD or private-use > 5%
MOJI_MIN_JA, MOJI_HIRA_SHARE = 100, 0.02   # >=100 Japanese chars but < 2% hiragana


@dataclass
class PageResult:
    page: int
    page_size: list[float]
    lines: list[dict]
    quality: dict
    jpgs: dict[int, bytes] = field(default_factory=dict)   # {224: ..., 448: ...}


@dataclass
class PdfResult:
    status: str                      # "ok" or "error:<reason>"
    n_pages: int = 0
    pages: list[PageResult] = field(default_factory=list)
    n_page_errors: int = 0
    truncated: bool = False          # time budget hit before all selected pages were done


def norm_box(bbox, rect) -> list[int]:
    """bbox (pt, in page.rect frame) -> [x0,y0,x1,y1] ints in 0..1000, clamped and ordered."""
    w, h = rect.width, rect.height
    xs = [round(1000 * (bbox[i] - rect.x0) / w) for i in (0, 2)]
    ys = [round(1000 * (bbox[i] - rect.y0) / h) for i in (1, 3)]
    cl = lambda v: max(0, min(1000, v))  # noqa: E731
    return [cl(min(xs)), cl(min(ys)), cl(max(xs)), cl(max(ys))]


def clean_text(s: str) -> str:
    return _CTRL_RE.sub(" ", s).strip()


def extract_lines(page: pymupdf.Page) -> list[dict]:
    """Text lines in reading order (MuPDF `sort=True`: blocks by y then x).

    TEXTFLAGS_TEXT avoids decoding embedded images (slow on scans).
    """
    rect = page.rect
    rot = page.rotation_matrix   # get_text bboxes are in the UNrotated frame; page.rect is rotated
    d = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT, sort=True)
    lines = []
    for block in d["blocks"]:
        if block.get("type") != 0:
            continue
        for ln in block["lines"]:
            text = clean_text("".join(sp["text"] for sp in ln["spans"]))
            if text:
                lines.append({"text": text, "box": norm_box(pymupdf.Rect(ln["bbox"]) * rot, rect)})
    return lines


def text_signals(text: str) -> dict:
    """Character-class statistics over non-whitespace characters."""
    s = _WS_RE.sub("", text)
    n = len(s)
    n_hira, n_kana, n_kanji = (len(r.findall(s)) for r in (_HIRA_RE, _KANA_RE, _KANJI_RE))
    n_ja = n_hira + n_kana + n_kanji
    d = max(n, 1)
    return {
        "valid_frac": len(_VALID_RE.findall(s)) / d,
        "fffd_frac": s.count("�") / d,
        "pua_frac": len(_PUA_RE.findall(s)) / d,
        "n_ja": n_ja,
        "hira_share": n_hira / n_ja if n_ja else 0.0,
        "n_nonspace": n,
    }


def image_coverage(page: pymupdf.Page) -> tuple[float, int]:
    """Fraction of the page covered by images (sum of clipped bboxes) and image count.

    Coverage is taken as the max over the rotated and un-rotated page frames,
    so a full-page scan is detected even if image bboxes use the other frame.
    """
    infos = page.get_image_info()
    rects = [page.rect, (page.rect * page.derotation_matrix).normalize()]
    best = 0.0
    for r in rects:
        area = r.width * r.height
        cov = 0.0
        for info in infos:
            inter = pymupdf.Rect(info["bbox"]) & r
            if not inter.is_empty:
                cov += inter.get_area()
        best = max(best, min(1.0, cov / area) if area > 0 else 0.0)
    return best, len(infos)


def invisible_fraction(page: pymupdf.Page) -> float:
    """Share of glyphs drawn with text render mode 3 (invisible) = OCR layer on a scan."""
    inv = vis = 0
    for sp in page.get_texttrace():
        n = len(sp.get("chars", ()))
        if sp.get("type") == 3:
            inv += n
        else:
            vis += n
    return inv / (inv + vis) if inv + vis else 0.0


def build_quality(lines: list[dict], page: pymupdf.Page) -> dict:
    """Quality dict: n_chars, score, flags, raw signals.

    score = valid_frac * (1 - min(1, 10*fffd_frac)) * (1 - min(1, 10*pua_frac)) * hira_factor
      hira_factor = 1 if n_ja < MOJI_MIN_JA else min(1, 0.5 + 10*hira_share)
    i.e. the share of "plausible" characters, penalized by replacement chars,
    private-use glyphs, and kanji-only Japanese (CID-mapped garbage).  The score
    is text-only; scan/invisible-layer information lives in `flags`/`signals`.

    flags:
      scanned        image cover >= 0.8 and (invisible_frac >= 0.5 or n_chars < LOW_TEXT_CHARS)
      invisible_text invisible_frac >= 0.5
      mojibake       valid_frac < 0.8, or fffd/pua > 5%, or (n_ja >= 100 and hira_share < 0.02)
      low_text       n_chars < 30
    """
    sig = text_signals("".join(ln["text"] for ln in lines))
    cover, n_img = image_coverage(page)
    inv = invisible_fraction(page)
    n = sig["n_nonspace"]
    hira_factor = 1.0 if sig["n_ja"] < MOJI_MIN_JA else min(1.0, 0.5 + 10 * sig["hira_share"])
    score = (sig["valid_frac"] * (1 - min(1.0, 10 * sig["fffd_frac"]))
             * (1 - min(1.0, 10 * sig["pua_frac"])) * hira_factor)
    flags = []
    if cover >= SCAN_IMAGE_COVER and (inv >= INVISIBLE_FRAC or n < LOW_TEXT_CHARS):
        flags.append("scanned")
    if inv >= INVISIBLE_FRAC:
        flags.append("invisible_text")
    if n and (sig["valid_frac"] < MOJI_VALID_FRAC or sig["fffd_frac"] > MOJI_BAD_FRAC
              or sig["pua_frac"] > MOJI_BAD_FRAC
              or (sig["n_ja"] >= MOJI_MIN_JA and sig["hira_share"] < MOJI_HIRA_SHARE)):
        flags.append("mojibake")
    if n < LOW_TEXT_CHARS:
        flags.append("low_text")
    signals = {k: round(v, 4) if isinstance(v, float) else v for k, v in sig.items()}
    signals.update(image_cover=round(cover, 4), n_images=n_img,
                   invisible_frac=round(inv, 4), n_lines=len(lines))
    return {"n_chars": n, "score": round(score, 4), "flags": flags, "signals": signals}


def render_image(page: pymupdf.Page, width: int, height: int) -> Image.Image:
    """Render the whole page into exactly width x height pixels (squashed), RGB."""
    r = page.rect
    mat = pymupdf.Matrix(width / r.width, height / r.height)
    pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def render_square_jpeg(page: pymupdf.Page, size: int, oversample: int = 2, quality: int = 90) -> bytes:
    """Render at `oversample*size` per side, LANCZOS-downsize to size x size, JPEG."""
    big = render_image(page, oversample * size, oversample * size)
    img = big.resize((size, size), Image.Resampling.LANCZOS) if big.size != (size, size) else big
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def page_indices(n_pages: int, max_pages: int) -> list[int]:
    """All pages, or `max_pages` evenly spaced ones (deterministic; avoids front-matter bias)."""
    if n_pages <= max_pages:
        return list(range(n_pages))
    if max_pages == 1:
        return [0]
    return sorted({round(i * (n_pages - 1) / (max_pages - 1)) for i in range(max_pages)})


def open_pdf(src: Path | str | bytes) -> pymupdf.Document:
    if isinstance(src, (bytes, bytearray)):
        return pymupdf.open(stream=bytes(src), filetype="pdf")
    return pymupdf.open(str(src))




def process_pdf(src: Path | str | bytes, *, max_pages: int = 32, sizes: tuple[int, ...] = (224,),
                time_budget: float = 120.0,
                max_bytes: int = 300_000_000) -> PdfResult:
    """Process up to `max_pages` pages of one PDF; never raises on bad input.

    Text lines come from the PDF text layer (PyMuPDF).  Guards instead of signals (a C-level hang
    cannot be interrupted from Python): file-size cap, evenly-sampled page cap,
    and a wall-clock `time_budget` checked between pages.
    """
    try:
        size = len(src) if isinstance(src, (bytes, bytearray)) else Path(src).stat().st_size
        if size > max_bytes:
            return PdfResult("error:too_large")
        doc = open_pdf(src)
    except (RuntimeError, ValueError, OSError) as e:   # pymupdf.FileDataError is a RuntimeError
        return PdfResult(f"error:open:{type(e).__name__}")
    try:
        if doc.needs_pass:
            return PdfResult("error:encrypted")
        n = doc.page_count
        if n == 0:
            return PdfResult("error:empty")
        res = PdfResult("ok", n_pages=n)
        t0 = time.monotonic()
        for i in page_indices(n, max_pages):
            if time.monotonic() - t0 > time_budget:
                res.truncated = True
                break
            try:
                res.pages.append(_process_page(doc, i, sizes))
            except Exception as e:  # noqa: BLE001 - one bad page must not kill the worker
                logger.debug("page %d failed: %s", i, e)
                res.n_page_errors += 1
        return res
    except (RuntimeError, ValueError) as e:
        return PdfResult(f"error:read:{type(e).__name__}")
    finally:
        doc.close()


def _process_page(doc: pymupdf.Document, i: int, sizes: tuple[int, ...]) -> PageResult:
    page = doc.load_page(i)
    if page.rect.width <= 0 or page.rect.height <= 0:
        raise ValueError("degenerate page rect")
    lines = extract_lines(page)
    quality = build_quality(lines, page)
    jpgs = {s: render_square_jpeg(page, s) for s in sizes}
    return PageResult(i, [round(page.rect.width, 1), round(page.rect.height, 1)], lines, quality, jpgs)
