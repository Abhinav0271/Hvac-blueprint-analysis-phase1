"""
classifier/title_block.py
==========================
TitleBlockReader — extracts text from the title block region of each page.

Uses OCREngine for Google Vision OCR, with fitz text extraction as fallback.
The title block is always in the lower-right corner of an engineering drawing.
"""

from __future__ import annotations

import logging
import re

import fitz

from classifier.constants import (
    DEMO_SHEET_PREFIXES,
    MECHANICAL_SHEET_PREFIXES,
    NON_MECHANICAL_SHEET_PREFIXES,
)
from classifier.models import TitleBlockInfo
from classifier.ocr_engine import OCREngine

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional imports
# ---------------------------------------------------------------------------
_NUMPY_AVAILABLE = False
try:
    import numpy as np  # noqa: F401
    _NUMPY_AVAILABLE = True
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Title block crop region: (left_fraction, top_fraction)
# This defines the lower-right rectangle to clip.
# right (1 - left_frac) × bottom (1 - top_frac)
_TB_CROPS = [
    (0.80, 0.80),   # right 20% × bottom 20% — tight, most common
    (0.75, 0.75),   # right 25% × bottom 25% — taller for some firms
]

# Words that confirm a clipped region is actually a title block (not drawing body)
_TB_INDICATORS = re.compile(
    r"\b(?:scale|sheet|drawing|drwg|issued|rev|revision|date|project|"
    r"checked|approved|drawn|drwn|designed|job\s*no|"
    r"architect|engineer|contractor|owner|client|"
    r"stamp|seal|title|no\.)\b",
    re.IGNORECASE,
)

# Sheet number pattern for title block region
_TB_SHEET_RE = re.compile(
    r"\b([A-Za-z]{1,5})[.\-]?(\d{1,4}(?:[.\-]\d+)?)\b"
)

# Extract letter prefix from a sheet number string
_PREFIX_RE = re.compile(r"^([A-Za-z]+)")

# Title block field labels — structural metadata lines, never a sheet title.
# Used in _parse_sheet_name Strategy 1 to detect where the title value ends
# (the next field starts), and in _is_title_line to reject metadata lines.
_FIELD_LABEL_RE = re.compile(
    r"^\s*(?:drawn\b|checked\s*(?:by)?\b|scale\b|sheet\s+number\b|"
    r"sheet\s+no\b|project\s+number\b|project\s+no\b|orientation\b|"
    r"as\s+indicated\b|not\s+to\s+scale\b|submission\b|issued\b|"
    r"revision\b)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# TitleBlockReader
# ---------------------------------------------------------------------------

class TitleBlockReader:
    """
    Read and parse title block information from PDF pages.

    Usage::

        engine = OCREngine(credentials="AIzaSy...")
        reader = TitleBlockReader(ocr_engine=engine)

        info = reader.read(page)
        print(info.sheet_name, info.sheet_prefix, info.is_mechanical)
    """

    def __init__(self, ocr_engine: OCREngine | None = None) -> None:
        """
        Args:
            ocr_engine: Shared OCREngine instance. If None, uses fitz only.
        """
        self._ocr = ocr_engine or OCREngine()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def read(self, page: fitz.Page) -> TitleBlockInfo:
        """
        Extract title block information from a page.

        Tries each crop in _TB_CROPS. For each crop:
        1. Extract text (OCR with fitz fallback)
        2. Validate it contains title block indicator words
        3. Parse sheet number and sheet name
        4. If a valid sheet name is found, use this crop and stop
        5. Otherwise, keep as baseline and try the next (taller) crop

        This handles firms with different title block layouts:
        - Tight crop (20×15) captures titles placed near the sheet number
        - Tall crop (25×30) captures titles with a SHEET NAME label higher up
        """
        info = TitleBlockInfo()

        for left_frac, top_frac in _TB_CROPS:
            text = self._extract_text_single_crop(page, left_frac, top_frac)
            if not text or not text.strip():
                continue
            if not _TB_INDICATORS.search(text):
                continue

            number, prefix = self._parse_sheet_number(text)
            name = self._parse_sheet_name(text)

            # Store first valid text as baseline (sheet number, prefix, etc.)
            if not info.text:
                info.text = text
                info.sheet_number = number
                info.sheet_prefix = prefix
                info.sheet_name = name

            # If we found a valid sheet name, use this crop and stop
            if name:
                info.text = text
                info.sheet_number = number
                info.sheet_prefix = prefix
                info.sheet_name = name
                break

        if not info.text:
            # No text found — raster PDF without OCR, or blank region
            info.is_mechanical = True  # benefit of the doubt
            return info

        info.is_mechanical = self._check_is_mechanical(info.sheet_prefix)
        return info

    # ------------------------------------------------------------------
    # Text Extraction (per-crop)
    # ------------------------------------------------------------------

    def _extract_text_single_crop(
        self, page: fitz.Page, left_frac: float, top_frac: float
    ) -> str:
        """
        Extract text from a single crop region.

        Tries OCR first (if configured), falls back to fitz if OCR returns
        nothing or fails.
        """
        text = ""
        if self._ocr.has_ocr():
            text = self._ocr_single_crop(page, left_frac, top_frac)
        if not text:
            text = self._fitz_single_crop(page, left_frac, top_frac)
        return text

    @staticmethod
    def _fitz_single_crop(
        page: fitz.Page, left_frac: float, top_frac: float
    ) -> str:
        """Extract text from a single crop using fitz (vector PDFs)."""
        clip = TitleBlockReader._get_title_block_clip(
            page, left_frac, top_frac
        )
        return page.get_text("text", clip=clip).strip()

    def _ocr_single_crop(
        self, page: fitz.Page, left_frac: float, top_frac: float
    ) -> str:
        """Render a single crop as image and OCR with Google Vision.

        If a vertical separator line is detected in the crop (common in
        engineering title blocks), the image is narrowed to only the
        portion right of that line — isolating the title fields from
        the drawing index / legend area.
        """
        clip = self._get_visual_title_block_clip(page, left_frac, top_frac)
        zoom = 150.0 / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)

        # Detect vertical separator and narrow to title fields
        sep_frac = self._detect_separator(pix)
        if sep_frac is not None:
            new_x0 = clip.x0 + clip.width * sep_frac
            narrowed = fitz.Rect(new_x0, clip.y0, clip.x1, clip.y1)
            pix = page.get_pixmap(matrix=mat, clip=narrowed, alpha=False)
            logger.debug(
                "Separator at %.0f%% — OCR narrowed to right %.0f%%",
                sep_frac * 100, (1 - sep_frac) * 100,
            )

        image_bytes = pix.tobytes("png")
        return self._ocr.ocr_image(image_bytes)

    # ------------------------------------------------------------------
    # Coordinate Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_title_block_clip(
        page: fitz.Page, left_frac: float, top_frac: float
    ) -> fitz.Rect:
        """
        Compute the title block clip rectangle in mediabox coordinates,
        accounting for page rotation.

        The title block is always in the visual lower-right corner.
        For rotated pages, this maps to different locations in the
        unrotated mediabox coordinate space:
            rotation=0:   lower-right of mediabox
            rotation=90:  upper-right of mediabox
            rotation=180: upper-left of mediabox
            rotation=270: lower-left of mediabox

        Args:
            left_frac: Left boundary as fraction of visual width (e.g., 0.60)
            top_frac:  Top boundary as fraction of visual height (e.g., 0.80)
        """
        mb = page.mediabox
        mw, mh = mb.width, mb.height
        rot = page.rotation % 360

        if rot == 0:
            return fitz.Rect(mw * left_frac, mh * top_frac, mw, mh)
        elif rot == 90:
            return fitz.Rect(mw * top_frac, 0, mw, mh * (1 - left_frac))
        elif rot == 180:
            return fitz.Rect(0, 0, mw * (1 - left_frac), mh * (1 - top_frac))
        elif rot == 270:
            return fitz.Rect(0, mh * left_frac, mw * (1 - top_frac), mh)
        else:
            return fitz.Rect(mw * left_frac, mh * top_frac, mw, mh)

    @staticmethod
    def _get_visual_title_block_clip(
        page: fitz.Page, left_frac: float, top_frac: float
    ) -> fitz.Rect:
        """
        Compute title block clip in page.rect (visual) coordinates.

        Used for pixmap rendering (get_pixmap), which works in visual space
        regardless of rotation. This is different from _get_title_block_clip
        which computes mediabox coordinates for get_text().
        """
        r = page.rect
        return fitz.Rect(r.width * left_frac, r.height * top_frac, r.width, r.height)

    # ------------------------------------------------------------------
    # Separator Detection
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_separator(pix) -> float | None:
        """
        Detect the vertical separator line in a rendered title block crop.

        Engineering title blocks typically have a thick vertical line
        separating the drawing index / legend area (left) from the
        actual title fields like sheet name and number (right).

        Algorithm:
            1. Convert pixmap to grayscale numpy array
            2. Count dark pixels (< threshold) per column
            3. Find columns in the 30–75% horizontal range where dark
               pixels span >= 60% of the crop height
            4. Group consecutive dark columns
            5. Return the right edge of the rightmost group (the title
               block separator) as a fraction, with a small margin

        Why rightmost: the search range may contain table column
        separators from the drawing index (to the left of the title
        block). The title block separator is always the rightmost tall
        vertical line because there are no tall vertical lines inside
        the title block itself (internal dividers are short/horizontal).

        Why 60%: the separator runs top-to-bottom of the title block,
        spanning nearly the full crop height. 60% filters out partial
        lines, table borders, and dense text columns while keeping
        real separators (typically 80–90% span).

        Returns:
            Fraction (0.0–1.0) of the separator position from the left
            edge, or None if no separator found.
        """
        if not _NUMPY_AVAILABLE:
            return None

        import numpy as np

        h, w, n = pix.h, pix.w, pix.n
        if h < 20 or w < 20:
            return None

        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, n)

        # Grayscale — average the RGB channels
        if n >= 3:
            gray = arr[:, :, :3].mean(axis=2)
        else:
            gray = arr[:, :, 0].astype(float)

        # Count dark pixels per column
        dark_threshold = 80
        dark_per_col = (gray < dark_threshold).sum(axis=0)

        # A separator must span at least 60% of the crop height
        min_span = int(0.60 * h)

        # Search only in the 30–75% horizontal range
        # (avoids outer border on the left, title fields on the right)
        x_lo = int(w * 0.30)
        x_hi = int(w * 0.75)

        candidates = [
            x for x in range(x_lo, x_hi)
            if dark_per_col[x] >= min_span
        ]
        if not candidates:
            return None

        # Group consecutive columns (allow 3px gap for anti-aliasing)
        groups: list[list[int]] = []
        group = [candidates[0]]
        for i in range(1, len(candidates)):
            if candidates[i] - candidates[i - 1] <= 3:
                group.append(candidates[i])
            else:
                groups.append(group)
                group = [candidates[i]]
        groups.append(group)

        # Take rightmost group — the title block separator.
        # Left groups may be table column separators from the drawing
        # index; the rightmost is the title block boundary since there
        # are no tall vertical lines inside the title block.
        sep_right_edge = groups[-1][-1]

        # Add 5px margin to clear the line itself
        sep_x = min(sep_right_edge + 5, w - 1)

        return sep_x / w

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_sheet_number(
        tb_text: str,
    ) -> tuple[str | None, str | None]:
        """
        Extract sheet number and its letter prefix from title block text.

        Strategy 1: Find "SHEET NUMBER" / "SHEET NO" label and take the
                    value from adjacent lines.
        Strategy 2: Use the LAST regex match in the text (sheet numbers
                    appear near the bottom of title blocks, not the top).

        Returns:
            (sheet_number, prefix) — e.g., ("M-1.01", "M") or (None, None)
        """
        lines = [l.strip() for l in tb_text.strip().split('\n')]

        # Strategy 1: "SHEET NUMBER" label → value on next line(s)
        for i, line in enumerate(lines):
            if not re.match(
                r'^sheet\s+(?:number|no\.?)\s*:?\s*$', line, re.IGNORECASE
            ):
                continue
            for j in range(i + 1, min(i + 3, len(lines))):
                candidate = lines[j]
                if not candidate:
                    continue
                m = _TB_SHEET_RE.search(candidate)
                if m:
                    letters = m.group(1)
                    digits = m.group(2)
                    pm = _PREFIX_RE.match(letters)
                    if pm:
                        prefix = pm.group(1).upper()
                        sheet_id = (
                            f"{letters}-{digits}"
                            if "-" not in letters
                            else f"{letters}{digits}"
                        )
                        return sheet_id, prefix

        # Strategy 2: Last match in text (sheet number is near the bottom)
        last_match = None
        for m in _TB_SHEET_RE.finditer(tb_text):
            last_match = m
        if last_match:
            letters = last_match.group(1)
            digits = last_match.group(2)
            pm = _PREFIX_RE.match(letters)
            if pm:
                prefix = pm.group(1).upper()
                sheet_id = (
                    f"{letters}-{digits}"
                    if "-" not in letters
                    else f"{letters}{digits}"
                )
                return sheet_id, prefix

        return None, None

    @staticmethod
    def _is_valid_sheet_name(name: str) -> bool:
        """
        Validate that a candidate sheet name looks like a real title.

        Uses letter density: ratio of letter chars to (letter + digit)
        chars must be >= 90%.  This filters out strings like "F25011.00"
        (12%) or "123-456-7890" (0%) while accepting titles with minor
        numeric content like "5TH FLOOR DEMOLITION PLAN" (95%).
        """
        if not name:
            return False
        letters = sum(1 for c in name if c.isalpha())
        digits = sum(1 for c in name if c.isdigit())
        if letters + digits == 0:
            return False
        return letters / (letters + digits) >= 0.85

    @staticmethod
    def _is_title_line(line: str) -> bool:
        """
        Check if a line could be part of a sheet title (not metadata).

        Rejects:
            - Empty lines
            - Lines with colons (field:value pairs like "Scale: As Noted")
            - Copyright lines (starting with copyright symbol)
            - URLs (.com, .net, www., http)
            - Known title block field labels (DRAWN, SCALE, SHEET NUMBER, etc.)
        """
        s = line.strip()
        if not s:
            return False
        if ':' in s:
            return False
        if s.startswith('\u00a9') or s.lower().startswith('(c)'):
            return False
        if re.search(r'\.(?:com|net|org|edu)\b|^www\.|^http', s, re.IGNORECASE):
            return False
        if _FIELD_LABEL_RE.match(s):
            return False
        return True

    @staticmethod
    def _parse_sheet_name(tb_text: str) -> str | None:
        """
        Extract the descriptive sheet name from title block text.

        Strategy 1 — SHEET NAME label:
            Find the explicit "SHEET NAME" label and collect adjacent lines
            as the title value. Stop at the next field label (DRAWN, SCALE,
            SHEET NUMBER, etc.). Try lines after the label first, then before.

        Strategy 2 — Sheet number anchor:
            Find the sheet number line (e.g., M002) and collect up to 3
            adjacent lines. Each line is checked with _is_title_line (rejects
            colons, URLs, field labels). The combined result is validated
            with _is_valid_sheet_name. If the longest combination fails,
            progressively drop the outermost line and retry.
        """
        lines = [l.strip() for l in tb_text.strip().split('\n')]

        # ---- Strategy 1: SHEET NAME label ----
        for i, line in enumerate(lines):
            # "SHEET NAME: value" on same line
            m = re.match(r'^sheet\s+name\s*:\s*(.+)$', line, re.IGNORECASE)
            if m:
                name = m.group(1).strip()
                if TitleBlockReader._is_valid_sheet_name(name):
                    return name
                continue

            # "SHEET NAME" as standalone label (with or without trailing colon)
            if not re.match(r'^sheet\s+name\s*:?\s*$', line, re.IGNORECASE):
                continue

            # Collect lines AFTER the label
            title_parts: list[str] = []
            for j in range(i + 1, min(i + 4, len(lines))):
                candidate = lines[j]
                if not candidate:
                    continue
                if _FIELD_LABEL_RE.match(candidate) or candidate.startswith('\u00a9'):
                    break
                title_parts.append(candidate)

            # Try longest combination, drop outermost on failure
            while title_parts:
                name = " ".join(title_parts)
                if TitleBlockReader._is_valid_sheet_name(name):
                    return name
                title_parts.pop(0)

            # Try lines BEFORE the label (different OCR ordering)
            title_parts = []
            for j in range(i - 1, max(i - 4, -1), -1):
                candidate = lines[j]
                if not candidate:
                    continue
                if _FIELD_LABEL_RE.match(candidate) or candidate.startswith('\u00a9'):
                    break
                title_parts.insert(0, candidate)

            while title_parts:
                name = " ".join(title_parts)
                if TitleBlockReader._is_valid_sheet_name(name):
                    return name
                title_parts.pop(0)

        # ---- Strategy 2: Sheet number anchor ----
        sheet_num_re = re.compile(
            r"^\s*[A-Za-z]{1,5}[.\-]?\d{1,4}(?:[.\-]\d+)?\s*$"
        )

        for i, line in enumerate(lines):
            if not sheet_num_re.match(line):
                continue

            # Collect up to 3 lines BEFORE the sheet number
            title_parts = []
            for j in range(i - 1, max(i - 4, -1), -1):
                candidate = lines[j]
                if not candidate:
                    continue
                if not TitleBlockReader._is_title_line(candidate):
                    break
                title_parts.insert(0, candidate)

            # Try longest combination, drop outermost on failure
            while title_parts:
                name = " ".join(title_parts)
                if TitleBlockReader._is_valid_sheet_name(name):
                    return name
                title_parts.pop(0)

            # Collect up to 3 lines AFTER the sheet number
            title_parts = []
            for j in range(i + 1, min(i + 4, len(lines))):
                candidate = lines[j]
                if not candidate:
                    continue
                if not TitleBlockReader._is_title_line(candidate):
                    break
                title_parts.append(candidate)

            while title_parts:
                name = " ".join(title_parts)
                if TitleBlockReader._is_valid_sheet_name(name):
                    return name
                title_parts.pop()

        return None

    @staticmethod
    def _check_is_mechanical(prefix: str | None) -> bool:
        """
        Determine if a sheet prefix indicates a mechanical page.

        Rules:
            - Known mechanical prefix (M, MH, etc.) -> True
            - Unknown / no prefix -> True (benefit of the doubt)
            - Known non-mechanical prefix (A, E, P, etc.) -> False
            - Demo prefix (MD, MX) -> False (demolition, not countable)
        """
        if prefix is None:
            return True  # no prefix found, don't block

        p = prefix.upper()

        if p in MECHANICAL_SHEET_PREFIXES:
            return True
        if p in NON_MECHANICAL_SHEET_PREFIXES:
            return False
        if p in DEMO_SHEET_PREFIXES:
            return False

        # Unknown prefix — benefit of the doubt
        return True
