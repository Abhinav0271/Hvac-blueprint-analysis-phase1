"""
classifier/legend_detector.py
==============================
LegendDetector — identifies legend pages using OpenCV visual analysis
(Signals A/B/C) and abbreviation-definition pattern matching (Signal D).

Design:
    Legends in mechanical drawings have a characteristic visual signature:
      - A column of small symbols on the left, vertically evenly spaced.
      - Very few long horizontal rule lines (unlike schedule tables).
      - Symbol X-centroids tightly clustered (column layout).
      - Text definitions follow a short-code → description pattern.

    The detector is entirely local: it renders pages at 72 DPI via fitz
    and never calls an external API.

Graceful degradation:
    If opencv-python is not installed, Signals A/B/C return 0.0 and
    only Signal D (abbreviation pattern, text-only) is computed.
    A single warning is logged at first instantiation.
"""

from __future__ import annotations

import logging
import re

import fitz

from classifier.models import LegendScore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional OpenCV / NumPy import (graceful degradation)
# ---------------------------------------------------------------------------
_CV2_AVAILABLE = False
_CV2_WARNED = False

try:
    import cv2          # noqa: F401  (used by name in methods)
    import numpy as np  # noqa: F401
    _CV2_AVAILABLE = True
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------------

# Signal weights (must sum to 1.0)
_W_A = 0.45   # vertical periodicity
_W_B = 0.25   # long-line absence
_W_C = 0.15   # column clustering
_W_D = 0.15   # abbreviation pattern

# OpenCV signal weights normalised to their combined share
_W_ABC = _W_A + _W_B + _W_C          # = 0.85

# Render DPI for all OpenCV signals (fast; enough spatial resolution)
LEGEND_DPI: int = 72

# Contour area range for "symbol-sized" objects at 72 DPI
SYMBOL_AREA_MIN: int = 30
SYMBOL_AREA_MAX: int = 1500

# Signal A — minimum symbols to produce a non-zero score
SIGNAL_A_MIN_SYMBOLS: int = 5
# Signal A — CoV denominator (lower CoV → higher score)
SIGNAL_A_COV_DENOM: float = 0.22

# Signal B — long-line kernel width (pixels at 72 DPI ≈ 0.42")
LONG_LINE_KERNEL_W: int = 30
# Signal B — row count at which score reaches 0
LONG_LINE_MAX: int = 12

# Signal C — relative std denominator
SIGNAL_C_STD_DENOM: float = 0.25

# Left-band fraction of page width to analyse for symbols
LEFT_BAND_FRACTION: float = 0.30

# Signal D — abbreviation pattern
_ABBREV_RE = re.compile(
    r"^[A-Z]{1,6}"
    r"(?:\s*[-\u2013\u2014=:/]\s*|\s+)"
    r"[A-Za-z][A-Za-z\s,\.()]{3,}$"
)
ABBREV_MIN_MATCHES: int = 5          # below this → score 0.0
ABBREV_SATURATION: int = 10          # 2× minimum; score = 1.0 at this count
ABBREV_MAX_DIGIT_RATIO: float = 0.15 # reject lines with >15% digits

# Quadrant inset detection
QUADRANT_SCORE_THRESHOLD: float = 0.55
QUADRANT_MIN_SYMBOLS: int = 4

# Confidence thresholds (used in pipeline._classify_page too)
CONFIDENCE_HIGH: float = 0.62
CONFIDENCE_MEDIUM: float = 0.38
CONFIDENCE_LOW: float = 0.15


# ---------------------------------------------------------------------------
# LegendDetector
# ---------------------------------------------------------------------------

class LegendDetector:
    """
    Score a page for legend likelihood using visual + text signals.

    Usage::

        detector = LegendDetector()
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            score = detector.score_page(page, raw_text, page_idx + 1)
    """

    def __init__(self) -> None:
        global _CV2_WARNED
        if not _CV2_AVAILABLE and not _CV2_WARNED:
            logger.warning(
                "opencv-python is not installed — legend visual analysis "
                "(Signals A/B/C) is disabled. Only Signal D (abbreviation "
                "pattern) will be used for legend detection."
            )
            _CV2_WARNED = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_page(
        self,
        page: fitz.Page,
        raw_text: str,
        page_number: int,
    ) -> LegendScore:
        """
        Score *page* for legend likelihood and return a populated
        :class:`LegendScore`.

        :param page:        fitz.Page object (not yet closed).
        :param raw_text:    Pre-extracted text string for this page.
        :param page_number: 1-based page number (for logging).
        """
        ls = LegendScore(page_number=page_number)

        # ---- Signal D (always available — text only) -------------------
        ls.abbrev_match_count = self._count_abbrev_matches(raw_text)
        ls.signal_d = self._signal_d_from_count(ls.abbrev_match_count)
        ls.abbrev_score = ls.signal_d

        # ---- Signals A / B / C (OpenCV, optional) ----------------------
        if _CV2_AVAILABLE:
            gray = self._render_gray(page)
            h, w = gray.shape
            left_w = max(1, int(w * LEFT_BAND_FRACTION))
            left_band = gray[:, :left_w]

            contours = self._find_symbol_contours(left_band)
            ls.symbol_count = len(contours)

            ls.signal_a = self._signal_a(contours)
            ls.signal_b, ls.long_line_count = self._signal_b(gray)
            ls.signal_c = self._signal_c(contours)

            # opencv_score = normalised weighted average of A+B+C
            ls.opencv_score = (
                _W_A * ls.signal_a
                + _W_B * ls.signal_b
                + _W_C * ls.signal_c
            ) / _W_ABC

            # Quadrant inset check
            ls.contains_legend_inset = self._check_quadrant_inset(gray)

        # ---- Combined score -------------------------------------------
        ls.combined_score = (
            _W_A * ls.signal_a
            + _W_B * ls.signal_b
            + _W_C * ls.signal_c
            + _W_D * ls.signal_d
        )

        # ---- Confidence label ----------------------------------------
        if ls.combined_score >= CONFIDENCE_HIGH:
            ls.confidence = "high"
        elif ls.combined_score >= CONFIDENCE_MEDIUM:
            ls.confidence = "medium"
        elif ls.combined_score > CONFIDENCE_LOW:
            ls.confidence = "low"
        else:
            ls.confidence = "none"

        return ls

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    @staticmethod
    def _render_gray(page: fitz.Page) -> "np.ndarray":
        """Render page to a single-channel uint8 NumPy array at LEGEND_DPI."""
        zoom = LEGEND_DPI / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csGRAY, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).copy()
        return arr.reshape(pix.height, pix.width)

    # ------------------------------------------------------------------
    # Signal A — Vertical Periodicity
    # ------------------------------------------------------------------

    @staticmethod
    def _find_symbol_contours(band: "np.ndarray") -> list:
        """
        Binarise the left band and extract contours in the symbol-area
        range (30–1500 px² at 72 DPI).
        """
        _, thresh = cv2.threshold(band, 200, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        return [
            c for c in contours
            if SYMBOL_AREA_MIN <= cv2.contourArea(c) <= SYMBOL_AREA_MAX
        ]

    @staticmethod
    def _signal_a(contours: list) -> float:
        """
        Score vertical periodicity from Y centroids.

        High score → symbols are evenly spaced vertically (legend column).
        Low score  → irregular spacing (floor plan scatter or table rows).

        Incorporates a mild count bonus that scales linearly from 0.6
        at the minimum (5 symbols) to 1.0 at 15 symbols, rewarding
        stronger evidence without over-penalising sparse legends.
        """
        if len(contours) < SIGNAL_A_MIN_SYMBOLS:
            return 0.0

        y_centroids: list[float] = []
        for c in contours:
            M = cv2.moments(c)
            if M["m00"] > 1e-6:
                y_centroids.append(M["m01"] / M["m00"])

        if len(y_centroids) < SIGNAL_A_MIN_SYMBOLS:
            return 0.0

        y_centroids.sort()
        deltas = np.diff(y_centroids)
        if len(deltas) < 2:
            return 0.0

        mean_delta = float(np.mean(deltas))
        if mean_delta < 1.0:
            return 0.0

        cov = float(np.std(deltas) / mean_delta)
        base = max(0.0, 1.0 - cov / SIGNAL_A_COV_DENOM)

        # Count bonus: linearly 0.6 → 1.0 as N goes from 5 → 15
        n = len(y_centroids)
        count_scale = min(1.0, 0.6 + 0.04 * (n - SIGNAL_A_MIN_SYMBOLS))
        return min(1.0, base * count_scale)

    # ------------------------------------------------------------------
    # Signal B — Long Horizontal Line Absence
    # ------------------------------------------------------------------

    @staticmethod
    def _signal_b(gray: "np.ndarray") -> tuple[float, int]:
        """
        Return (score, long_line_row_count).

        Score = max(0, 1 - count / LONG_LINE_MAX).
        Schedules have many long horizontal rule lines; legends have few.
        """
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (LONG_LINE_KERNEL_W, 1)
        )
        opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        row_sums = np.sum(opened, axis=1)
        count = int(np.count_nonzero(row_sums))
        score = max(0.0, 1.0 - count / LONG_LINE_MAX)
        return score, count

    # ------------------------------------------------------------------
    # Signal C — Symbol Column Clustering
    # ------------------------------------------------------------------

    @staticmethod
    def _signal_c(contours: list) -> float:
        """
        Score X-centroid clustering in the left band.

        Tight column (low relative std) → high score (legend).
        Scattered X positions → low score (floor plan).
        """
        if len(contours) < SIGNAL_A_MIN_SYMBOLS:
            return 0.0

        x_centroids: list[float] = []
        for c in contours:
            M = cv2.moments(c)
            if M["m00"] > 1e-6:
                x_centroids.append(M["m10"] / M["m00"])

        if not x_centroids:
            return 0.0

        mean_x = float(np.mean(x_centroids))
        if mean_x < 1.0:
            return 0.0

        relative_std = float(np.std(x_centroids) / mean_x)
        return max(0.0, 1.0 - relative_std / SIGNAL_C_STD_DENOM)

    # ------------------------------------------------------------------
    # Signal D — Abbreviation Pattern (text only)
    # ------------------------------------------------------------------

    @staticmethod
    def _count_abbrev_matches(raw_text: str) -> int:
        """
        Count lines matching the abbreviation-definition pattern:
            ^[A-Z]{1,6}  separator  [A-Za-z][A-Za-z\\s,.()]{3,}$

        Lines with >15% digit characters are rejected (schedule rows
        often look similar but contain mostly numeric data).
        """
        count = 0
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            if len(line) > 0:
                digit_ratio = sum(1 for ch in line if ch.isdigit()) / len(line)
                if digit_ratio > ABBREV_MAX_DIGIT_RATIO:
                    continue
            if _ABBREV_RE.match(line):
                count += 1
        return count

    @staticmethod
    def _signal_d_from_count(count: int) -> float:
        """Score saturates at ABBREV_SATURATION (2× minimum)."""
        if count < ABBREV_MIN_MATCHES:
            return 0.0
        return min(1.0, count / ABBREV_SATURATION)

    # ------------------------------------------------------------------
    # Quadrant Inset Check
    # ------------------------------------------------------------------

    def _check_quadrant_inset(self, gray: "np.ndarray") -> bool:
        """
        Run Signal A independently on each of the four page quadrants.
        If any quadrant scores ≥ QUADRANT_SCORE_THRESHOLD with at least
        QUADRANT_MIN_SYMBOLS symbols, the page contains a legend inset.

        This catches pages that are primarily floor plans but include a
        small embedded legend box (common in single-sheet projects).
        """
        h, w = gray.shape
        hh, hw = h // 2, w // 2
        quadrants = [
            gray[:hh, :hw],
            gray[:hh, hw:],
            gray[hh:, :hw],
            gray[hh:, hw:],
        ]
        for quad in quadrants:
            q_left_w = max(1, int(quad.shape[1] * LEFT_BAND_FRACTION))
            q_left = quad[:, :q_left_w]
            contours = self._find_symbol_contours(q_left)
            if len(contours) < QUADRANT_MIN_SYMBOLS:
                continue

            # Inline Signal A (no count bonus — quadrant is already small)
            y_centroids: list[float] = []
            for c in contours:
                M = cv2.moments(c)
                if M["m00"] > 1e-6:
                    y_centroids.append(M["m01"] / M["m00"])
            if len(y_centroids) < QUADRANT_MIN_SYMBOLS:
                continue

            y_centroids.sort()
            deltas = np.diff(y_centroids)
            if len(deltas) < 1:
                continue
            mean_delta = float(np.mean(deltas))
            if mean_delta < 1.0:
                continue
            cov = float(np.std(deltas) / mean_delta) if len(deltas) > 1 else 0.0
            score = max(0.0, 1.0 - cov / SIGNAL_A_COV_DENOM)
            if score >= QUADRANT_SCORE_THRESHOLD:
                return True
        return False
