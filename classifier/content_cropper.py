"""
classifier/content_cropper.py
==============================
ContentCropper — removes the title block panel from floor plan and legend pages.

Engineering drawings have a vertical panel on the right side containing the
title block (sheet name, number, firm info, etc.). This module detects the
separator line between the drawing content and the title block panel, then
crops the image to only the drawing content (everything left of the separator).

Algorithm:
    1. Render the full page as an image
    2. Convert to grayscale, compute horizontal gradient (Sobel-X)
    3. Scan right-to-left from 95% of page width toward 50%
    4. First column where edge pixels span >= 80% of page height = separator
    5. Group consecutive edge columns, take the rightmost group
    6. Crop everything LEFT of that group's left edge
    7. If no separator found by 50% of page width, return full page (no crop)

Uses edge detection instead of dark-pixel counting because separator lines
vary widely in color — from black to very light gray. Edge detection catches
the contrast change regardless of absolute brightness.
"""

from __future__ import annotations

import logging

import fitz

from classifier.constants import (
    CONTENT_CROP_DPI,
    CONTENT_CROP_EDGE_THRESHOLD,
    CONTENT_CROP_MIN_SPAN_FRAC,
    CONTENT_CROP_START_FRAC,
    CONTENT_CROP_STOP_FRAC,
)
from classifier.models import CroppedPage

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


class ContentCropper:
    """
    Remove the title block panel from floor plan and legend pages.

    Usage::

        cropper = ContentCropper()
        cropped = cropper.crop_pages(doc, [3, 5, 7])
        for cp in cropped:
            print(f"Page {cp.page_number}: cropped={cp.was_cropped}")
    """

    def __init__(self, dpi: int = CONTENT_CROP_DPI) -> None:
        self._dpi = dpi

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def crop_pages(
        self, doc: fitz.Document, page_numbers: list[int]
    ) -> list[CroppedPage]:
        """
        Crop the title block panel from the specified pages.

        Args:
            doc: Open fitz.Document.
            page_numbers: 1-based page numbers to crop.

        Returns:
            List of CroppedPage results (one per input page).
        """
        results: list[CroppedPage] = []
        for page_num in page_numbers:
            page = doc[page_num - 1]
            result = self._crop_page(page, page_num)
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # Per-Page Cropping
    # ------------------------------------------------------------------

    def _crop_page(self, page: fitz.Page, page_num: int) -> CroppedPage:
        """Render a page, detect the title block separator, and crop."""
        zoom = self._dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)

        # Render full page for separator detection
        pix = page.get_pixmap(matrix=mat, alpha=False)

        sep_frac = self._find_separator(pix)

        if sep_frac is not None:
            # Re-render only the drawing content (left of separator)
            r = page.rect
            crop_rect = fitz.Rect(
                r.x0, r.y0,
                r.x0 + r.width * sep_frac, r.y1,
            )
            cropped_pix = page.get_pixmap(
                matrix=mat, clip=crop_rect, alpha=False
            )
            logger.info(
                "Page %d: separator at %.1f%% — cropped to left %.1f%%",
                page_num, sep_frac * 100, sep_frac * 100,
            )
            return CroppedPage(
                page_number=page_num,
                image_bytes=cropped_pix.tobytes("png"),
                was_cropped=True,
                separator_frac=sep_frac,
            )

        # No separator found — return full page image
        logger.info(
            "Page %d: no separator found — returning full page", page_num,
        )
        return CroppedPage(
            page_number=page_num,
            image_bytes=pix.tobytes("png"),
            was_cropped=False,
            separator_frac=None,
        )

    # ------------------------------------------------------------------
    # Separator Detection
    # ------------------------------------------------------------------

    @staticmethod
    def _find_separator(pix) -> float | None:
        """
        Scan right-to-left for the title block separator line using edge detection.

        The title block panel occupies the right ~10% of the page.
        A tall vertical line separates it from the drawing content.
        This line can range from black to very light gray, so we detect
        it via horizontal gradient (Sobel-X) rather than absolute darkness.

        Algorithm:
            1. Convert pixmap to grayscale numpy array
            2. Compute horizontal gradient (Sobel-X): abs difference
               between neighboring columns detects vertical edges
            3. Count edge pixels (gradient > threshold) per column
            4. Scan from 50% to 95% of width, find columns where edge
               pixels span >= 80% of page height
            5. Group consecutive edge columns (allow 5px gap)
            6. Take the rightmost group (the title block separator)
            7. Return the left edge of that group as a fraction

        Why edge detection: separator lines vary from black to very light
        gray across different engineering firms. Dark-pixel counting misses
        light lines. Edge detection catches the contrast change regardless
        of absolute brightness — even a faint gray line on white creates
        a detectable edge.

        Why rightmost group: table borders to the left of the title block
        can align vertically but have gaps (tables don't span 80% of page
        height). The actual separator is the rightmost continuous vertical
        edge spanning the full page.

        Returns:
            Fraction (0.0–1.0) representing the crop boundary from the
            left edge, or None if no separator found.
        """
        if not _NUMPY_AVAILABLE:
            logger.warning("numpy not available — skipping content cropping")
            return None

        import numpy as np

        h, w, n = pix.h, pix.w, pix.n
        if h < 50 or w < 50:
            return None

        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, n)

        # Grayscale — average the RGB channels
        if n >= 3:
            gray = arr[:, :, :3].mean(axis=2)
        else:
            gray = arr[:, :, 0].astype(float)

        # Horizontal gradient (Sobel-X): detects vertical edges
        # abs(pixel[x+1] - pixel[x-1]) / 2 for each row
        # Output is 2 columns narrower than input
        sobel_x = np.abs(
            gray[:, 2:].astype(float) - gray[:, :-2].astype(float)
        ) / 2.0

        # Count edge pixels per column
        edge_per_col = (sobel_x > CONTENT_CROP_EDGE_THRESHOLD).sum(axis=0)

        # Separator must span at least 80% of page height
        min_span = int(CONTENT_CROP_MIN_SPAN_FRAC * h)

        # Scan range in sobel output coordinates (2 cols narrower)
        ew = w - 2
        x_start = int(ew * CONTENT_CROP_START_FRAC)
        x_stop = int(ew * CONTENT_CROP_STOP_FRAC)

        # Collect all columns in the range that meet the height threshold
        candidates = [
            x for x in range(x_stop, x_start)
            if edge_per_col[x] >= min_span
        ]
        if not candidates:
            return None

        # candidates is in ascending x order (left to right)
        # Group consecutive columns (allow 5px gap for anti-aliasing)
        groups: list[list[int]] = []
        group: list[int] = [candidates[0]]
        for i in range(1, len(candidates)):
            if candidates[i] - candidates[i - 1] <= 5:
                group.append(candidates[i])
            else:
                groups.append(group)
                group = [candidates[i]]
        groups.append(group)

        # Take the RIGHTMOST group — the title block separator.
        # Groups further left may be table borders that align vertically
        # but have gaps between tables.
        sep_group = groups[-1]

        # Convert from sobel coords back to image coords (+1 offset)
        # Use the left edge of the separator group as the crop boundary.
        sep_left = sep_group[0] + 1
        crop_x = max(sep_left - 2, 0)

        return crop_x / w
