"""
classifier/fallback_classifier.py
===================================
Pass 2 — Heuristic fallback classifier for pages that OCR could not classify.

This runs ONLY on pages not claimed by the OCR classifier (Pass 1).
Primary use case: detecting LEGEND pages that don't have "legend" or
"abbreviation" in their title block text but contain legend content
(abbreviation patterns, symbol columns, etc.).

Also catches schedules and floor plans if OCR failed to read the title block
(e.g., garbled text, unusual title block layout).
"""

from __future__ import annotations

import logging
import re
from typing import Any

import fitz

from classifier.constants import (
    LEGEND_CONFIDENCE_HIGH,
    LEGEND_CONFIDENCE_LOW,
    LEGEND_CONFIDENCE_MEDIUM,
    NEGATIVE_HEADINGS,
    TENTATIVE_COVERAGE_MAX,
    TENTATIVE_FLOOR_PLAN_HEADINGS,
    TIER1_TITLES,
)
from classifier.legend_detector import LegendDetector
from classifier.models import LegendScore, PageCategory, PageInfo

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FallbackClassifier
# ---------------------------------------------------------------------------

class FallbackClassifier:
    """
    Heuristic page classifier using full-page text analysis and
    legend detection signals.

    Usage::

        fallback = FallbackClassifier()
        result = fallback.classify(page, page_number)
        # result is PageInfo with category set, or category=OTHER if no match
    """

    _HEADING_WRAP_PREFIXES: frozenset[str] = frozenset({"demolition", "demo"})

    def __init__(self) -> None:
        self._legend_detector = LegendDetector()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(
        self,
        page: fitz.Page,
        page_number: int,
        is_mechanical: bool = True,
    ) -> PageInfo:
        """
        Classify a page using heuristic text and visual signals.

        Args:
            page: fitz.Page object.
            page_number: 1-based page number.
            is_mechanical: Whether the page passed the mechanical prefix check.
                           Non-mechanical pages skip floor plan classification.

        Returns:
            PageInfo with category, confidence, reason, and source="fallback".
        """
        raw_text: str = page.get_text("text") or ""
        norm_text: str = self._normalize_wrapped_headings(raw_text)

        # ── Legend detection ───────────────────────────────────────────
        legend_score = self._legend_detector.score_page(
            page, raw_text, page_number
        )
        legend_result = self._check_legend(legend_score, page_number)
        if legend_result:
            return legend_result

        # ── Schedule detection (Tier 1 headings) ──────────────────────
        schedule_result = self._check_schedule(norm_text, page_number)
        if schedule_result:
            return schedule_result

        # ── Floor plan detection (heading matching) ───────────────────
        if is_mechanical:
            fp_result = self._check_floor_plan(
                page, norm_text, page_number
            )
            if fp_result:
                return fp_result

        # ── No match ──────────────────────────────────────────────────
        return PageInfo(
            page_number=page_number,
            category=PageCategory.OTHER,
            confidence="low",
            reason="Fallback: no heuristic signals matched",
            source="fallback",
        )

    # ------------------------------------------------------------------
    # Legend Check
    # ------------------------------------------------------------------

    @staticmethod
    def _check_legend(
        ls: LegendScore, page_number: int
    ) -> PageInfo | None:
        """Check legend detection score and return PageInfo if confident."""
        if ls.combined_score >= LEGEND_CONFIDENCE_HIGH:
            return PageInfo(
                page_number=page_number,
                category=PageCategory.LEGEND,
                confidence="high",
                reason=(
                    f"Fallback legend: combined={ls.combined_score:.3f} "
                    f"(A={ls.signal_a:.3f}, B={ls.signal_b:.3f}, "
                    f"C={ls.signal_c:.3f}, D={ls.signal_d:.3f})"
                ),
                source="fallback",
            )

        if ls.combined_score >= LEGEND_CONFIDENCE_MEDIUM:
            return PageInfo(
                page_number=page_number,
                category=PageCategory.LEGEND,
                confidence="medium",
                reason=(
                    f"Fallback legend: combined={ls.combined_score:.3f} "
                    f"(D={ls.signal_d:.3f}, abbrev={ls.abbrev_match_count})"
                ),
                source="fallback",
            )

        if ls.combined_score > LEGEND_CONFIDENCE_LOW:
            return PageInfo(
                page_number=page_number,
                category=PageCategory.LEGEND,
                confidence="low",
                reason=(
                    f"Fallback legend: combined={ls.combined_score:.3f} "
                    "(low confidence)"
                ),
                source="fallback",
            )

        return None

    # ------------------------------------------------------------------
    # Schedule Check
    # ------------------------------------------------------------------

    def _check_schedule(
        self, norm_text: str, page_number: int
    ) -> PageInfo | None:
        """Check for Tier 1 schedule headings in full page text."""
        matches = self._find_heading_matches(norm_text, TIER1_TITLES)
        if matches:
            return PageInfo(
                page_number=page_number,
                category=PageCategory.SCHEDULE,
                confidence="medium",
                reason=f"Fallback schedule: Tier 1 heading {matches}",
                source="fallback",
            )
        return None

    # ------------------------------------------------------------------
    # Floor Plan Check
    # ------------------------------------------------------------------

    def _check_floor_plan(
        self,
        page: fitz.Page,
        norm_text: str,
        page_number: int,
    ) -> PageInfo | None:
        """Check for floor plan headings and tentative headings."""
        # Negative headings (includes floor plan entries)
        neg_matches = self._find_heading_matches(norm_text, NEGATIVE_HEADINGS)
        if neg_matches:
            category = NEGATIVE_HEADINGS.get(neg_matches[0], PageCategory.OTHER)
            if category == PageCategory.FLOOR_PLAN:
                return PageInfo(
                    page_number=page_number,
                    category=PageCategory.FLOOR_PLAN,
                    confidence="medium",
                    reason=f"Fallback floor plan: heading '{neg_matches[0]}'",
                    source="fallback",
                )

        # Tentative headings with coverage check
        tent_matches = self._find_heading_matches(
            norm_text, TENTATIVE_FLOOR_PLAN_HEADINGS
        )
        if tent_matches:
            coverage = self._compute_text_coverage(page)
            if coverage < TENTATIVE_COVERAGE_MAX:
                return PageInfo(
                    page_number=page_number,
                    category=PageCategory.FLOOR_PLAN,
                    confidence="medium",
                    reason=(
                        f"Fallback floor plan: tentative heading "
                        f"'{tent_matches[0]}', coverage={coverage:.3f}"
                    ),
                    source="fallback",
                )

        return None

    # ------------------------------------------------------------------
    # Heading Matcher (reused from original pipeline)
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_wrapped_headings(text: str) -> str:
        """
        Collapse wrapped heading prefixes like "DEMOLITION\\nMECHANICAL PLAN"
        into "DEMOLITION MECHANICAL PLAN" for accurate heading matching.
        """
        lines = text.split('\n')
        out: list[str] = []
        i = 0
        while i < len(lines):
            stripped = lines[i].strip()
            if (stripped.lower() in FallbackClassifier._HEADING_WRAP_PREFIXES
                    and i + 1 < len(lines)):
                out.append(stripped + " " + lines[i + 1].strip())
                i += 2
            else:
                out.append(lines[i])
                i += 1
        return '\n'.join(out)

    @staticmethod
    def _find_heading_matches(
        text: str, phrases: list[str] | dict[str, Any]
    ) -> list[str]:
        """Find phrases that appear as standalone headings (start of line)."""
        matched: list[str] = []
        txt = text.lower()
        phrase_list = list(phrases) if isinstance(phrases, dict) else phrases

        for phrase in phrase_list:
            pat = (
                r"(?:^|\n)"
                r"[ \t]{0,30}"
                + re.escape(phrase)
                + r"[ \t]*(?:\n|$|[:\-\u2013\u2014])"
            )
            m = re.search(pat, txt)
            if not m:
                continue

            pre_start = max(0, m.start() - 50)
            prefix = txt[pre_start:m.start()]
            if re.search(r"(?:refer\s+to|see\s+|per\s+|on\s+sheet)\s*$", prefix):
                continue

            matched.append(phrase)
        return matched

    # ------------------------------------------------------------------
    # Text Coverage
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_text_coverage(page: fitz.Page) -> float:
        """Fraction of page area covered by text bounding boxes."""
        rect = page.rect
        page_area = rect.width * rect.height
        if page_area == 0:
            return 0.0
        blocks = page.get_text("blocks")
        text_area = sum(
            (b[2] - b[0]) * (b[3] - b[1])
            for b in blocks
            if len(b) > 4 and b[4].strip()
        )
        return min(1.0, text_area / page_area)
