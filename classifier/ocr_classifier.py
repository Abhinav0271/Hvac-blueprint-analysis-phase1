"""
classifier/ocr_classifier.py
==============================
Pass 1 — Classify pages from OCR'd title block text.

This is the primary classification method. It examines the text extracted
from the title block (via fitz or Google Vision OCR) and matches keywords
to determine if a page is a SCHEDULE, FLOOR_PLAN, or LEGEND.

Classification priority:
    1. SCHEDULE  — title contains "schedule" (and not a non-HVAC schedule)
    2. FLOOR_PLAN — primary: "new" + "mechanical"/"work"/"mech"
                    secondary: "mechanical"/"mech" + "plan" (only if no "demo"/"demolition")
    3. LEGEND    — primary: "legend"/"legends"
                   secondary: "abbreviation"/"abbreviations"
"""

from __future__ import annotations

import logging

from classifier.constants import (
    FLOOR_PLAN_EXCLUSIONS,
    FLOOR_PLAN_PRIMARY,
    FLOOR_PLAN_SECONDARY,
    LEGEND_PRIMARY,
    LEGEND_SECONDARY,
    NON_HVAC_SCHEDULE_TERMS,
    SCHEDULE_KEYWORD,
)
from classifier.models import PageCategory

logger = logging.getLogger(__name__)


def classify_from_ocr(
    title_block_text: str,
    strict: bool = False,
    skip_floor_plan: bool = False,
) -> tuple[PageCategory | None, str]:
    """
    Classify a page from its title block text.

    Args:
        title_block_text: Raw text extracted from the title block region.
        strict: If True, multi-keyword checks require all keywords on the
                SAME line. Use strict=True when searching full OCR text
                (noisy), False when searching a clean sheet name.
        skip_floor_plan: If True, skip floor plan keyword detection.
                Use when searching noisy full OCR text where incidental
                word co-occurrence (e.g., "mechanical" + "plans" in
                spec notes) causes false positives. Floor plan detection
                on full text is deferred to the fallback classifier.

    Returns:
        (category, reason) if classified, or (None, "") if no match.
    """
    if not title_block_text or not title_block_text.strip():
        return None, ""

    text = title_block_text.lower()

    # ── 1. SCHEDULE ──────────────────────────────────────────────────
    category, reason = _check_schedule(text)
    if category:
        return category, reason

    # ── 2. FLOOR_PLAN ────────────────────────────────────────────────
    if not skip_floor_plan:
        category, reason = _check_floor_plan(text, strict=strict)
        if category:
            return category, reason

    # ── 3. LEGEND ────────────────────────────────────────────────────
    category, reason = _check_legend(text)
    if category:
        return category, reason

    return None, ""


# ----------------------------------------------------------------------
# Internal checkers
# ----------------------------------------------------------------------

def _check_schedule(text: str) -> tuple[PageCategory | None, str]:
    """Check if title block text indicates a schedule page."""
    if SCHEDULE_KEYWORD not in text:
        return None, ""

    # Reject non-HVAC schedules
    for term in NON_HVAC_SCHEDULE_TERMS:
        if term in text:
            logger.debug(
                "Schedule keyword found but blocked by non-HVAC term '%s'.",
                term,
            )
            return None, ""

    return PageCategory.SCHEDULE, f"OCR: '{SCHEDULE_KEYWORD}' found in title block"


def _keywords_on_same_line(text: str, keywords: tuple[str, ...]) -> bool:
    """Check if ALL keywords appear on the same line in the text."""
    for line in text.split("\n"):
        if all(kw in line for kw in keywords):
            return True
    return False


def _check_floor_plan(
    text: str, strict: bool = False
) -> tuple[PageCategory | None, str]:
    """
    Check if title block text indicates a floor plan page.

    Priority:
        1. Primary keywords: "new" + "mechanical"/"work"/"mech"
        2. Secondary keywords: "mechanical"/"mech" + "plan"
           (only if "demo"/"demolition" is NOT present)

    Args:
        strict: If True, keywords must appear on the same line.
    """
    # Primary check
    for keywords in FLOOR_PLAN_PRIMARY:
        matched = (
            _keywords_on_same_line(text, keywords) if strict
            else all(kw in text for kw in keywords)
        )
        if matched:
            kw_str = " + ".join(f"'{k}'" for k in keywords)
            return (
                PageCategory.FLOOR_PLAN,
                f"OCR: primary floor plan match ({kw_str})",
            )

    # Secondary check — blocked if demo/demolition present
    has_exclusion = any(ex in text for ex in FLOOR_PLAN_EXCLUSIONS)
    if has_exclusion:
        return None, ""

    for keywords in FLOOR_PLAN_SECONDARY:
        matched = (
            _keywords_on_same_line(text, keywords) if strict
            else all(kw in text for kw in keywords)
        )
        if matched:
            kw_str = " + ".join(f"'{k}'" for k in keywords)
            return (
                PageCategory.FLOOR_PLAN,
                f"OCR: secondary floor plan match ({kw_str}, no demo/demolition)",
            )

    return None, ""


def _check_legend(text: str) -> tuple[PageCategory | None, str]:
    """
    Check if title block text indicates a legend page.

    Priority: "legend"/"legends" first, then "abbreviation"/"abbreviations".
    """
    # Primary
    for kw in LEGEND_PRIMARY:
        if kw in text:
            return PageCategory.LEGEND, f"OCR: '{kw}' found in title block"

    # Secondary
    for kw in LEGEND_SECONDARY:
        if kw in text:
            return PageCategory.LEGEND, f"OCR: '{kw}' found in title block"

    return None, ""
