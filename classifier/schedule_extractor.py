"""
classifier/schedule_extractor.py
=================================
ScheduleExtractor — OCR schedule pages, detect table headings, count
equipment tags under each heading.

This gives authoritative equipment counts for tagged items (AHUs, pumps,
FCUs, etc.). VAV/D/G quantities are NOT solved here — those come from
floor plan visual counting.

Algorithm per page:
    1. Render full page at 200 DPI, OCR with DOCUMENT_TEXT_DETECTION
    2. Split text into lines
    3. Find heading lines matching SCHEDULE_HEADING_RE
    4. For each heading, body = lines until next heading or end
    5. Detect header row (2+ TABLE_HEADER_KEYWORDS) — skip it
    6. Check for QTY column in header row
    7. Find all equipment tags (EQUIPMENT_TAG_RE) in body lines
    8. Count unique tags (or sum QTY if reliable)
    9. Build ScheduleTable per heading
"""

from __future__ import annotations

import logging
import re

import fitz

from classifier.constants import (
    EQUIPMENT_TAG_BLACKLIST,
    EQUIPMENT_TAG_RE,
    NON_HVAC_SCHEDULE_TERMS,
    QTY_KEYWORDS,
    SCHEDULE_HEADING_MAX_LEN,
    SCHEDULE_HEADING_RE,
    SCHEDULE_OCR_DPI,
    TABLE_HEADER_KEYWORDS,
)
from classifier.models import ScheduleExtractionResult, ScheduleTable
from classifier.ocr_engine import OCREngine

logger = logging.getLogger(__name__)

# Minimum number of header keywords a line must contain to be a header row
_MIN_HEADER_KEYWORDS = 2

# Regex to extract a number from a QTY cell (e.g., "2", "3", "1")
_QTY_VALUE_RE = re.compile(r"\b(\d{1,3})\b")


class ScheduleExtractor:
    """
    Extract equipment counts from SCHEDULE pages via OCR.

    Usage::

        extractor = ScheduleExtractor(ocr_engine)
        result = extractor.extract(doc, schedule_pages=[5, 8])
        print(result.equipment_counts)  # {"AHU SCHEDULE": 3, "PUMP SCHEDULE": 4}
    """

    def __init__(self, ocr_engine: OCREngine) -> None:
        self._ocr = ocr_engine

    def extract(
        self,
        doc: fitz.Document,
        schedule_pages: list[int],
    ) -> ScheduleExtractionResult:
        """
        Extract schedule tables from the given pages.

        Args:
            doc: Open fitz.Document.
            schedule_pages: 1-based page numbers classified as SCHEDULE.

        Returns:
            ScheduleExtractionResult with tables, counts, and raw OCR text.
        """
        result = ScheduleExtractionResult()

        try:
            for page_num in schedule_pages:
                page_idx = page_num - 1
                if page_idx < 0 or page_idx >= len(doc):
                    logger.warning("Schedule page %d out of range, skipping.", page_num)
                    continue

                page = doc[page_idx]
                text = self._ocr_schedule_page(page, page_num)
                result.raw_ocr_texts[page_num] = text

                if not text.strip():
                    logger.warning("Schedule page %d: no text extracted.", page_num)
                    continue

                tables = self._extract_tables_from_text(text, page_num)
                result.tables.extend(tables)

            # Aggregate equipment counts
            for table in result.tables:
                if table.heading in result.equipment_counts:
                    result.equipment_counts[table.heading] += table.count
                else:
                    result.equipment_counts[table.heading] = table.count

        except Exception as exc:
            logger.exception("Schedule extraction failed.")
            result.status = "error"
            result.error = str(exc)

        return result

    # ------------------------------------------------------------------
    # OCR
    # ------------------------------------------------------------------

    def _ocr_schedule_page(self, page: fitz.Page, page_num: int) -> str:
        """OCR a full schedule page. Falls back to fitz if OCR returns nothing."""
        text = ""
        if self._ocr.has_ocr():
            logger.info(
                "Schedule page %d: OCR at %d DPI (DOCUMENT_TEXT_DETECTION)...",
                page_num, SCHEDULE_OCR_DPI,
            )
            text = self._ocr.ocr_page(
                page,
                dpi=SCHEDULE_OCR_DPI,
                feature_type="DOCUMENT_TEXT_DETECTION",
            )

        if not text:
            logger.info("Schedule page %d: falling back to fitz text.", page_num)
            text = page.get_text("text")

        return text

    # ------------------------------------------------------------------
    # Table Extraction
    # ------------------------------------------------------------------

    def _extract_tables_from_text(
        self, text: str, page_num: int
    ) -> list[ScheduleTable]:
        """
        Parse OCR text to find schedule headings and count equipment tags.
        """
        lines = text.split("\n")

        # Find all heading positions
        headings: list[tuple[int, str]] = []  # (line_index, heading_text)
        for i, line in enumerate(lines):
            stripped = line.strip()
            if len(stripped) > SCHEDULE_HEADING_MAX_LEN:
                continue
            m = SCHEDULE_HEADING_RE.match(stripped)
            if not m:
                continue
            heading = m.group(0).strip()
            # Filter non-HVAC headings
            if self._is_non_hvac_heading(heading):
                logger.debug("Skipping non-HVAC heading: %r", heading)
                continue
            # Clean up heading: take the matched group up to "SCHEDULE"
            heading = self._normalize_heading(heading)
            headings.append((i, heading))

        if not headings:
            logger.info("Schedule page %d: no headings found.", page_num)
            return []

        logger.info(
            "Schedule page %d: found %d heading(s): %s",
            page_num, len(headings),
            [h for _, h in headings],
        )

        # Extract tables between headings
        tables: list[ScheduleTable] = []
        for idx, (line_idx, heading) in enumerate(headings):
            # Body extends from heading+1 to next heading (or end)
            if idx + 1 < len(headings):
                end_idx = headings[idx + 1][0]
            else:
                end_idx = len(lines)

            body_lines = lines[line_idx + 1 : end_idx]
            table = self._parse_table_body(heading, body_lines, page_num)
            tables.append(table)

        return tables

    def _parse_table_body(
        self, heading: str, body_lines: list[str], page_num: int
    ) -> ScheduleTable:
        """
        Parse the body lines under a heading to count equipment.

        Strategy:
        1. Detect header row (line with 2+ TABLE_HEADER_KEYWORDS)
        2. Check for QTY column
        3. Collect all equipment tags from remaining lines
        4. If QTY column found with reliable data, try qty-based counting
        5. Otherwise, count unique tags
        """
        has_qty = False
        header_row_idx = None

        # Find header row
        for i, line in enumerate(body_lines):
            lower = line.lower()
            matches = sum(1 for kw in TABLE_HEADER_KEYWORDS if kw in lower)
            if matches >= _MIN_HEADER_KEYWORDS:
                header_row_idx = i
                has_qty = any(kw in lower for kw in QTY_KEYWORDS)
                break

        # Lines after header row (or all body lines if no header found)
        data_start = (header_row_idx + 1) if header_row_idx is not None else 0
        data_lines = body_lines[data_start:]

        # Collect equipment tags
        all_tags: list[str] = []
        for line in data_lines:
            for m in EQUIPMENT_TAG_RE.finditer(line):
                tag = m.group(1).strip().upper()
                # Filter out blacklisted prefixes (NOTE-2, WITH-1, etc.)
                prefix = tag.split("-")[0] if "-" in tag else tag.rstrip("0123456789")
                if prefix in EQUIPMENT_TAG_BLACKLIST:
                    continue
                all_tags.append(tag)

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique_tags: list[str] = []
        for tag in all_tags:
            if tag not in seen:
                seen.add(tag)
                unique_tags.append(tag)

        count = len(unique_tags)

        # If QTY column detected, try to extract qty values per tag row
        # This is best-effort — OCR column alignment can be imperfect
        if has_qty and header_row_idx is not None:
            qty_count = self._try_qty_counting(data_lines, unique_tags)
            if qty_count is not None and qty_count > 0:
                count = qty_count
                logger.debug(
                    "%s: QTY-based count = %d (tag count = %d)",
                    heading, qty_count, len(unique_tags),
                )

        logger.info(
            "%s (page %d): %d unit(s), tags=%s, qty_col=%s",
            heading, page_num, count, unique_tags, has_qty,
        )

        return ScheduleTable(
            heading=heading,
            count=count,
            tags=unique_tags,
            has_qty_column=has_qty,
            page_number=page_num,
        )

    # ------------------------------------------------------------------
    # QTY Column Handling
    # ------------------------------------------------------------------

    @staticmethod
    def _try_qty_counting(
        data_lines: list[str], tags: list[str]
    ) -> int | None:
        """
        Try to extract QTY values from data lines.

        Heuristic: for each line containing an equipment tag, look for
        a standalone small number (1-3 digits) that could be the qty.
        Sum these up.

        Returns the total qty, or None if the extraction seems unreliable.
        """
        if not tags:
            return None

        tag_set = set(tags)
        total_qty = 0
        matched_rows = 0

        for line in data_lines:
            # Check if this line contains a known tag
            line_upper = re.sub(r"\s+", "-", line.upper().strip())
            has_tag = False
            for tag in tag_set:
                if tag in line_upper:
                    has_tag = True
                    break

            if not has_tag:
                continue

            # Look for a qty value — a small standalone number
            # We look for numbers that are likely qty (1-99), not CFM/HP values
            # This is imperfect — OCR can jumble columns
            nums = _QTY_VALUE_RE.findall(line)
            if nums:
                # Take the first small number (<=99) as qty
                for n in nums:
                    val = int(n)
                    if 1 <= val <= 99:
                        total_qty += val
                        matched_rows += 1
                        break

        # Reliability check: we should have found qty for most tags
        if matched_rows < len(tags) * 0.5:
            return None  # too few matches, unreliable

        return total_qty

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_non_hvac_heading(heading: str) -> bool:
        """Check if a heading contains non-HVAC terms."""
        lower = heading.lower()
        return any(term in lower for term in NON_HVAC_SCHEDULE_TERMS)

    @staticmethod
    def _normalize_heading(heading: str) -> str:
        """
        Clean up a heading string.

        Strips trailing suffixes like "- TYPE A", trims whitespace,
        and normalizes to uppercase.
        """
        # Remove trailing " - TYPE X" or " - CONTINUED"
        h = re.sub(r"\s*[-–—]\s*(TYPE\s+\w+|CONT(?:INUED)?\.?)\s*$", "", heading, flags=re.IGNORECASE)
        # Collapse whitespace
        h = re.sub(r"\s+", " ", h).strip().upper()
        return h
