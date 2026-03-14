"""
classifier/models.py
====================
All enums and dataclasses for the HVAC page classification pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


# ======================================================================
# Enums
# ======================================================================

class PageCategory(str, Enum):
    """Classification category for a PDF page."""
    SCHEDULE = "SCHEDULE"
    FLOOR_PLAN = "FLOOR_PLAN"
    LEGEND = "LEGEND"
    OTHER = "OTHER"


# ======================================================================
# Title Block Info
# ======================================================================

@dataclass
class TitleBlockInfo:
    """Text and metadata extracted from a page's title block region."""
    text: str = ""                     # raw text from title block crop
    sheet_number: str | None = None    # e.g., "M-1.01"
    sheet_name: str | None = None      # e.g., "FIRST FLOOR MECHANICAL PLAN"
    sheet_prefix: str | None = None    # e.g., "M", "A", "E"
    is_mechanical: bool = True         # False if prefix is known non-mechanical


# ======================================================================
# Page Info
# ======================================================================

@dataclass
class PageInfo:
    """Classification result for a single page."""
    page_number: int                                   # 1-based
    category: PageCategory = PageCategory.OTHER
    confidence: str = "low"                            # "high", "medium", "low"
    reason: str = ""                                   # why this classification
    source: str = ""                                   # "ocr", "fallback", "user", "skipped"
    title_block: TitleBlockInfo | None = None          # title block extraction result


# ======================================================================
# Schedule Extraction
# ======================================================================

@dataclass
class ScheduleTable:
    """A single schedule table detected on a schedule page."""
    heading: str                                # raw heading, e.g., "AHU SCHEDULE"
    count: int                                  # number of equipment units
    tags: list[str] = field(default_factory=list)    # e.g., ["AHU-1", "AHU-2"]
    has_qty_column: bool = False                # whether a QTY column was detected
    page_number: int = 0                        # 1-based page number


@dataclass
class ScheduleExtractionResult:
    """Aggregated result of schedule extraction across all schedule pages."""
    tables: list[ScheduleTable] = field(default_factory=list)
    equipment_counts: dict[str, int] = field(default_factory=dict)   # heading -> count
    raw_ocr_texts: dict[int, str] = field(default_factory=dict)      # page_number -> OCR text
    status: str = "success"
    error: str | None = None


# ======================================================================
# YOLO Counting
# ======================================================================

@dataclass
class QuadrantCount:
    """Counting result for a single tile of a floor plan page."""
    page_number: int
    quadrant_label: str                             # "R1C1"–"R3C3"
    counts: dict[str, int] = field(default_factory=dict)  # category -> count
    raw_response: str = ""                          # debug info
    status: str = "success"                         # "success" | "error"
    error: str | None = None


@dataclass
class VLMCountingResult:
    """Aggregated counting result across all tiles and pages."""
    quadrant_counts: list[QuadrantCount] = field(default_factory=list)
    aggregated_counts: dict[str, int] = field(default_factory=dict)       # grand total
    floor_plan_totals: dict[int, dict[str, int]] = field(default_factory=dict)  # page -> {cat: count}
    status: str = "success"      # "success" | "partial" | "error" | "skipped"
    error: str | None = None


# ======================================================================
# Classification Result
# ======================================================================

@dataclass
class ClassificationResult:
    """Aggregated classification result for an entire PDF."""
    total_pages: int = 0
    pages: list[PageInfo] = field(default_factory=list)

    # Convenience page-number lists (1-based)
    schedule_pages: list[int] = field(default_factory=list)
    floor_plan_pages: list[int] = field(default_factory=list)
    legend_pages: list[int] = field(default_factory=list)
    skipped_pages: list[int] = field(default_factory=list)
    unclassified_pages: list[int] = field(default_factory=list)

    # Types not found after all passes
    missing_types: list[str] = field(default_factory=list)

    # User prompts for missing page types
    user_prompts: list[str] = field(default_factory=list)

    # Schedule extraction results (populated after classification)
    schedule_extraction: ScheduleExtractionResult | None = None

    # Legend OCR texts (populated after classification)
    legend_ocr_texts: dict[int, str] = field(default_factory=dict)  # page_number -> OCR text

    # Content cropping results (populated after classification)
    cropped_pages: list[CroppedPage] = field(default_factory=list)

    # Quadrant splits of floor plan pages (populated after content cropping)
    quadrants: dict[int, list[Quadrant]] = field(default_factory=dict)

    # YOLO counting results
    vlm_counting: VLMCountingResult | None = None

    status: str = "success"
    error: str | None = None


# ======================================================================
# Quadrant (floor plan tile for YOLO processing)
# ======================================================================

@dataclass
class Quadrant:
    """A tile of a cropped floor plan image."""
    label: str                          # "R1C1", "R1C2", ..., "R3C3"
    image_bytes: bytes = b""            # PNG image of the tile
    x_offset: int = 0                   # pixel offset from left edge of source image
    y_offset: int = 0                   # pixel offset from top edge of source image
    width: int = 0                      # tile image width in pixels
    height: int = 0                     # tile image height in pixels
    page_number: int = 0                # source page (from CroppedPage)


# ======================================================================
# Cropped Page (content cropping — title block panel removed)
# ======================================================================

@dataclass
class CroppedPage:
    """A page image with the title block panel removed."""
    page_number: int                        # 1-based (0 for external images)
    image_bytes: bytes = b""                # PNG image of the drawing content
    was_cropped: bool = False               # whether the title block was actually removed
    separator_frac: float | None = None     # separator position as fraction from left edge
    page_type: str = ""                     # "FLOOR_PLAN" or "LEGEND"
    is_external: bool = False               # True if user-provided image (not from PDF)


# ======================================================================
# Legend Score (used by fallback classifier / legend detector)
# ======================================================================

@dataclass
class LegendScore:
    """Scoring breakdown for legend detection on a single page."""
    page_number: int
    signal_a: float = 0.0
    signal_b: float = 0.0
    signal_c: float = 0.0
    signal_d: float = 0.0
    opencv_score: float = 0.0
    abbrev_score: float = 0.0
    combined_score: float = 0.0
    symbol_count: int = 0
    long_line_count: int = 0
    abbrev_match_count: int = 0
    confidence: str = "none"
    contains_legend_inset: bool = False
