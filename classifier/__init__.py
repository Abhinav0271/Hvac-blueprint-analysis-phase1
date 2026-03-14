"""
classifier — HVAC Page Classification Package
==============================================
Classifies mechanical drawing PDF pages into SCHEDULE, FLOOR_PLAN,
LEGEND, or OTHER using title block OCR with heuristic fallback.
"""

from classifier.models import (
    ClassificationResult,
    CroppedPage,
    PageCategory,
    PageInfo,
    Quadrant,
    QuadrantCount,
    ScheduleExtractionResult,
    ScheduleTable,
    VLMCountingResult,
)
from classifier.pipeline import HVACClassifier

__all__ = [
    "HVACClassifier",
    "ClassificationResult",
    "CroppedPage",
    "PageCategory",
    "PageInfo",
    "Quadrant",
    "QuadrantCount",
    "ScheduleExtractionResult",
    "ScheduleTable",
    "VLMCountingResult",
]
