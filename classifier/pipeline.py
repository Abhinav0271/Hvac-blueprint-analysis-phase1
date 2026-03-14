"""
classifier/pipeline.py
=======================
HVACClassifier — main orchestrator for the page classification pipeline.

Pipeline flow:
    1. Classify pages (OCR + fallback heuristics)
    2. Content cropping (remove title block panel)
    3. Quadrant splitting (3x3 grid with 10% overlap)
    4. YOLO equipment counting (with NMS deduplication)
"""

from __future__ import annotations

import logging
from pathlib import Path

import fitz

from classifier.constants import LEGEND_OCR_DPI
from classifier.fallback_classifier import FallbackClassifier
from classifier.models import (
    ClassificationResult,
    CroppedPage,
    PageCategory,
    PageInfo,
)
from classifier.ocr_classifier import classify_from_ocr
from classifier.ocr_engine import OCREngine
from classifier.quadrant_splitter import QuadrantSplitter
from classifier.schedule_extractor import ScheduleExtractor
from classifier.title_block import TitleBlockReader

logger = logging.getLogger(__name__)


class HVACClassifier:
    """
    Classify pages of a mechanical drawing PDF and count equipment
    using YOLO object detection.
    """

    def __init__(
        self,
        pdf_path: str | Path,
        google_vision_credentials: str | None = None,
        yolo_model_path: str | None = None,
    ) -> None:
        self.pdf_path = Path(pdf_path)
        self._ocr_engine = OCREngine(credentials=google_vision_credentials)
        self._tb_reader = TitleBlockReader(ocr_engine=self._ocr_engine)
        self._fallback = FallbackClassifier()
        self._schedule_extractor = ScheduleExtractor(ocr_engine=self._ocr_engine)
        self._quadrant_splitter = QuadrantSplitter()
        self._yolo_counter = None
        if yolo_model_path:
            from classifier.yolo_counter import YOLOCounter
            self._yolo_counter = YOLOCounter(model_path=yolo_model_path)
        self._doc: fitz.Document | None = None
        self._validate_input()

    # ------------------------------------------------------------------
    # Public API — Staged Methods
    # ------------------------------------------------------------------

    def classify(self) -> ClassificationResult:
        """Stage 1: Open PDF, classify all pages, build page lists."""
        result = ClassificationResult()

        self._doc = self._open_pdf()
        result.total_pages = len(self._doc)
        logger.info(
            "PDF loaded: %s (%d pages)", self.pdf_path.name, result.total_pages,
        )

        for page_idx in range(result.total_pages):
            page_num = page_idx + 1
            page = self._doc[page_idx]
            page_info = self._classify_page(page, page_num)
            result.pages.append(page_info)

        self._prioritize_ocr_floor_plans(result)
        self._build_page_lists(result)
        self._check_missing_types(result)
        self._log_summary(result)

        return result

    @staticmethod
    def rebuild_page_lists(result: ClassificationResult) -> None:
        """Re-derive convenience lists after modifications."""
        result.schedule_pages.clear()
        result.floor_plan_pages.clear()
        result.legend_pages.clear()
        result.skipped_pages.clear()
        result.unclassified_pages.clear()
        result.missing_types.clear()
        result.user_prompts.clear()

        HVACClassifier._build_page_lists(result)
        HVACClassifier._check_missing_types(result)

    def process(
        self,
        result: ClassificationResult,
        external_images: dict[str, bytes] | None = None,
    ) -> None:
        """Stage 2: Render floor plan pages as full-page images (no title block cropping).

        Images are stored as CroppedPages for the interactive crop step.
        Quadrant splitting happens AFTER the user crops, not here.
        """
        if self._doc is None:
            raise RuntimeError("No PDF open — call classify() first.")

        from classifier.constants import CONTENT_CROP_DPI

        # Render floor plan pages at full DPI (no title block separation)
        for page_num in result.floor_plan_pages:
            page = self._doc[page_num - 1]
            zoom = CONTENT_CROP_DPI / 72.0
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            result.cropped_pages.append(
                CroppedPage(
                    page_number=page_num,
                    image_bytes=pix.tobytes("png"),
                    was_cropped=False,
                    page_type="FLOOR_PLAN",
                )
            )
            logger.info("Page %d: rendered at %d DPI", page_num, CONTENT_CROP_DPI)

        # Append external (user-provided) images
        if external_images:
            for page_type, img_bytes in external_images.items():
                if page_type == "FLOOR_PLAN":
                    result.cropped_pages.append(
                        CroppedPage(
                            page_number=0,
                            image_bytes=img_bytes,
                            was_cropped=False,
                            page_type=page_type,
                            is_external=True,
                        )
                    )

    def count_equipment(self, result: ClassificationResult) -> None:
        """Stage 3: YOLO equipment counting."""
        if self._yolo_counter is None:
            logger.info("No YOLO model configured — skipping equipment counting.")
            return

        logger.info("Starting YOLO equipment counting...")
        result.vlm_counting = self._yolo_counter.count(
            result, cropped_pages=result.cropped_pages
        )
        logger.info(
            "YOLO counting complete: status=%s, %d tiles processed.",
            result.vlm_counting.status,
            len(result.vlm_counting.quadrant_counts),
        )

    def close(self) -> None:
        """Close the PDF document if open."""
        if self._doc is not None:
            self._doc.close()
            self._doc = None

    # ------------------------------------------------------------------
    # Per-Page Classification
    # ------------------------------------------------------------------

    def _classify_page(self, page: fitz.Page, page_num: int) -> PageInfo:
        """Classify a single page through the full pipeline."""
        # Step 0: Read title block
        tb_info = self._tb_reader.read(page)

        # Step 1: Pre-filter non-mechanical pages
        if not tb_info.is_mechanical:
            logger.info(
                "Page %d → SKIPPED (non-mechanical prefix: %s)",
                page_num, tb_info.sheet_prefix,
            )
            return PageInfo(
                page_number=page_num,
                category=PageCategory.OTHER,
                confidence="high",
                reason=f"Non-mechanical sheet prefix: {tb_info.sheet_prefix}",
                source="skipped",
                title_block=tb_info,
            )

        # Step 2: Pass 1 — OCR classification
        category, reason = classify_from_ocr(tb_info.sheet_name or "")
        if category is None and tb_info.text:
            category, reason = classify_from_ocr(
                tb_info.text, strict=True, skip_floor_plan=True
            )

        if category is not None:
            logger.info(
                "Page %d → %s (OCR) — %s",
                page_num, category.value, reason,
            )
            return PageInfo(
                page_number=page_num,
                category=category,
                confidence="high",
                reason=reason,
                source="ocr",
                title_block=tb_info,
            )

        # Step 3: Pass 2 — Heuristic fallback
        logger.debug(
            "Page %d: OCR classification failed, trying fallback...",
            page_num,
        )
        fallback_result = self._fallback.classify(
            page, page_num, is_mechanical=tb_info.is_mechanical
        )
        fallback_result.title_block = tb_info

        logger.info(
            "Page %d → %s (%s) — %s",
            page_num, fallback_result.category.value,
            fallback_result.source, fallback_result.reason,
        )
        return fallback_result

    # ------------------------------------------------------------------
    # Post-Processing
    # ------------------------------------------------------------------

    @staticmethod
    def _prioritize_ocr_floor_plans(result: ClassificationResult) -> None:
        """If OCR found floor plans, demote all fallback floor plans to OTHER."""
        ocr_fps = [
            p for p in result.pages
            if p.category == PageCategory.FLOOR_PLAN and p.source == "ocr"
        ]
        if not ocr_fps:
            return

        ocr_pages = ", ".join(str(p.page_number) for p in ocr_fps)
        for p in result.pages:
            if p.category == PageCategory.FLOOR_PLAN and p.source == "fallback":
                logger.info(
                    "Page %d: demoting fallback FLOOR_PLAN → OTHER "
                    "(OCR floor plan on page %s)",
                    p.page_number, ocr_pages,
                )
                p.category = PageCategory.OTHER
                p.reason = (
                    f"Demoted: OCR floor plan exists (page {ocr_pages})"
                )
                p.confidence = "low"

    @staticmethod
    def _build_page_lists(result: ClassificationResult) -> None:
        """Populate convenience page-number lists from classified pages."""
        for pi in result.pages:
            if pi.source == "skipped":
                result.skipped_pages.append(pi.page_number)
            elif pi.category == PageCategory.SCHEDULE:
                result.schedule_pages.append(pi.page_number)
            elif pi.category == PageCategory.FLOOR_PLAN:
                result.floor_plan_pages.append(pi.page_number)
            elif pi.category == PageCategory.LEGEND:
                result.legend_pages.append(pi.page_number)
            else:
                result.unclassified_pages.append(pi.page_number)

    @staticmethod
    def _check_missing_types(result: ClassificationResult) -> None:
        """Check if any of the 3 required page types are missing."""
        required = {
            "SCHEDULE": result.schedule_pages,
            "FLOOR_PLAN": result.floor_plan_pages,
            "LEGEND": result.legend_pages,
        }

        for type_name, pages in required.items():
            if not pages:
                result.missing_types.append(type_name)
                friendly = type_name.replace("_", " ").title()
                result.user_prompts.append(
                    f"{friendly} page not found. "
                    f"Please provide the {friendly.lower()} page as an image."
                )

        if len(result.floor_plan_pages) > 1:
            pages_str = ", ".join(str(p) for p in result.floor_plan_pages)
            result.user_prompts.append(
                f"Multiple floor plan pages found: [{pages_str}]. "
                f"Please select the correct floor plan page(s)."
            )

    @staticmethod
    def _log_summary(result: ClassificationResult) -> None:
        """Log classification summary."""
        logger.info(
            "Classification complete: %d schedule, %d floor plan, %d legend, "
            "%d skipped, %d unclassified.",
            len(result.schedule_pages),
            len(result.floor_plan_pages),
            len(result.legend_pages),
            len(result.skipped_pages),
            len(result.unclassified_pages),
        )
        if result.missing_types:
            logger.warning("Missing page types: %s", result.missing_types)
        if result.user_prompts:
            for prompt in result.user_prompts:
                logger.warning("USER ACTION NEEDED: %s", prompt)

    # ------------------------------------------------------------------
    # Validation & PDF Opening
    # ------------------------------------------------------------------

    def _validate_input(self) -> None:
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")
        if self.pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected .pdf, got: {self.pdf_path.suffix}")

    def _open_pdf(self) -> fitz.Document:
        try:
            doc = fitz.open(str(self.pdf_path))
        except Exception as exc:
            raise RuntimeError(f"Cannot open PDF: {exc}") from exc
        if doc.is_encrypted:
            doc.close()
            raise PermissionError("PDF is encrypted / password-protected.")
        return doc
