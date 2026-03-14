"""
classifier/yolo_counter.py
===========================
YOLO-based HVAC equipment counting with NMS deduplication.

Counts D/G and VAV detections per floor plan tile using a trained YOLOv8
model.  Because tiles overlap (10%), equipment near tile boundaries may be
detected in multiple tiles.  After per-tile inference, all detections are
mapped to page-level coordinates and deduplicated via Non-Maximum
Suppression (NMS) per class per page.

Aggregates into the same VLMCountingResult structure used by VLMCounter so
all downstream code (printing, JSON export) works unchanged.

Note: YOLO detects two classes (VAV=0, DG=1). It cannot distinguish VAV
subtypes (VAV w/RHC, FPVAV) — those remain zero. Subtype breakdown can
be added later via schedule cross-referencing.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None

from classifier.models import (
    ClassificationResult,
    Quadrant,
    QuadrantCount,
    VLMCountingResult,
)

logger = logging.getLogger(__name__)

# YOLO class index → pipeline category
# Must match obj.names / dataset.yaml
YOLO_CLASS_MAP: dict[int, str] = {
    0: "VAV",
    1: "D/G",
    2: "FPVAV",
    # 3: "Coils" — not yet annotated
    4: "VAV designation box",
    5: "Square Supply Air Diffuser",
}

# Output categories (matches VLMCounter for compatibility + new classes)
YOLO_CATEGORIES: list[str] = [
    "D/G", "VAV w/RHC", "VAV", "FPVAV",
    "VAV designation box", "Square Supply Air Diffuser",
]


@dataclass
class Detection:
    """A single YOLO detection in page-level coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    category: str
    tile_label: str  # which tile produced this detection


class YOLOCounter:
    """Count D/G and VAV equipment using a trained YOLOv8 model."""

    # Colors for bounding boxes: class name → (R, G, B)
    _BOX_COLORS: dict[str, tuple[int, int, int]] = {
        "D/G": (255, 0, 0),                    # red
        "VAV": (0, 0, 255),                     # blue
        "FPVAV": (0, 200, 0),                   # green
        "VAV designation box": (255, 165, 0),   # orange
        "Square Supply Air Diffuser": (255, 0, 255),  # magenta
    }

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.25,
        imgsz: int = 1280,
        iou_threshold: float = 0.3,
        save_debug: bool = True,
    ) -> None:
        from ultralytics import YOLO

        self._model_path = Path(model_path)
        if not self._model_path.exists():
            raise FileNotFoundError(f"YOLO model not found: {self._model_path}")

        self._model = YOLO(str(self._model_path))
        self._confidence = confidence
        self._imgsz = imgsz
        self._iou_threshold = iou_threshold
        self._save_debug = save_debug
        self._debug_dir = Path("debug")
        if self._save_debug:
            self._debug_dir.mkdir(exist_ok=True)
        logger.info(
            "YOLOCounter: loaded model from %s (conf=%.2f, imgsz=%d, iou_thresh=%.2f)",
            self._model_path, self._confidence, self._imgsz, self._iou_threshold,
        )

    def count(self, result: ClassificationResult, cropped_pages: list | None = None) -> VLMCountingResult:
        """Count equipment across all floor plan tiles with NMS dedup."""
        if not result.quadrants:
            logger.info("YOLOCounter: no tiles to process.")
            return VLMCountingResult(status="skipped", error="No tiles available")

        all_tile_counts: list[QuadrantCount] = []
        # page_num → list of Detection (in page coordinates)
        page_detections: dict[int, list[Detection]] = {}
        success_count = 0
        total_count = 0

        for page_num in sorted(result.quadrants.keys()):
            tiles = result.quadrants[page_num]
            page_detections[page_num] = []

            for tile in tiles:
                total_count += 1
                qc, detections = self._detect_tile(page_num, tile)
                all_tile_counts.append(qc)
                page_detections[page_num].extend(detections)
                if qc.status == "success":
                    success_count += 1

        # NMS deduplication per page
        floor_plan_totals: dict[int, dict[str, int]] = {}
        for page_num, detections in page_detections.items():
            deduped = self._nms_per_class(detections)
            counts = {cat: 0 for cat in YOLO_CATEGORIES}
            for det in deduped:
                counts[det.category] += 1
            floor_plan_totals[page_num] = counts

            raw_count = len(detections)
            deduped_count = len(deduped)
            removed = raw_count - deduped_count
            logger.info(
                "YOLOCounter: page %d — %d raw detections → %d after NMS "
                "(%d duplicates removed, IoU>%.2f)",
                page_num, raw_count, deduped_count, removed,
                self._iou_threshold,
            )

        # Save full-page debug images with NMS-deduplicated detections
        if self._save_debug and cropped_pages:
            page_image_map = {cp.page_number: cp for cp in cropped_pages}
            for page_num, detections in page_detections.items():
                deduped = self._nms_per_class(detections)
                cp = page_image_map.get(page_num)
                if cp:
                    self._save_full_page_debug(cp, deduped, page_num)

        aggregated = self._aggregate_grand_total(floor_plan_totals)

        if success_count == total_count:
            status = "success"
        elif success_count > 0:
            status = "partial"
        else:
            status = "error"

        return VLMCountingResult(
            quadrant_counts=all_tile_counts,
            aggregated_counts=aggregated,
            floor_plan_totals=floor_plan_totals,
            status=status,
        )

    # ------------------------------------------------------------------
    # Per-tile inference
    # ------------------------------------------------------------------

    def _detect_tile(
        self,
        page_number: int,
        tile: Quadrant,
    ) -> tuple[QuadrantCount, list[Detection]]:
        """Run YOLO on a single tile.

        Returns:
            (QuadrantCount for per-tile logging, list of Detections in page coords)
        """
        try:
            img = Image.open(io.BytesIO(tile.image_bytes))
            results = self._model.predict(
                source=img,
                conf=self._confidence,
                imgsz=self._imgsz,
                verbose=False,
            )
        except Exception as exc:
            logger.warning(
                "YOLOCounter: inference failed for page %d %s: %s",
                page_number, tile.label, exc,
            )
            return (
                QuadrantCount(
                    page_number=page_number,
                    quadrant_label=tile.label,
                    status="error",
                    error=str(exc),
                ),
                [],
            )

        counts: dict[str, int] = {cat: 0 for cat in YOLO_CATEGORIES}
        detections: list[Detection] = []

        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy()
                confs = boxes.conf.cpu().numpy()

                for i in range(len(xyxy)):
                    cls_id = int(cls_ids[i])
                    category = YOLO_CLASS_MAP.get(cls_id)
                    if category is None or category not in counts:
                        continue

                    counts[category] += 1

                    # Convert tile-local coords → page-level coords
                    tx1, ty1, tx2, ty2 = xyxy[i]
                    det = Detection(
                        x1=tile.x_offset + float(tx1),
                        y1=tile.y_offset + float(ty1),
                        x2=tile.x_offset + float(tx2),
                        y2=tile.y_offset + float(ty2),
                        confidence=float(confs[i]),
                        category=category,
                        tile_label=tile.label,
                    )
                    detections.append(det)

                # Save annotated debug image
                if self._save_debug:
                    self._save_debug_image(
                        img, boxes, page_number, tile.label,
                    )

        logger.info(
            "YOLOCounter: page %d %s — D/G=%d, VAV=%d (raw, conf>=%.2f)",
            page_number, tile.label,
            counts["D/G"], counts["VAV"], self._confidence,
        )

        raw = (
            f"YOLO: {sum(counts.values())} detections "
            f"(D/G={counts['D/G']}, VAV={counts['VAV']}, conf>={self._confidence})"
        )

        qc = QuadrantCount(
            page_number=page_number,
            quadrant_label=tile.label,
            counts=counts,
            raw_response=raw,
            status="success",
        )
        return qc, detections

    # ------------------------------------------------------------------
    # NMS deduplication
    # ------------------------------------------------------------------

    def _nms_per_class(self, detections: list[Detection]) -> list[Detection]:
        """Run NMS separately for each class, return deduplicated detections."""
        if not detections:
            return []

        # Group by category
        by_class: dict[str, list[Detection]] = {}
        for det in detections:
            by_class.setdefault(det.category, []).append(det)

        kept: list[Detection] = []
        for category, dets in by_class.items():
            kept.extend(self._nms(dets))

        return kept

    def _nms(self, detections: list[Detection]) -> list[Detection]:
        """Standard greedy NMS on a list of same-class detections."""
        if not detections:
            return []

        # Sort by confidence descending
        dets = sorted(detections, key=lambda d: d.confidence, reverse=True)

        boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets])
        scores = np.array([d.confidence for d in dets])

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)

        keep: list[int] = []
        suppressed = set()

        for i in range(len(dets)):
            if i in suppressed:
                continue
            keep.append(i)

            # Compute IoU with all remaining
            xx1 = np.maximum(x1[i], x1[i + 1:])
            yy1 = np.maximum(y1[i], y1[i + 1:])
            xx2 = np.minimum(x2[i], x2[i + 1:])
            yy2 = np.minimum(y2[i], y2[i + 1:])

            inter_w = np.maximum(0.0, xx2 - xx1)
            inter_h = np.maximum(0.0, yy2 - yy1)
            intersection = inter_w * inter_h

            union = areas[i] + areas[i + 1:] - intersection
            iou = np.where(union > 0, intersection / union, 0.0)

            # Suppress detections with IoU above threshold
            for j_offset in np.where(iou > self._iou_threshold)[0]:
                suppressed.add(i + 1 + j_offset)

        return [dets[i] for i in keep]

    # ------------------------------------------------------------------
    # Debug visualization
    # ------------------------------------------------------------------

    def _save_debug_image(
        self,
        img: Image.Image,
        boxes,
        page_number: int,
        tile_label: str,
    ) -> None:
        """Draw bounding boxes on the tile and save to debug/."""
        try:
            annotated = img.copy().convert("RGB")
            draw = ImageDraw.Draw(annotated)

            xyxy = boxes.xyxy.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy()
            confs = boxes.conf.cpu().numpy()

            for i in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[i]
                cls_id = int(cls_ids[i])
                conf = float(confs[i])
                category = YOLO_CLASS_MAP.get(cls_id, f"cls{cls_id}")
                color = self._BOX_COLORS.get(category, (0, 255, 0))

                # Draw box (3px wide)
                for w in range(3):
                    draw.rectangle(
                        [x1 - w, y1 - w, x2 + w, y2 + w],
                        outline=color,
                    )

                # Label
                label = f"{category} {conf:.2f}"
                draw.text((x1, y1 - 15), label, fill=color)

            fname = f"p{page_number}_{tile_label}.png"
            annotated.save(self._debug_dir / fname)
            logger.info("Debug image saved: %s", fname)
        except Exception as exc:
            logger.warning("Failed to save debug image: %s", exc)

    # ------------------------------------------------------------------
    # Full-page debug visualization (post-NMS)
    # ------------------------------------------------------------------

    def _save_full_page_debug(
        self,
        cropped_page,
        detections: list[Detection],
        page_number: int,
    ) -> None:
        """Draw filled semi-transparent bounding boxes on the full page image."""
        try:
            base = Image.open(io.BytesIO(cropped_page.image_bytes)).convert("RGBA")
            overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            for det in detections:
                color = self._BOX_COLORS.get(det.category, (0, 255, 0))
                # Semi-transparent fill (alpha=80)
                fill = color + (80,)
                # Solid outline
                outline = color + (255,)
                draw.rectangle([det.x1, det.y1, det.x2, det.y2], fill=fill, outline=outline, width=3)
                label = f"{det.category} {det.confidence:.2f}"
                draw.text((det.x1, det.y1 - 15), label, fill=outline)

            composite = Image.alpha_composite(base, overlay).convert("RGB")

            # Add legend with counts
            counts: dict[str, int] = {}
            for det in detections:
                counts[det.category] = counts.get(det.category, 0) + 1
            legend_text = "  |  ".join(f"{cat}: {n}" for cat, n in sorted(counts.items()))
            legend_draw = ImageDraw.Draw(composite)
            legend_draw.rectangle([0, 0, len(legend_text) * 10 + 20, 30], fill=(255, 255, 255))
            legend_draw.text((10, 8), legend_text, fill=(0, 0, 0))

            fname = f"p{page_number}_full_page_detections.png"
            composite.save(self._debug_dir / fname)
            logger.info("Full-page debug image saved: %s (%d detections)", fname, len(detections))
        except Exception as exc:
            logger.warning("Failed to save full-page debug image: %s", exc)

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate_grand_total(
        floor_plan_totals: dict[int, dict[str, int]],
    ) -> dict[str, int]:
        """Sum per-page totals into a grand total."""
        grand: dict[str, int] = {cat: 0 for cat in YOLO_CATEGORIES}
        for page_counts in floor_plan_totals.values():
            for cat, count in page_counts.items():
                grand[cat] += count
        return grand
