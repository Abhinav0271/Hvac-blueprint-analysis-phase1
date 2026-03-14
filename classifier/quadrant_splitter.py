"""
classifier/quadrant_splitter.py
================================
Split cropped floor plan images into an NxN grid of tiles with overlap
for VLM/YOLO processing.

Each tile extends 5% past the grid line on each axis (10% total overlap),
ensuring equipment at tile boundaries is captured by at least two tiles
for reliable NMS deduplication at inference.

Default: 3x3 grid (9 tiles).
"""

from __future__ import annotations

import io
import logging

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

from classifier.models import CroppedPage, Quadrant

logger = logging.getLogger(__name__)


class QuadrantSplitter:
    """Split a CroppedPage into an NxN grid of overlapping tiles."""

    def __init__(
        self,
        rows: int = 3,
        cols: int = 3,
        overlap_frac: float = 0.10,
    ) -> None:
        self._rows = rows
        self._cols = cols
        self._overlap_frac = overlap_frac

    def split(self, cropped_page: CroppedPage) -> list[Quadrant]:
        """Split a CroppedPage into rows*cols tiles with overlap.

        Returns:
            List of Quadrant objects labeled "R1C1", "R1C2", ..., "R3C3".
        """
        img = Image.open(io.BytesIO(cropped_page.image_bytes))
        W, H = img.size

        cell_w = W / self._cols
        cell_h = H / self._rows
        pad_x = int(W * self._overlap_frac / 2)
        pad_y = int(H * self._overlap_frac / 2)

        tiles: list[Quadrant] = []

        for row in range(self._rows):
            for col in range(self._cols):
                # Base bounds (no overlap)
                base_x0 = int(col * cell_w)
                base_x1 = int((col + 1) * cell_w)
                base_y0 = int(row * cell_h)
                base_y1 = int((row + 1) * cell_h)

                # Expand by overlap padding, clamp to image bounds
                x0 = max(base_x0 - pad_x, 0)
                x1 = min(base_x1 + pad_x, W)
                y0 = max(base_y0 - pad_y, 0)
                y1 = min(base_y1 + pad_y, H)

                cropped = img.crop((x0, y0, x1, y1))
                buf = io.BytesIO()
                cropped.save(buf, format="PNG")
                png_bytes = buf.getvalue()

                label = f"R{row + 1}C{col + 1}"
                tiles.append(Quadrant(
                    label=label,
                    image_bytes=png_bytes,
                    x_offset=x0,
                    y_offset=y0,
                    width=x1 - x0,
                    height=y1 - y0,
                    page_number=cropped_page.page_number,
                ))

        logger.info(
            "Page %d: split into %dx%d grid (%dx%d source, overlap=%.0f%%, "
            "tile ~%dx%d)",
            cropped_page.page_number, self._rows, self._cols, W, H,
            self._overlap_frac * 100,
            tiles[0].width, tiles[0].height,
        )

        return tiles
