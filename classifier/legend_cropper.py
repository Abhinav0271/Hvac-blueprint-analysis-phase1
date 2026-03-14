"""
classifier/legend_cropper.py
==============================
Interactive tkinter tool for cropping legend and floor plan images before
VLM counting.

Legend images are often too large (e.g. 11473x9000 px) — when sent to Gemini
they get downscaled and symbols become indistinguishable.  Floor plan images
may contain empty margins or notes areas that cause VLM hallucination.

This lets the user crop each image to just the relevant area so the VLM
receives sharp, focused images.
"""

from __future__ import annotations

import io
import logging

from classifier.models import ClassificationResult

logger = logging.getLogger(__name__)

try:
    import tkinter as tk
    from PIL import Image, ImageTk

    _HAS_GUI = True
except ImportError:
    _HAS_GUI = False


# ======================================================================
# Public API
# ======================================================================

def crop_floor_plan_interactive(result: ClassificationResult) -> None:
    """Open tkinter windows for the user to crop floor plan images.

    For each floor plan CroppedPage, opens a tkinter window where the user
    can draw a crop rectangle to select the relevant area.

    On Accept: replaces ``CroppedPage.image_bytes`` in-place with cropped PNG.
    On Skip/Close: no-op for that page, full image used as before.

    No-op when tkinter/Pillow not available (headless).
    """
    if not _HAS_GUI:
        logger.info("legend_cropper: tkinter/Pillow not available — skipping.")
        return

    for cp in result.cropped_pages:
        if cp.page_type == "FLOOR_PLAN" and cp.image_bytes:
            title = f"Crop Floor Plan — page {cp.page_number}"
            cropped = _CropWindow(cp.image_bytes, title=title).run()
            if cropped is not None:
                cp.image_bytes = cropped
                size_kb = len(cropped) / 1024
                logger.info(
                    "Floor plan page %d cropped — %.0f KB",
                    cp.page_number, size_kb,
                )
            else:
                logger.info(
                    "Floor plan page %d skipped — using full image.",
                    cp.page_number,
                )


# ======================================================================
# Tkinter crop window
# ======================================================================

class _CropWindow:
    """Displays an image and lets the user draw a crop rectangle."""

    _MIN_CROP_PX = 50  # minimum crop size in original pixels

    def __init__(self, image_bytes: bytes, title: str = "Crop Image") -> None:
        self._original = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        self._title = title
        self._result: bytes | None = None

        # Rectangle state (display coords)
        self._start_x = 0
        self._start_y = 0
        self._rect_id: int | None = None
        self._crop_box: tuple[int, int, int, int] | None = None  # original px

    def run(self) -> bytes | None:
        """Show the window, block until closed.  Returns cropped PNG bytes or None."""
        self._root = tk.Tk()
        self._root.title(self._title)
        self._root.protocol("WM_DELETE_WINDOW", self._on_skip)

        # Scale to 85% of screen
        screen_w = self._root.winfo_screenwidth()
        screen_h = self._root.winfo_screenheight()
        max_w = int(screen_w * 0.85)
        max_h = int(screen_h * 0.85) - 80  # leave room for buttons

        orig_w, orig_h = self._original.size
        self._scale = min(max_w / orig_w, max_h / orig_h, 1.0)
        disp_w = int(orig_w * self._scale)
        disp_h = int(orig_h * self._scale)

        self._display = self._original.resize(
            (disp_w, disp_h), Image.LANCZOS,
        )
        self._tk_image = ImageTk.PhotoImage(self._display)

        # Canvas
        self._canvas = tk.Canvas(
            self._root, width=disp_w, height=disp_h,
            cursor="crosshair",
        )
        self._canvas.pack()
        self._canvas.create_image(0, 0, anchor=tk.NW, image=self._tk_image)

        self._canvas.bind("<ButtonPress-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)

        # Status label
        self._status = tk.Label(
            self._root,
            text=f"Original: {orig_w} x {orig_h} px — draw a rectangle to crop",
            anchor=tk.W,
        )
        self._status.pack(fill=tk.X, padx=8, pady=(4, 0))

        # Buttons
        btn_frame = tk.Frame(self._root)
        btn_frame.pack(pady=8)

        self._accept_btn = tk.Button(
            btn_frame, text="Accept Crop", command=self._on_accept,
            state=tk.DISABLED,
        )
        self._accept_btn.pack(side=tk.LEFT, padx=6)

        tk.Button(
            btn_frame, text="Reset", command=self._on_reset,
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            btn_frame, text="Skip (use full image)", command=self._on_skip,
        ).pack(side=tk.LEFT, padx=6)

        self._root.mainloop()
        return self._result

    # ---- mouse handlers ----

    def _on_press(self, event: tk.Event) -> None:
        self._start_x = event.x
        self._start_y = event.y
        if self._rect_id is not None:
            self._canvas.delete(self._rect_id)
            self._rect_id = None
        self._crop_box = None
        self._accept_btn.config(state=tk.DISABLED)

    def _on_drag(self, event: tk.Event) -> None:
        if self._rect_id is not None:
            self._canvas.delete(self._rect_id)
        self._rect_id = self._canvas.create_rectangle(
            self._start_x, self._start_y, event.x, event.y,
            outline="red", dash=(4, 4), width=2,
        )

    def _on_release(self, event: tk.Event) -> None:
        # Convert display coords → original coords
        x1 = min(self._start_x, event.x)
        y1 = min(self._start_y, event.y)
        x2 = max(self._start_x, event.x)
        y2 = max(self._start_y, event.y)

        ox1 = int(x1 / self._scale)
        oy1 = int(y1 / self._scale)
        ox2 = int(x2 / self._scale)
        oy2 = int(y2 / self._scale)

        # Clamp to image bounds
        orig_w, orig_h = self._original.size
        ox1 = max(0, min(ox1, orig_w))
        oy1 = max(0, min(oy1, orig_h))
        ox2 = max(0, min(ox2, orig_w))
        oy2 = max(0, min(oy2, orig_h))

        crop_w = ox2 - ox1
        crop_h = oy2 - oy1

        if crop_w < self._MIN_CROP_PX or crop_h < self._MIN_CROP_PX:
            self._status.config(
                text=f"Selection too small ({crop_w}x{crop_h}) — "
                     f"minimum {self._MIN_CROP_PX}x{self._MIN_CROP_PX} px",
            )
            self._accept_btn.config(state=tk.DISABLED)
            self._crop_box = None
            return

        self._crop_box = (ox1, oy1, ox2, oy2)
        self._accept_btn.config(state=tk.NORMAL)
        self._status.config(
            text=f"Crop: ({ox1}, {oy1}) to ({ox2}, {oy2}) — "
                 f"{crop_w} x {crop_h} px",
        )

    # ---- button handlers ----

    def _on_accept(self) -> None:
        if self._crop_box is None:
            return
        cropped_img = self._original.crop(self._crop_box)
        buf = io.BytesIO()
        cropped_img.save(buf, format="PNG")
        self._result = buf.getvalue()
        self._root.destroy()

    def _on_reset(self) -> None:
        if self._rect_id is not None:
            self._canvas.delete(self._rect_id)
            self._rect_id = None
        self._crop_box = None
        self._accept_btn.config(state=tk.DISABLED)
        orig_w, orig_h = self._original.size
        self._status.config(
            text=f"Original: {orig_w} x {orig_h} px — draw a rectangle to crop",
        )

    def _on_skip(self) -> None:
        self._result = None
        self._root.destroy()
