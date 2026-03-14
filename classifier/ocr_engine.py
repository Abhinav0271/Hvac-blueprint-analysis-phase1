"""
classifier/ocr_engine.py
=========================
Shared OCR engine — provides Google Vision OCR and fitz text extraction
as reusable methods for the entire classifier package.

Supports three modes:
    1. fitz-only (no credentials) — works for vector/CAD PDFs with embedded text
    2. API key (string starting with "AIza") — REST API via requests.post()
    3. Service account JSON (file path) — google-cloud-vision client library

Extracted from title_block.py to allow reuse by schedule_extractor.py and
future modules without duplicating OCR setup/teardown logic.
"""

from __future__ import annotations

import base64
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional imports
# ---------------------------------------------------------------------------
_VISION_AVAILABLE = False
try:
    from google.cloud import vision  # noqa: F401
    _VISION_AVAILABLE = True
except ImportError:
    pass

_REQUESTS_AVAILABLE = False
try:
    import requests  # noqa: F401
    _REQUESTS_AVAILABLE = True
except ImportError:
    pass

_VISION_REST_URL = "https://vision.googleapis.com/v1/images:annotate"


class OCREngine:
    """
    Shared OCR engine wrapping Google Vision API and fitz text extraction.

    Usage::

        engine = OCREngine()                         # fitz-only
        engine = OCREngine("AIzaSy...")               # API key
        engine = OCREngine("service-account.json")    # service account

        text = engine.ocr_image(png_bytes)
        text = engine.ocr_page(fitz_page, dpi=200)
    """

    def __init__(self, credentials: str | None = None) -> None:
        self._vision_client = None
        self._api_key: str | None = None
        self._ocr_mode: str = "fitz"  # "fitz", "client", or "api_key"

        if credentials:
            self._setup_vision(credentials)
        else:
            logger.info("OCREngine: no credentials — fitz text extraction only.")

    @property
    def ocr_mode(self) -> str:
        """Current OCR backend: 'fitz', 'api_key', or 'client'."""
        return self._ocr_mode

    def has_ocr(self) -> bool:
        """True if Google Vision OCR is available (not fitz-only)."""
        return self._ocr_mode in ("client", "api_key")

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup_vision(self, credentials: str) -> None:
        """Initialize Google Vision via API key or service account JSON."""
        if credentials.startswith("AIza"):
            if not _REQUESTS_AVAILABLE:
                logger.warning(
                    "requests not installed. Run: pip install requests. "
                    "Falling back to fitz."
                )
                return
            self._api_key = credentials
            self._ocr_mode = "api_key"
            logger.info("OCREngine: Google Vision initialized (API key mode).")
            return

        # Service account JSON file
        if not _VISION_AVAILABLE:
            logger.warning(
                "google-cloud-vision not installed. "
                "Run: pip install google-cloud-vision. "
                "Falling back to fitz."
            )
            return
        try:
            from google.cloud import vision as gv
            import os
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials
            self._vision_client = gv.ImageAnnotatorClient()
            self._ocr_mode = "client"
            logger.info("OCREngine: Google Vision initialized (service account mode).")
        except Exception as exc:
            logger.warning("OCREngine: Google Vision setup failed: %s. Using fitz.", exc)
            self._vision_client = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ocr_image(
        self,
        image_bytes: bytes,
        feature_type: str = "TEXT_DETECTION",
    ) -> str:
        """
        OCR an image (PNG/JPEG bytes) using the configured backend.

        Args:
            image_bytes: Raw image bytes (PNG or JPEG).
            feature_type: Google Vision feature type.
                "TEXT_DETECTION" — word-level OCR (default, used by title block).
                "DOCUMENT_TEXT_DETECTION" — layout-aware OCR (better for tables).

        Returns:
            Extracted text as a string, or "" on failure / no text.
        """
        if self._ocr_mode == "api_key":
            return self._ocr_via_api_key(image_bytes, feature_type)
        if self._ocr_mode == "client":
            return self._ocr_via_client(image_bytes, feature_type)
        return ""

    def ocr_page(
        self,
        page,
        dpi: int = 150,
        feature_type: str = "TEXT_DETECTION",
        clip=None,
    ) -> str:
        """
        Render a fitz.Page (or a clip of it) to an image and OCR it.

        Args:
            page: A fitz.Page object.
            dpi: Rendering resolution (default 150 for title blocks, 200 for schedules).
            feature_type: Google Vision feature type.
            clip: Optional fitz.Rect to render only a portion of the page.

        Returns:
            Extracted text as a string, or "" on failure / no text.
        """
        import fitz

        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        kwargs = {"matrix": mat, "alpha": False}
        if clip is not None:
            kwargs["clip"] = clip
        pix = page.get_pixmap(**kwargs)
        image_bytes = pix.tobytes("png")
        return self.ocr_image(image_bytes, feature_type)

    # ------------------------------------------------------------------
    # OCR Backends
    # ------------------------------------------------------------------

    def _ocr_via_api_key(self, image_bytes: bytes, feature_type: str) -> str:
        """OCR using REST API with API key."""
        try:
            b64_image = base64.b64encode(image_bytes).decode("utf-8")
            payload = {
                "requests": [{
                    "image": {"content": b64_image},
                    "features": [{"type": feature_type}],
                }]
            }
            resp = requests.post(
                _VISION_REST_URL,
                params={"key": self._api_key},
                json=payload,
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()

            responses = data.get("responses", [])
            if not responses:
                return ""

            result = responses[0]
            if "error" in result:
                logger.warning(
                    "Vision API error: %s", result["error"].get("message", "")
                )
                return ""

            # DOCUMENT_TEXT_DETECTION returns fullTextAnnotation
            # TEXT_DETECTION returns textAnnotations
            if feature_type == "DOCUMENT_TEXT_DETECTION":
                fta = result.get("fullTextAnnotation", {})
                text = fta.get("text", "")
                if text:
                    return text.strip()

            # Fallback / TEXT_DETECTION: textAnnotations[0].description
            annotations = result.get("textAnnotations", [])
            if annotations:
                return annotations[0].get("description", "").strip()
            return ""

        except Exception as exc:
            logger.warning("Vision OCR (API key) failed: %s.", exc)
            return ""

    def _ocr_via_client(self, image_bytes: bytes, feature_type: str) -> str:
        """OCR using google-cloud-vision client library."""
        try:
            from google.cloud import vision as gv
            image = gv.Image(content=image_bytes)

            if feature_type == "DOCUMENT_TEXT_DETECTION":
                response = self._vision_client.document_text_detection(image=image)
            else:
                response = self._vision_client.text_detection(image=image)

            if response.error.message:
                logger.warning("Vision API error: %s", response.error.message)
                return ""

            # DOCUMENT_TEXT_DETECTION: full_text_annotation.text
            if feature_type == "DOCUMENT_TEXT_DETECTION":
                fta = response.full_text_annotation
                if fta and fta.text:
                    return fta.text.strip()

            # TEXT_DETECTION: text_annotations[0].description
            texts = response.text_annotations
            if texts:
                return texts[0].description.strip()
            return ""

        except Exception as exc:
            logger.warning("Vision OCR (client) failed: %s.", exc)
            return ""
