from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

# Default render resolution for layout detection.
# 150 DPI balances Surya accuracy against memory cost.
# Do NOT change this without re-validating coordinate consistency in Phase 3.
DEFAULT_RENDER_DPI: int = 150


class PageRenderer:
    """
    Renders PDF pages to PIL Images for layout detection.

    Uses pdf2image (poppler backend). Renders at a fixed DPI so that all
    downstream pixel-space bounding boxes are consistent within a document.

    Phase 1 extracted text in PDF point space (1 point = 1/72 inch).
    Phase 2 renders at 150 DPI.
    The CoordinateMapper in Phase 3 will bridge these two spaces using
    the scale factors: sx = render_width_px / pdf_page_width_pts
                        sy = render_height_px / pdf_page_height_pts
    """

    def __init__(self, dpi: int = DEFAULT_RENDER_DPI):
        if dpi <= 0:
            raise ValueError(f"DPI must be positive, got {dpi}")
        self.dpi = dpi
        self._verify_poppler()

    @staticmethod
    def _verify_poppler() -> None:
        """
        Verify that pdf2image is importable. Provides a clear error message
        instead of an opaque ImportError deep inside the pipeline.
        """
        try:
            import pdf2image  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "pdf2image is required for Phase 2 rendering. "
                "Install it with: pip install pdf2image\n"
                "Also ensure poppler is installed on your system:\n"
                "  Windows: https://github.com/oschwartz10612/poppler-windows/releases\n"
                "  Linux:   sudo apt-get install poppler-utils\n"
                "  macOS:   brew install poppler"
            ) from exc

    def render_page(self, pdf_path: str, page_number: int) -> Image.Image:
        """
        Render a single 1-indexed PDF page to a PIL Image.

        Args:
            pdf_path: Absolute or relative path to the PDF file.
            page_number: 1-indexed page number.

        Returns:
            PIL Image in RGB mode at self.dpi resolution.

        Raises:
            FileNotFoundError: If the PDF does not exist.
            ValueError: If the page number is out of range or rendering fails.
        """
        from pdf2image import convert_from_path
        from pdf2image.exceptions import PDFPageCountError, PDFSyntaxError

        if not Path(pdf_path).exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        try:
            images = convert_from_path(
                pdf_path,
                dpi=self.dpi,
                first_page=page_number,
                last_page=page_number,
                fmt="RGB",
            )
        except PDFPageCountError as exc:
            raise ValueError(
                f"Page {page_number} is out of range for '{pdf_path}'."
            ) from exc
        except PDFSyntaxError as exc:
            raise ValueError(
                f"PDF syntax error in '{pdf_path}': {exc}"
            ) from exc
        except Exception as exc:
            raise ValueError(
                f"Rendering failed for page {page_number} of '{pdf_path}': {exc}"
            ) from exc

        if not images:
            raise ValueError(
                f"No image was produced for page {page_number} of '{pdf_path}'. "
                "The page may be blank or Poppler may be missing."
            )

        img = images[0]
        if img.mode != "RGB":
            img = img.convert("RGB")

        logger.debug(
            "Rendered page %d of '%s' at %d DPI → %dx%d px",
            page_number, pdf_path, self.dpi, img.width, img.height,
        )
        return img

    def render_all_pages(self, pdf_path: str) -> List[Tuple[int, Image.Image]]:
        """
        Render every page of a PDF.

        Returns:
            List of (1-indexed page_number, PIL Image) tuples, in order.
        """
        from pdf2image import convert_from_path, pdfinfo_from_path

        if not Path(pdf_path).exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        try:
            info = pdfinfo_from_path(pdf_path)
            total_pages = info.get("Pages", 0)
            if total_pages == 0:
                raise ValueError(f"Could not determine page count for '{pdf_path}'.")
        except Exception as exc:
            raise ValueError(
                f"Could not read PDF metadata for '{pdf_path}': {exc}"
            ) from exc

        results: List[Tuple[int, Image.Image]] = []
        for page_num in range(1, total_pages + 1):
            img = self.render_page(pdf_path, page_num)
            results.append((page_num, img))

        return results
