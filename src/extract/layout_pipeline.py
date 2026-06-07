from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from PIL import Image

from src.schemas.layout import (
    DocumentLayout,
    PageLayout,
    SemanticBlock,
    DetectionSource,
    BlockType,
)
from src.schemas.core import BoundingBox
from src.ingest.renderer import PageRenderer, DEFAULT_RENDER_DPI
from src.extract.layout_detector import SuryaLayoutDetector

logger = logging.getLogger(__name__)

# If a page produces 0 detected blocks, we emit a single fallback block
# covering the entire page, typed as TEXT, confidence 0.0, needs_review True.
# This ensures Phase 3 always has something to map text into, and makes the
# failure visible rather than silently dropping the page.
_FALLBACK_BLOCK_CONFIDENCE: float = 0.0


def _make_fallback_block(page_number: int, width_px: int, height_px: int) -> SemanticBlock:
    """
    Produce a whole-page fallback block when layout detection returns nothing.
    This is a safe sentinel — it will always be flagged needs_review.
    """
    return SemanticBlock(
        block_id=f"p{page_number}_b0000",
        block_type=BlockType.TEXT,
        bbox=BoundingBox(x0=0.0, y0=0.0, x1=float(width_px), y1=float(height_px)),
        page_number=page_number,
        confidence=_FALLBACK_BLOCK_CONFIDENCE,
        detection_source=DetectionSource.FALLBACK,
        needs_review=True,
        review_reason="Layout detector returned 0 blocks; whole-page fallback applied.",
        raw_label=None,
    )


class LayoutPipeline:
    """
    Phase 2 orchestrator.

    Accepts a PDF path, renders each page, runs layout detection, and assembles
    the DocumentLayout output. This is the single public entry point for Phase 2.

    It does NOT:
    - Modify Phase 1 schemas or outputs.
    - Perform OCR on any region.
    - Attempt reading-order reconstruction.
    - Map digital text spans into blocks.
    """

    def __init__(self, dpi: int = DEFAULT_RENDER_DPI) -> None:
        self.dpi = dpi
        self._renderer = PageRenderer(dpi=dpi)
        self._detector = SuryaLayoutDetector()

    def run(self, pdf_path: str) -> DocumentLayout:
        """
        Run the full Phase 2 pipeline on a PDF file.

        Args:
            pdf_path: Path to the PDF file (validated by Phase 1 before this is called).

        Returns:
            DocumentLayout with one PageLayout per page.
        """
        pdf_path_obj = Path(pdf_path)
        if not pdf_path_obj.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info("Phase 2: Starting layout detection for '%s'", pdf_path_obj.name)

        rendered_pages = self._renderer.render_all_pages(pdf_path)
        page_layouts: List[PageLayout] = []

        for page_number, image in rendered_pages:
            page_layout = self._process_page(page_number, image)
            page_layouts.append(page_layout)

        document_layout = DocumentLayout(
            filename=str(pdf_path_obj.name),
            total_pages=len(page_layouts),
            render_dpi=self.dpi,
            pages=page_layouts,
        )

        total_blocks = sum(len(p.blocks) for p in page_layouts)
        flagged_blocks = sum(
            sum(1 for b in p.blocks if b.needs_review) for p in page_layouts
        )
        flagged_pages = sum(1 for p in page_layouts if p.page_needs_review)

        logger.info(
            "Phase 2 complete: %d pages, %d blocks, %d flagged blocks, %d flagged pages.",
            len(page_layouts), total_blocks, flagged_blocks, flagged_pages,
        )

        return document_layout

    def _process_page(self, page_number: int, image: Image.Image) -> PageLayout:
        """
        Detect layout blocks on a single rendered page image.

        Applies:
        1. Surya detection.
        2. Fallback if 0 blocks returned.
        3. Page-level review flag if all blocks are UNKNOWN or confidence is universally low.
        """
        width_px, height_px = image.size

        logger.info("Processing page %d (%dx%d px)…", page_number, width_px, height_px)

        try:
            blocks = self._detector.detect(image, page_number)
        except RuntimeError as exc:
            # Detection failure on a specific page must not abort the whole document.
            # Degrade to a flagged fallback block and continue.
            logger.error(
                "Detection failed on page %d: %s — using fallback.", page_number, exc
            )
            blocks = [_make_fallback_block(page_number, width_px, height_px)]

        # Apply whole-page fallback if no blocks were returned
        if not blocks:
            logger.warning(
                "Page %d returned 0 blocks — applying whole-page fallback.", page_number
            )
            blocks = [_make_fallback_block(page_number, width_px, height_px)]

        # Determine page-level review status
        page_needs_review, page_review_reason = self._assess_page_health(blocks)

        return PageLayout(
            page_number=page_number,
            blocks=blocks,
            render_width_px=width_px,
            render_height_px=height_px,
            render_dpi=self.dpi,
            page_needs_review=page_needs_review,
            page_review_reason=page_review_reason,
        )

    @staticmethod
    def _assess_page_health(blocks: List[SemanticBlock]) -> tuple[bool, Optional[str]]:
        """
        Determine whether the page as a whole needs review based on its blocks.

        Rules:
        - If all blocks are UNKNOWN → needs_review.
        - If the only block is a FALLBACK → needs_review (already set, surfaced here too).
        - If more than 50% of blocks are flagged → needs_review.
        - Otherwise → clean.
        """
        if not blocks:
            return True, "No blocks on page."

        if all(b.block_type == BlockType.UNKNOWN for b in blocks):
            return True, "All detected blocks have UNKNOWN type."

        if len(blocks) == 1 and blocks[0].detection_source == DetectionSource.FALLBACK:
            return True, blocks[0].review_reason

        flagged_ratio = sum(1 for b in blocks if b.needs_review) / len(blocks)
        if flagged_ratio > 0.5:
            return (
                True,
                f"{flagged_ratio:.0%} of blocks on this page are flagged for review.",
            )

        return False, None
