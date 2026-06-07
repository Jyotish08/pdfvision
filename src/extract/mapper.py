from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from src.schemas.core import BoundingBox, TextSpan, DigitalExtractionResult
from src.schemas.layout import PageLayout, DocumentLayout, SemanticBlock
from src.schemas.mapping import MappedBlock, MappedDocument, MappedPage
from src.geometry.mapper import CoordinateMapper

logger = logging.getLogger(__name__)


# ─── Geometry helpers (pure functions, no I/O) ────────────────────────────────


def _centroid(bbox: BoundingBox) -> Tuple[float, float]:
    """Return the (cx, cy) centroid of a BoundingBox."""
    return (bbox.x0 + bbox.x1) / 2.0, (bbox.y0 + bbox.y1) / 2.0


def _contains_point(bbox: BoundingBox, cx: float, cy: float) -> bool:
    """
    Return True if (cx, cy) falls strictly inside or on the boundary of bbox.
    Boundary membership is intentional: a centroid sitting exactly on an edge
    is assigned to that block rather than becoming an orphan.
    """
    return bbox.x0 <= cx <= bbox.x1 and bbox.y0 <= cy <= bbox.y1


def _intersection_area(a: BoundingBox, b: BoundingBox) -> float:
    """
    Return the area of intersection between two bounding boxes.
    Returns 0.0 if the boxes do not overlap.
    """
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)

    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _span_area(bbox: BoundingBox) -> float:
    """Return the pixel area of a bounding box. Returns 0.0 for degenerate boxes."""
    return max(0.0, (bbox.x1 - bbox.x0) * (bbox.y1 - bbox.y0))


# ─── Per-page mapping logic ───────────────────────────────────────────────────


def _map_single_page(
    digital_page: DigitalExtractionResult,
    layout_page: PageLayout,
) -> MappedPage:
    """
    Core Phase 3 logic for a single page.

    Steps:
    1. Build a CoordinateMapper from PDF-point space → pixel space for this page.
    2. Translate every TextSpan bbox from PDF points to pixels.
    3. For each translated span, compute its centroid.
    4. Find which SemanticBlock(s) contain that centroid.
       a. Exactly one block → assign.
       b. Multiple blocks → use intersection-area tie-breaker.
       c. No block → orphan.
    5. Sort spans inside each block by (y0, x0) in pixel space.
    6. Concatenate span texts to produce extracted_text.
    7. Assess page-level review status (additive: inherit Phase 2 flag).
    8. Return MappedPage.

    This function is pure in the sense that it never modifies Phase 1 or
    Phase 2 data structures. It only constructs new MappedBlock objects.
    """

    # ── Step 1: Build per-page CoordinateMapper ───────────────────────────────
    # PDF point dimensions come from Phase 1 DigitalExtractionResult.
    # Pixel dimensions come from Phase 2 PageLayout render metadata.
    mapper = CoordinateMapper(
        source_width=digital_page.page_width,
        source_height=digital_page.page_height,
        target_width=float(layout_page.render_width_px),
        target_height=float(layout_page.render_height_px),
    )

    # ── Step 2: Promote all Phase 2 blocks to MappedBlock ─────────────────────
    # This creates mutable containers for Phase 3 additions while preserving
    # every Phase 2 field unchanged.
    mapped_blocks: List[MappedBlock] = [
        MappedBlock.from_semantic_block(b) for b in layout_page.blocks
    ]

    # ── Step 3: Assign each span to the correct block ─────────────────────────
    # Intermediate accumulator: block_id → list of (pixel_bbox, span)
    assignments: Dict[str, List[Tuple[BoundingBox, TextSpan]]] = {
        b.block_id: [] for b in mapped_blocks
    }
    orphan_spans: List[TextSpan] = []

    for span in digital_page.spans:
        # Translate span bbox from PDF points to pixel space
        px_bbox = mapper.map_bbox(span.bbox)
        cx, cy = _centroid(px_bbox)

        # Collect all blocks whose bbox contains this centroid
        containing: List[MappedBlock] = [
            b for b in mapped_blocks if _contains_point(b.bbox, cx, cy)
        ]

        if len(containing) == 0:
            # No block contains this centroid → orphan
            orphan_spans.append(span)
            logger.debug(
                "Page %d: orphan span '%s' at centroid (%.1f, %.1f)",
                digital_page.page_number, span.text[:20], cx, cy,
            )

        elif len(containing) == 1:
            # Unambiguous assignment
            assignments[containing[0].block_id].append((px_bbox, span))

        else:
            # Ambiguous: centroid falls inside multiple overlapping blocks.
            # Use the block with the greatest intersection area between
            # the span's pixel bbox and the block's bbox.
            best_block = max(
                containing,
                key=lambda b: _intersection_area(b.bbox, px_bbox),
            )
            assignments[best_block.block_id].append((px_bbox, span))

            # Record a warning on the winning block so Phase 8 can surface it.
            warning = (
                f"Span '{span.text[:30]}' was ambiguously contained by "
                f"{len(containing)} blocks; assigned to '{best_block.block_id}' "
                f"by intersection-area tie-breaker."
            )
            # Append warning after we build MappedBlocks below
            # (we'll resolve this by attaching warnings during finalization)
            for b in mapped_blocks:
                if b.block_id == best_block.block_id:
                    b.mapping_warnings.append(warning)
                    if not b.needs_review:
                        b.needs_review = True
                        b.review_reason = (
                            (b.review_reason or "") +
                            " [Phase3: ambiguous span assignment]"
                        ).strip()
                    break

            logger.debug(
                "Page %d: ambiguous span '%s' → assigned to '%s' (intersection-area).",
                digital_page.page_number, span.text[:20], best_block.block_id,
            )

    # ── Step 4: Finalize each block ───────────────────────────────────────────
    for block in mapped_blocks:
        span_pairs = assignments[block.block_id]  # List of (px_bbox, TextSpan)

        if not span_pairs:
            # Empty block: preserved for Phase 4 OCR fallback.
            # extracted_text remains None. No warning — this is expected behavior.
            continue

        # Sort by visual order: ascending y0 (top), then x0 (left) as tie-breaker.
        # Sorting is on the PIXEL bbox so the order reflects visual position.
        span_pairs.sort(key=lambda pair: (pair[0].y0, pair[0].x0))

        block.text_spans = [pair[1] for pair in span_pairs]
        block.extracted_text = " ".join(s.text for s in block.text_spans)

    # ── Step 5: Build the page review flag (additive) ─────────────────────────
    has_orphans = len(orphan_spans) > 0
    has_ambiguous_blocks = any(b.mapping_warnings for b in mapped_blocks)

    # Start from Phase 2's determination; never clear it.
    page_needs_review = layout_page.page_needs_review
    review_reasons: List[str] = []

    if layout_page.page_review_reason:
        review_reasons.append(layout_page.page_review_reason)
    if has_orphans:
        review_reasons.append(
            f"Phase 3: {len(orphan_spans)} orphan span(s) could not be assigned to any block."
        )
        page_needs_review = True
    if has_ambiguous_blocks:
        review_reasons.append("Phase 3: ambiguous span assignment(s) detected.")
        page_needs_review = True

    page_review_reason: Optional[str] = (
        " | ".join(review_reasons) if review_reasons else None
    )

    logger.info(
        "Page %d mapped: %d blocks, %d orphan spans, needs_review=%s.",
        digital_page.page_number,
        len(mapped_blocks),
        len(orphan_spans),
        page_needs_review,
    )

    return MappedPage(
        page_number=digital_page.page_number,
        blocks=mapped_blocks,
        orphan_spans=orphan_spans,
        render_width_px=layout_page.render_width_px,
        render_height_px=layout_page.render_height_px,
        render_dpi=layout_page.render_dpi,
        page_needs_review=page_needs_review,
        page_review_reason=page_review_reason,
    )


# ─── Public API ───────────────────────────────────────────────────────────────


class TextToLayoutMapper:
    """
    Phase 3: Maps Phase 1 digital text spans into Phase 2 semantic layout blocks.

    This class is the public entry point for Phase 3. It accepts the two
    authoritative Phase outputs and produces MappedDocument.

    It does NOT:
    - Perform OCR on empty blocks (Phase 4 responsibility).
    - Reconstruct global reading order (Phase 5 responsibility).
    - Parse table cell structure (Phase 6 responsibility).
    - Modify Phase 1 or Phase 2 data in-place.
    - Drop any block or span silently.

    Page alignment is enforced: both inputs must have the same page count and
    matching page numbers. A mismatch raises ValueError immediately.
    """

    def map(
        self,
        digital_doc: "DocumentExtractionResult",  # noqa: F821 (import at top)
        document_layout: DocumentLayout,
    ) -> MappedDocument:
        """
        Run Phase 3 mapping for an entire document.

        Args:
            digital_doc: Phase 1 output (DocumentExtractionResult).
            document_layout: Phase 2 output (DocumentLayout).

        Returns:
            MappedDocument with one MappedPage per page.

        Raises:
            ValueError: If page counts mismatch or a page number is missing.
        """
        self._validate_alignment(digital_doc, document_layout)

        # Build lookup from page_number → Phase 2 PageLayout
        layout_by_page: Dict[int, PageLayout] = {
            p.page_number: p for p in document_layout.pages
        }

        mapped_pages: List[MappedPage] = []
        for digital_page in digital_doc.pages:
            page_num = digital_page.page_number
            layout_page = layout_by_page[page_num]
            mapped_page = _map_single_page(digital_page, layout_page)
            mapped_pages.append(mapped_page)

        total_orphans = sum(len(p.orphan_spans) for p in mapped_pages)
        flagged_pages = sum(1 for p in mapped_pages if p.page_needs_review)

        logger.info(
            "Phase 3 complete: %d pages mapped, %d total orphan spans, %d pages flagged.",
            len(mapped_pages), total_orphans, flagged_pages,
        )

        return MappedDocument(
            filename=document_layout.filename,
            total_pages=len(mapped_pages),
            render_dpi=document_layout.render_dpi,
            pages=mapped_pages,
        )

    @staticmethod
    def _validate_alignment(
        digital_doc: "DocumentExtractionResult",  # noqa: F821
        document_layout: DocumentLayout,
    ) -> None:
        """
        Ensure Phase 1 and Phase 2 outputs cover the same set of pages.
        Mismatches are a hard error — mapping across misaligned inputs produces
        meaningless results.
        """
        p1_pages = {p.page_number for p in digital_doc.pages}
        p2_pages = {p.page_number for p in document_layout.pages}

        if p1_pages != p2_pages:
            only_in_p1 = p1_pages - p2_pages
            only_in_p2 = p2_pages - p1_pages
            parts = []
            if only_in_p1:
                parts.append(f"pages only in Phase 1: {sorted(only_in_p1)}")
            if only_in_p2:
                parts.append(f"pages only in Phase 2: {sorted(only_in_p2)}")
            raise ValueError(
                "Phase 1 and Phase 2 page sets do not match. " + "; ".join(parts)
            )
