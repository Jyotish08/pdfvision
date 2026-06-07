"""
tests/test_mapping.py

Phase 3 unit tests.

These tests are pure-Python with no external ML or rendering dependencies.
They construct exact geometric fixtures and verify deterministic assignment.

Coverage:
  1. Perfect single-block containment
  2. Boundary centroid (on the exact edge of a block)
  3. Overlap tie-breaker (centroid in two overlapping blocks)
  4. Orphan span (centroid outside every block)
  5. Multi-span block text ordering (y0 then x0)
  6. extracted_text concatenation
  7. Empty block preservation
  8. page_needs_review flag: inherited from Phase 2
  9. page_needs_review flag: triggered by orphans
 10. page_needs_review flag: triggered by ambiguous assignment
 11. Zero span duplication across blocks
 12. Deterministic output across repeated runs
 13. Page count mismatch raises ValueError
 14. Page number mismatch raises ValueError
"""
from __future__ import annotations

import copy
from typing import List

import pytest

from src.schemas.core import BoundingBox, TextSpan, DigitalExtractionResult, DocumentExtractionResult
from src.schemas.layout import BlockType, DetectionSource, PageLayout, SemanticBlock, DocumentLayout
from src.schemas.mapping import MappedBlock, MappedPage
from src.extract.mapper import (
    TextToLayoutMapper,
    _centroid,
    _contains_point,
    _intersection_area,
    _map_single_page,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────


def make_bbox(x0: float, y0: float, x1: float, y1: float) -> BoundingBox:
    return BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


def make_span(text: str, x0: float, y0: float, x1: float, y1: float, page: int = 1) -> TextSpan:
    return TextSpan(text=text, bbox=make_bbox(x0, y0, x1, y1), page_number=page)


def make_block(
    block_id: str,
    btype: BlockType,
    x0: float, y0: float, x1: float, y1: float,
    page: int = 1,
    confidence: float = 0.95,
    needs_review: bool = False,
    review_reason: str = None,
) -> SemanticBlock:
    return SemanticBlock(
        block_id=block_id,
        block_type=btype,
        bbox=make_bbox(x0, y0, x1, y1),
        page_number=page,
        confidence=confidence,
        detection_source=DetectionSource.SURYA,
        needs_review=needs_review,
        review_reason=review_reason,
    )


def make_digital_page(
    spans: List[TextSpan],
    page_number: int = 1,
    # Simulate a PDF page of 612×792 pts (standard US Letter)
    page_width: float = 612.0,
    page_height: float = 792.0,
) -> DigitalExtractionResult:
    return DigitalExtractionResult(
        page_number=page_number,
        spans=spans,
        page_width=page_width,
        page_height=page_height,
    )


def make_layout_page(
    blocks: List[SemanticBlock],
    page_number: int = 1,
    # Pixel space: 612 pts × (150/72) = 1275 px; 792 pts × (150/72) = 1650 px
    render_width_px: int = 1275,
    render_height_px: int = 1650,
    render_dpi: int = 150,
    page_needs_review: bool = False,
    page_review_reason: str = None,
) -> PageLayout:
    return PageLayout(
        page_number=page_number,
        blocks=blocks,
        render_width_px=render_width_px,
        render_height_px=render_height_px,
        render_dpi=render_dpi,
        page_needs_review=page_needs_review,
        page_review_reason=page_review_reason,
    )


# The CoordinateMapper scale factors for the default fixtures above:
#   sx = 1275 / 612 ≈ 2.0833...
#   sy = 1650 / 792 ≈ 2.0833...
# So a span at PDF-point (100, 100, 200, 120) maps to roughly (208, 208, 417, 250) px.
SX = 1275.0 / 612.0
SY = 1650.0 / 792.0


def px(pdf_coord: float, axis: str) -> float:
    """Convert a single PDF-point coordinate to pixel space."""
    return pdf_coord * (SX if axis == "x" else SY)


# ─── Geometry helper unit tests ───────────────────────────────────────────────


class TestCentroid:
    def test_center(self):
        cx, cy = _centroid(make_bbox(0, 0, 100, 200))
        assert cx == 50.0
        assert cy == 100.0

    def test_non_square(self):
        cx, cy = _centroid(make_bbox(10, 20, 30, 40))
        assert cx == 20.0
        assert cy == 30.0


class TestContainsPoint:
    def test_inside(self):
        assert _contains_point(make_bbox(0, 0, 100, 100), 50, 50)

    def test_on_left_edge(self):
        assert _contains_point(make_bbox(0, 0, 100, 100), 0, 50)

    def test_on_right_edge(self):
        assert _contains_point(make_bbox(0, 0, 100, 100), 100, 50)

    def test_on_top_edge(self):
        assert _contains_point(make_bbox(0, 0, 100, 100), 50, 0)

    def test_on_corner(self):
        assert _contains_point(make_bbox(0, 0, 100, 100), 0, 0)

    def test_outside_right(self):
        assert not _contains_point(make_bbox(0, 0, 100, 100), 101, 50)

    def test_outside_below(self):
        assert not _contains_point(make_bbox(0, 0, 100, 100), 50, 101)


class TestIntersectionArea:
    def test_full_overlap(self):
        a = make_bbox(0, 0, 100, 100)
        b = make_bbox(0, 0, 100, 100)
        assert _intersection_area(a, b) == 10000.0

    def test_partial_overlap(self):
        a = make_bbox(0, 0, 100, 100)
        b = make_bbox(50, 50, 150, 150)
        assert _intersection_area(a, b) == 2500.0

    def test_no_overlap(self):
        a = make_bbox(0, 0, 50, 50)
        b = make_bbox(60, 60, 100, 100)
        assert _intersection_area(a, b) == 0.0

    def test_touching_edge_no_overlap(self):
        # Touching at x1==x0 boundary → zero area
        a = make_bbox(0, 0, 50, 50)
        b = make_bbox(50, 0, 100, 50)
        assert _intersection_area(a, b) == 0.0


# ─── Mapping tests ────────────────────────────────────────────────────────────


class TestPerfectContainment:
    """Span centroid falls clearly inside exactly one block."""

    def test_single_span_assigned_to_block(self):
        # Span at PDF pts (100, 100, 200, 120).
        # Centroid PDF: (150, 110) → pixel: (~312, ~229)
        span = make_span("Hello", 100, 100, 200, 120)

        # Block in pixel space that contains the mapped centroid
        block = make_block("p1_b0000", BlockType.TEXT,
                           x0=200, y0=150, x1=500, y1=400)

        digital = make_digital_page([span])
        layout = make_layout_page([block])

        result = _map_single_page(digital, layout)

        assert len(result.blocks) == 1
        assert len(result.blocks[0].text_spans) == 1
        assert result.blocks[0].text_spans[0].text == "Hello"
        assert result.blocks[0].extracted_text == "Hello"
        assert result.orphan_spans == []

    def test_phase2_fields_preserved_exactly(self):
        span = make_span("Word", 100, 100, 200, 120)
        block = make_block("p1_b0000", BlockType.TITLE,
                           x0=200, y0=150, x1=500, y1=400,
                           confidence=0.87,
                           needs_review=True,
                           review_reason="Low confidence")

        digital = make_digital_page([span])
        layout = make_layout_page([block])

        result = _map_single_page(digital, layout)
        mb = result.blocks[0]

        # Every Phase 2 field must survive Phase 3 untouched
        assert mb.block_id == "p1_b0000"
        assert mb.block_type == BlockType.TITLE
        assert mb.confidence == 0.87
        assert mb.needs_review is True
        assert mb.review_reason == "Low confidence"
        assert mb.detection_source == DetectionSource.SURYA


class TestBoundaryCentroid:
    """Span centroid sits exactly on a block boundary."""

    def test_centroid_on_left_edge_is_assigned(self):
        # Span designed so its centroid maps to exactly x=200px (left edge of block)
        # Need: (x0_pdf + x1_pdf) / 2 * SX = 200 → midpoint_pdf = 200 / SX ≈ 96.0
        mid_pdf = 200.0 / SX  # ~96.0 pts
        span = make_span("Edge", mid_pdf - 10, 100, mid_pdf + 10, 120)
        block = make_block("p1_b0000", BlockType.TEXT,
                           x0=200.0, y0=0, x1=600, y1=400)

        digital = make_digital_page([span])
        layout = make_layout_page([block])
        result = _map_single_page(digital, layout)

        assert result.blocks[0].text_spans[0].text == "Edge"
        assert result.orphan_spans == []


class TestOrphanSpan:
    """Span centroid falls outside all blocks → orphan."""

    def test_span_outside_all_blocks_becomes_orphan(self):
        # Span at far right of page in PDF pts; block is on the left
        span = make_span("Orphan", 500, 100, 600, 120)  # maps to ~px 1041-1250

        # Block covers only left portion in pixel space
        block = make_block("p1_b0000", BlockType.TEXT,
                           x0=0, y0=0, x1=400, y1=600)

        digital = make_digital_page([span])
        layout = make_layout_page([block])
        result = _map_single_page(digital, layout)

        assert len(result.orphan_spans) == 1
        assert result.orphan_spans[0].text == "Orphan"
        assert len(result.blocks[0].text_spans) == 0
        assert result.blocks[0].extracted_text is None

    def test_orphan_triggers_page_review(self):
        span = make_span("Orphan", 500, 100, 600, 120)
        block = make_block("p1_b0000", BlockType.TEXT, 0, 0, 400, 600)
        digital = make_digital_page([span])
        layout = make_layout_page([block])
        result = _map_single_page(digital, layout)

        assert result.page_needs_review is True
        assert result.page_review_reason is not None


class TestOverlapTieBreaker:
    """Centroid inside multiple overlapping blocks → intersection-area wins."""

    def test_larger_overlap_wins(self):
        # Span centroid at pixel (300, 200).
        # Block A covers (0, 0, 350, 400) — centroid is 50px from right edge of A.
        # Block B covers (280, 0, 700, 400) — centroid is 20px from left edge of B.
        # Span centroid is inside both.
        # Intersection of span_bbox with A is larger (wider overlap).
        # Span bbox in pixel: map PDF (120, 90, 170, 110) → px ~(250, 188, 354, 229)
        # centroid px ~ (302, 208)  → inside both A and B
        # intersection of span_bbox (~250..354 wide) with A (0..350) = 250..350 = 100px wide
        # intersection of span_bbox (~250..354 wide) with B (280..700) = 280..354 = 74px wide
        # → Block A should win

        span = make_span("Overlap", 120, 90, 170, 110)
        block_a = make_block("p1_b0000", BlockType.TEXT, 0, 0, 350, 400)
        block_b = make_block("p1_b0001", BlockType.TEXT, 280, 0, 700, 400)

        digital = make_digital_page([span])
        layout = make_layout_page([block_a, block_b])
        result = _map_single_page(digital, layout)

        # Find which block got the span
        block_with_span = [b for b in result.blocks if b.text_spans]
        assert len(block_with_span) == 1
        assert block_with_span[0].block_id == "p1_b0000"

    def test_tie_breaker_marks_ambiguous_warning(self):
        span = make_span("Conflict", 120, 90, 170, 110)
        block_a = make_block("p1_b0000", BlockType.TEXT, 0, 0, 350, 400)
        block_b = make_block("p1_b0001", BlockType.TEXT, 280, 0, 700, 400)

        digital = make_digital_page([span])
        layout = make_layout_page([block_a, block_b])
        result = _map_single_page(digital, layout)

        # The winning block must have a mapping_warning
        winning = [b for b in result.blocks if b.text_spans][0]
        assert len(winning.mapping_warnings) == 1
        assert "tie-breaker" in winning.mapping_warnings[0].lower()
        assert winning.needs_review is True


class TestMultiSpanOrdering:
    """Multiple spans assigned to one block must be sorted y0 then x0."""

    def test_top_to_bottom_left_to_right_ordering(self):
        # Three spans at different vertical positions in PDF pts.
        # All will map inside one large block in pixel space.
        # PDF heights → pixels:  row 300 → py ≈ 625; row 200 → py ≈ 417; row 100 → py ≈ 208
        span_bottom = make_span("C", 100, 300, 200, 320)  # lowest in PDF pts = highest y in px
        span_middle = make_span("B", 100, 200, 200, 220)
        span_top    = make_span("A", 100, 100, 200, 120)  # highest in PDF pts = smallest y in px

        # pdfplumber top-down: y0=top means SMALLER y values are HIGHER on page
        # mapping preserves this: smaller PDF y → smaller pixel y (higher on page)
        # visual sort: ascending y0 → A first, then B, then C

        block = make_block("p1_b0000", BlockType.TEXT, 0, 0, 1275, 1650)
        digital = make_digital_page([span_bottom, span_middle, span_top])
        layout = make_layout_page([block])
        result = _map_single_page(digital, layout)

        texts = [s.text for s in result.blocks[0].text_spans]
        assert texts == ["A", "B", "C"]

    def test_same_row_left_to_right_ordering(self):
        # Two spans on the same row, left before right
        span_right = make_span("Right", 300, 100, 400, 120)
        span_left  = make_span("Left",  100, 100, 200, 120)

        block = make_block("p1_b0000", BlockType.TEXT, 0, 0, 1275, 1650)
        digital = make_digital_page([span_right, span_left])
        layout = make_layout_page([block])
        result = _map_single_page(digital, layout)

        texts = [s.text for s in result.blocks[0].text_spans]
        assert texts == ["Left", "Right"]

    def test_extracted_text_matches_ordered_spans(self):
        span_a = make_span("Hello", 100, 100, 200, 120)
        span_b = make_span("World", 100, 200, 200, 220)

        block = make_block("p1_b0000", BlockType.TEXT, 0, 0, 1275, 1650)
        digital = make_digital_page([span_a, span_b])
        layout = make_layout_page([block])
        result = _map_single_page(digital, layout)

        assert result.blocks[0].extracted_text == "Hello World"


class TestEmptyBlockPreservation:
    """Blocks with no assigned spans must be preserved for Phase 4."""

    def test_empty_block_preserved_with_none_text(self):
        # Span is in block A; block B is empty
        span = make_span("Text", 50, 50, 150, 70)
        block_a = make_block("p1_b0000", BlockType.TEXT, 0, 0, 600, 400)
        block_b = make_block("p1_b0001", BlockType.TABLE, 700, 0, 1275, 400)

        digital = make_digital_page([span])
        layout = make_layout_page([block_a, block_b])
        result = _map_single_page(digital, layout)

        empty_blocks = [b for b in result.blocks if not b.text_spans]
        assert len(empty_blocks) == 1
        assert empty_blocks[0].block_id == "p1_b0001"
        assert empty_blocks[0].extracted_text is None

    def test_empty_block_total_count_unchanged(self):
        span = make_span("Text", 50, 50, 150, 70)
        block_a = make_block("p1_b0000", BlockType.TEXT, 0, 0, 600, 400)
        block_b = make_block("p1_b0001", BlockType.TABLE, 700, 0, 1275, 400)
        block_c = make_block("p1_b0002", BlockType.FIGURE, 700, 500, 1275, 1000)

        digital = make_digital_page([span])
        layout = make_layout_page([block_a, block_b, block_c])
        result = _map_single_page(digital, layout)

        # All 3 blocks must be present
        assert len(result.blocks) == 3


class TestPageReviewFlags:
    """page_needs_review inherits from Phase 2 and is extended by Phase 3."""

    def test_phase2_review_flag_inherited(self):
        span = make_span("Word", 50, 50, 150, 70)
        block = make_block("p1_b0000", BlockType.TEXT, 0, 0, 1275, 1650)
        digital = make_digital_page([span])
        # Phase 2 already flagged this page
        layout = make_layout_page([block],
                                  page_needs_review=True,
                                  page_review_reason="Phase 2 reason")
        result = _map_single_page(digital, layout)

        assert result.page_needs_review is True
        assert "Phase 2 reason" in result.page_review_reason

    def test_clean_page_no_review(self):
        span = make_span("Clean", 50, 50, 150, 70)
        block = make_block("p1_b0000", BlockType.TEXT, 0, 0, 1275, 1650)
        digital = make_digital_page([span])
        layout = make_layout_page([block])
        result = _map_single_page(digital, layout)

        assert result.page_needs_review is False
        assert result.page_review_reason is None


class TestZeroDuplication:
    """Each span must appear in exactly one block (or orphan). Never duplicated."""

    def test_each_span_appears_exactly_once(self):
        spans = [
            make_span("A", 50, 50, 150, 70),
            make_span("B", 50, 200, 150, 220),
            make_span("C", 50, 400, 150, 420),
        ]
        block_top = make_block("p1_b0000", BlockType.TEXT, 0, 0, 700, 700)
        block_bot = make_block("p1_b0001", BlockType.TEXT, 0, 700, 700, 1650)

        digital = make_digital_page(spans)
        layout = make_layout_page([block_top, block_bot])
        result = _map_single_page(digital, layout)

        all_assigned = []
        for block in result.blocks:
            all_assigned.extend(block.text_spans)
        all_texts = [s.text for s in all_assigned] + [s.text for s in result.orphan_spans]

        # Must have exactly one entry per input span
        assert sorted(all_texts) == sorted(["A", "B", "C"])
        assert len(all_texts) == 3


class TestDeterminism:
    """The mapper must produce identical output on repeated runs (same input)."""

    def test_repeated_runs_identical(self):
        spans = [make_span(str(i), i * 10, 100, i * 10 + 8, 120) for i in range(10)]
        block = make_block("p1_b0000", BlockType.TEXT, 0, 0, 1275, 1650)

        digital = make_digital_page(spans)
        layout = make_layout_page([block])

        result_a = _map_single_page(digital, layout)
        result_b = _map_single_page(digital, layout)

        assert result_a.model_dump() == result_b.model_dump()


class TestDocumentLevelAlignment:
    """TextToLayoutMapper enforces page alignment between Phase 1 and Phase 2."""

    def _make_full_digital(self, page_numbers: List[int]) -> DocumentExtractionResult:
        pages = [
            DigitalExtractionResult(
                page_number=n,
                spans=[make_span("W", 50, 50, 150, 70, page=n)],
                page_width=612.0,
                page_height=792.0,
            )
            for n in page_numbers
        ]
        return DocumentExtractionResult(filename="test.pdf", pages=pages, total_pages=len(pages))

    def _make_full_layout(self, page_numbers: List[int]) -> DocumentLayout:
        pages = [
            make_layout_page(
                [make_block("p%d_b0000" % n, BlockType.TEXT, 0, 0, 1275, 1650, page=n)],
                page_number=n,
            )
            for n in page_numbers
        ]
        return DocumentLayout(filename="test.pdf", total_pages=len(pages), render_dpi=150, pages=pages)

    def test_matching_pages_succeeds(self):
        digital = self._make_full_digital([1, 2, 3])
        layout = self._make_full_layout([1, 2, 3])
        mapper = TextToLayoutMapper()
        result = mapper.map(digital, layout)
        assert result.total_pages == 3

    def test_page_count_mismatch_raises(self):
        digital = self._make_full_digital([1, 2])
        layout = self._make_full_layout([1, 2, 3])
        mapper = TextToLayoutMapper()
        with pytest.raises(ValueError, match="page sets do not match"):
            mapper.map(digital, layout)

    def test_page_number_mismatch_raises(self):
        digital = self._make_full_digital([1, 2])
        layout = self._make_full_layout([1, 3])  # page 3 instead of page 2
        mapper = TextToLayoutMapper()
        with pytest.raises(ValueError, match="page sets do not match"):
            mapper.map(digital, layout)
