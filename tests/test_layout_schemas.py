"""
Phase 2 tests: Layout Schema validation.

These tests are pure-Python and have no external dependencies.
They validate that the Pydantic models enforce correct invariants.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.schemas.core import BoundingBox
from src.schemas.layout import (
    BlockType,
    DetectionSource,
    DocumentLayout,
    PageLayout,
    SemanticBlock,
)


# ─── BoundingBox (reused from Phase 1) ────────────────────────────────────────

class TestBoundingBoxInvariants:
    def test_valid_bbox(self):
        bb = BoundingBox(x0=10, y0=20, x1=100, y1=200)
        assert bb.x0 == 10.0
        assert bb.y1 == 200.0

    def test_inverted_x_raises(self):
        with pytest.raises(ValidationError):
            BoundingBox(x0=100, y0=0, x1=50, y1=100)

    def test_inverted_y_raises(self):
        with pytest.raises(ValidationError):
            BoundingBox(x0=0, y0=200, x1=100, y1=50)

    def test_zero_width_allowed(self):
        # Degenerate but not invalid — a vertical line
        bb = BoundingBox(x0=50, y0=0, x1=50, y1=100)
        assert bb.x0 == bb.x1

    def test_zero_area_point_allowed(self):
        bb = BoundingBox(x0=50, y0=50, x1=50, y1=50)
        assert bb.x0 == bb.x1 == bb.y0 == bb.y1


# ─── BlockType ────────────────────────────────────────────────────────────────

class TestBlockType:
    def test_all_variants_accessible(self):
        assert BlockType.TEXT == "Text"
        assert BlockType.TITLE == "Title"
        assert BlockType.HEADER == "Header"
        assert BlockType.FOOTER == "Footer"
        assert BlockType.TABLE == "Table"
        assert BlockType.FIGURE == "Figure"
        assert BlockType.CAPTION == "Caption"
        assert BlockType.SIDEBAR == "Sidebar"
        assert BlockType.BACKGROUND == "Background"
        assert BlockType.UNKNOWN == "Unknown"

    def test_unknown_is_fallback_type(self):
        block = SemanticBlock(
            block_id="p1_b0000",
            block_type=BlockType.UNKNOWN,
            bbox=BoundingBox(x0=0, y0=0, x1=100, y1=100),
            page_number=1,
            confidence=0.5,
            needs_review=True,
        )
        assert block.block_type == BlockType.UNKNOWN
        assert block.needs_review is True


# ─── SemanticBlock ────────────────────────────────────────────────────────────

class TestSemanticBlock:
    def _make_block(self, **overrides) -> SemanticBlock:
        defaults = dict(
            block_id="p1_b0000",
            block_type=BlockType.TEXT,
            bbox=BoundingBox(x0=0, y0=0, x1=200, y1=50),
            page_number=1,
            confidence=0.9,
        )
        defaults.update(overrides)
        return SemanticBlock(**defaults)

    def test_valid_block(self):
        block = self._make_block()
        assert block.block_id == "p1_b0000"
        assert block.needs_review is False
        assert block.detection_source == DetectionSource.SURYA

    def test_confidence_above_1_raises(self):
        with pytest.raises(ValidationError):
            self._make_block(confidence=1.1)

    def test_confidence_below_0_raises(self):
        with pytest.raises(ValidationError):
            self._make_block(confidence=-0.1)

    def test_page_number_below_1_raises(self):
        with pytest.raises(ValidationError):
            self._make_block(page_number=0)

    def test_needs_review_propagated(self):
        block = self._make_block(needs_review=True, review_reason="Low confidence")
        assert block.needs_review is True
        assert block.review_reason == "Low confidence"

    def test_raw_label_preserved(self):
        block = self._make_block(raw_label="Section-header", block_type=BlockType.HEADER)
        assert block.raw_label == "Section-header"
        assert block.block_type == BlockType.HEADER

    def test_fallback_source(self):
        block = self._make_block(
            detection_source=DetectionSource.FALLBACK,
            confidence=0.0,
            needs_review=True,
            review_reason="Fallback block",
        )
        assert block.detection_source == DetectionSource.FALLBACK
        assert block.confidence == 0.0


# ─── PageLayout ───────────────────────────────────────────────────────────────

class TestPageLayout:
    def _make_page(self, **overrides) -> PageLayout:
        defaults = dict(
            page_number=1,
            render_width_px=1275,
            render_height_px=1650,
            render_dpi=150,
        )
        defaults.update(overrides)
        return PageLayout(**defaults)

    def test_empty_blocks_defaults(self):
        page = self._make_page()
        assert page.blocks == []
        assert page.page_needs_review is False

    def test_invalid_page_number(self):
        with pytest.raises(ValidationError):
            self._make_page(page_number=0)

    def test_invalid_render_dimensions(self):
        with pytest.raises(ValidationError):
            self._make_page(render_width_px=0)
        with pytest.raises(ValidationError):
            self._make_page(render_height_px=-1)

    def test_page_needs_review_propagated(self):
        page = self._make_page(
            page_needs_review=True,
            page_review_reason="All blocks unknown",
        )
        assert page.page_needs_review is True
        assert "unknown" in page.page_review_reason.lower()


# ─── DocumentLayout ───────────────────────────────────────────────────────────

class TestDocumentLayout:
    def test_basic_construction(self):
        doc = DocumentLayout(
            filename="test.pdf",
            total_pages=2,
            render_dpi=150,
        )
        assert doc.total_pages == 2
        assert doc.pages == []

    def test_json_roundtrip(self):
        block = SemanticBlock(
            block_id="p1_b0000",
            block_type=BlockType.TITLE,
            bbox=BoundingBox(x0=50, y0=30, x1=600, y1=80),
            page_number=1,
            confidence=0.95,
        )
        page = PageLayout(
            page_number=1,
            blocks=[block],
            render_width_px=1275,
            render_height_px=1650,
            render_dpi=150,
        )
        doc = DocumentLayout(
            filename="test.pdf",
            total_pages=1,
            render_dpi=150,
            pages=[page],
        )

        json_str = doc.model_dump_json()
        restored = DocumentLayout.model_validate_json(json_str)

        assert restored.filename == "test.pdf"
        assert len(restored.pages) == 1
        assert len(restored.pages[0].blocks) == 1
        assert restored.pages[0].blocks[0].block_type == BlockType.TITLE
        assert restored.pages[0].blocks[0].confidence == 0.95
