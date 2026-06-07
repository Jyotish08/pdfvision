"""
Phase 2 tests: Pipeline orchestration logic.

Mocks both the renderer and the detector so the pipeline logic itself
is tested independently of Surya and pdf2image availability.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch
import pytest
from PIL import Image

from src.schemas.core import BoundingBox
from src.schemas.layout import (
    BlockType,
    DetectionSource,
    DocumentLayout,
    PageLayout,
    SemanticBlock,
)


def _make_clean_block(page_number: int = 1, block_index: int = 0) -> SemanticBlock:
    return SemanticBlock(
        block_id=f"p{page_number}_b{block_index:04d}",
        block_type=BlockType.TEXT,
        bbox=BoundingBox(x0=50, y0=50, x1=600, y1=200),
        page_number=page_number,
        confidence=0.93,
    )


class TestLayoutPipelineOrchestration:
    def _make_pipeline(self):
        """Create a LayoutPipeline with renderer and detector mocked."""
        with patch("src.extract.layout_pipeline.PageRenderer") as MockRenderer:
            with patch("src.extract.layout_pipeline.SuryaLayoutDetector") as MockDetector:
                from src.extract.layout_pipeline import LayoutPipeline
                pipeline = LayoutPipeline.__new__(LayoutPipeline)
                pipeline.dpi = 150
                pipeline._renderer = MockRenderer.return_value
                pipeline._detector = MockDetector.return_value
                return pipeline

    def test_single_page_clean(self):
        pipeline = self._make_pipeline()
        img = Image.new("RGB", (1275, 1650))
        pipeline._renderer.render_all_pages.return_value = [(1, img)]
        pipeline._detector.detect.return_value = [_make_clean_block(1, 0)]

        result = pipeline.run("fake.pdf")

        assert isinstance(result, DocumentLayout)
        assert result.total_pages == 1
        assert len(result.pages[0].blocks) == 1
        assert result.pages[0].page_needs_review is False

    def test_zero_blocks_triggers_fallback(self):
        pipeline = self._make_pipeline()
        img = Image.new("RGB", (1275, 1650))
        pipeline._renderer.render_all_pages.return_value = [(1, img)]
        pipeline._detector.detect.return_value = []  # Surya returned nothing

        result = pipeline.run("fake.pdf")

        assert len(result.pages[0].blocks) == 1
        fallback_block = result.pages[0].blocks[0]
        assert fallback_block.detection_source == DetectionSource.FALLBACK
        assert fallback_block.needs_review is True
        assert result.pages[0].page_needs_review is True

    def test_fallback_block_covers_full_page(self):
        pipeline = self._make_pipeline()
        img = Image.new("RGB", (1275, 1650))
        pipeline._renderer.render_all_pages.return_value = [(1, img)]
        pipeline._detector.detect.return_value = []

        result = pipeline.run("fake.pdf")
        fb = result.pages[0].blocks[0]

        assert fb.bbox.x0 == 0.0
        assert fb.bbox.y0 == 0.0
        assert fb.bbox.x1 == 1275.0
        assert fb.bbox.y1 == 1650.0

    def test_detection_failure_degrades_gracefully(self):
        pipeline = self._make_pipeline()
        img = Image.new("RGB", (1275, 1650))
        pipeline._renderer.render_all_pages.return_value = [(1, img)]
        pipeline._detector.detect.side_effect = RuntimeError("Surya crashed")

        # Must NOT raise — must degrade to fallback
        result = pipeline.run("fake.pdf")
        assert result.pages[0].page_needs_review is True
        assert result.pages[0].blocks[0].detection_source == DetectionSource.FALLBACK

    def test_multi_page_document(self):
        pipeline = self._make_pipeline()
        imgs = [(1, Image.new("RGB", (1275, 1650))), (2, Image.new("RGB", (1275, 1650)))]
        pipeline._renderer.render_all_pages.return_value = imgs
        pipeline._detector.detect.side_effect = [
            [_make_clean_block(1, 0)],
            [_make_clean_block(2, 0), _make_clean_block(2, 1)],
        ]

        result = pipeline.run("fake.pdf")
        assert result.total_pages == 2
        assert len(result.pages[0].blocks) == 1
        assert len(result.pages[1].blocks) == 2

    def test_all_unknown_blocks_flags_page(self):
        from src.extract.layout_pipeline import LayoutPipeline
        unknown_block = SemanticBlock(
            block_id="p1_b0000",
            block_type=BlockType.UNKNOWN,
            bbox=BoundingBox(x0=0, y0=0, x1=100, y1=100),
            page_number=1,
            confidence=0.7,
            needs_review=True,
        )
        pipeline = self._make_pipeline()
        img = Image.new("RGB", (1275, 1650))
        pipeline._renderer.render_all_pages.return_value = [(1, img)]
        pipeline._detector.detect.return_value = [unknown_block]

        result = pipeline.run("fake.pdf")
        assert result.pages[0].page_needs_review is True

    def test_majority_flagged_flags_page(self):
        pipeline = self._make_pipeline()
        flagged_block = SemanticBlock(
            block_id="p1_b0000",
            block_type=BlockType.TEXT,
            bbox=BoundingBox(x0=0, y0=0, x1=100, y1=50),
            page_number=1,
            confidence=0.5,
            needs_review=True,
            review_reason="Low confidence",
        )
        clean_block = _make_clean_block(1, 1)
        # 1 flagged out of 2 → 50% → boundary case (> 0.5 triggers)
        pipeline._renderer.render_all_pages.return_value = [
            (1, Image.new("RGB", (1275, 1650)))
        ]
        # 2 flagged out of 3 → 66% → triggers
        flagged_block2 = SemanticBlock(
            block_id="p1_b0002",
            block_type=BlockType.TEXT,
            bbox=BoundingBox(x0=0, y0=60, x1=100, y1=110),
            page_number=1,
            confidence=0.4,
            needs_review=True,
        )
        pipeline._detector.detect.return_value = [flagged_block, clean_block, flagged_block2]
        result = pipeline.run("fake.pdf")
        assert result.pages[0].page_needs_review is True
