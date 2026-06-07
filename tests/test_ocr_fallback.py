"""
tests/test_ocr_fallback.py

Phase 4 unit tests.

These tests are pure-Python with no Tesseract or rendering dependencies.
They mock pytesseract and PIL images to validate trigger rules, conflict
resolution, and evidence preservation deterministically.

Coverage:
  Trigger rules:
    1.  FIGURE block → OCR never runs, even if empty
    2.  BACKGROUND block → OCR never runs
    3.  UNKNOWN block → OCR never runs
    4.  Block with valid digital text → OCR does not run
    5.  Empty TEXT block on page with digital text → OCR runs (Rule 3)
    6.  Corrupted digital text → OCR runs (Rule 4)
    7.  Empty TEXT block on ghost/scanned page → OCR runs (Rule 5)
    8.  CAPTION block (eligible) → OCR runs when empty

  Conflict resolution:
    9.  Digital text kept as final_text when valid
   10.  OCR text used as final_text when block is empty
   11.  OCR text replaces final_text for corrupted block but extracted_text preserved
   12.  OCR returning nothing → final_text=None, text_source="none"
   13.  Low-confidence OCR triggers review flag and warning

  Evidence preservation:
   14.  extracted_text is never deleted after Phase 4
   15.  Phase 2 confidence, bbox, block_type never mutated
   16.  Phase 3 mapping_warnings never deleted

  Page-level:
   17.  page_ocr_triggered=True when at least one block was OCR'd
   18.  page_ocr_triggered=False on a fully digital page
   19.  Phase 3 page_needs_review inherited and never cleared

  Corruption detection:
   20.  Text with > 10% replacement chars is flagged corrupted
   21.  Text with <= 10% replacement chars is not corrupted
   22.  Empty string is not corrupted
"""
from __future__ import annotations

from typing import List, Optional
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from src.schemas.core import BoundingBox, TextSpan
from src.schemas.layout import BlockType, DetectionSource
from src.schemas.mapping import MappedBlock, MappedPage
from src.schemas.reconciliation import OcrSpan, ReconciledBlock, ReconciledPage
from src.extract.ocr_fallback import (
    _is_corrupted,
    _should_run_ocr,
    _reconcile_block,
    _reconcile_page,
    _CORRUPTION_THRESHOLD,
    _OCR_ELIGIBLE_TYPES,
    _OCR_BLOCK_LOW_CONFIDENCE_THRESHOLD,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────


def make_bbox(x0=0.0, y0=0.0, x1=200.0, y1=50.0) -> BoundingBox:
    return BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


def make_span(text: str, page: int = 1) -> TextSpan:
    return TextSpan(text=text, bbox=make_bbox(), page_number=page)


def make_mapped_block(
    block_type: BlockType = BlockType.TEXT,
    extracted_text: Optional[str] = None,
    text_spans: Optional[List[TextSpan]] = None,
    block_id: str = "p1_b0000",
    page_number: int = 1,
    confidence: float = 0.92,
    needs_review: bool = False,
    review_reason: Optional[str] = None,
    mapping_warnings: Optional[List[str]] = None,
) -> MappedBlock:
    return MappedBlock(
        block_id=block_id,
        block_type=block_type,
        bbox=make_bbox(),
        page_number=page_number,
        confidence=confidence,
        detection_source=DetectionSource.SURYA,
        needs_review=needs_review,
        review_reason=review_reason,
        raw_label=block_type.value,
        text_spans=text_spans or [],
        extracted_text=extracted_text,
        mapping_warnings=mapping_warnings or [],
    )


def make_mapped_page(
    blocks: List[MappedBlock],
    page_number: int = 1,
    page_needs_review: bool = False,
    page_review_reason: Optional[str] = None,
) -> MappedPage:
    return MappedPage(
        page_number=page_number,
        blocks=blocks,
        orphan_spans=[],
        render_width_px=1275,
        render_height_px=1650,
        render_dpi=150,
        page_needs_review=page_needs_review,
        page_review_reason=page_review_reason,
    )


def make_dummy_image() -> Image.Image:
    return Image.new("RGB", (1275, 1650), color=(255, 255, 255))


# ─── Corruption detection tests ───────────────────────────────────────────────


class TestIsCorrupted:
    def test_empty_string_not_corrupted(self):
        assert _is_corrupted("") is False

    def test_clean_text_not_corrupted(self):
        assert _is_corrupted("Hello world") is False

    def test_single_replacement_char_not_corrupted(self):
        # 1 out of 20 = 5%, below 10% threshold
        text = "Hello world " + "\ufffd" + "word text abc"
        assert _is_corrupted(text) is False

    def test_above_threshold_is_corrupted(self):
        # 3 replacement chars out of 10 = 30%
        text = "\ufffd" * 3 + "a" * 7
        assert _is_corrupted(text) is True

    def test_exactly_at_threshold_not_corrupted(self):
        # 1 out of 10 = 10%, not ABOVE threshold
        text = "\ufffd" + "a" * 9
        assert _is_corrupted(text) is False

    def test_null_bytes_counted_as_corruption(self):
        text = "\x00" * 3 + "a" * 7  # 30%
        assert _is_corrupted(text) is True


# ─── OCR trigger rule tests ───────────────────────────────────────────────────


class TestOcrTriggerRules:
    """Tests for _should_run_ocr(). Each test targets one explicit rule."""

    def test_figure_block_never_ocrd(self):
        block = make_mapped_block(BlockType.FIGURE, extracted_text=None)
        run, reason = _should_run_ocr(block, page_has_any_digital_text=True)
        assert run is False
        assert "not eligible" in reason.lower()

    def test_background_block_never_ocrd(self):
        block = make_mapped_block(BlockType.BACKGROUND, extracted_text=None)
        run, _ = _should_run_ocr(block, page_has_any_digital_text=False)
        assert run is False

    def test_unknown_block_never_ocrd(self):
        block = make_mapped_block(BlockType.UNKNOWN, extracted_text=None)
        run, _ = _should_run_ocr(block, page_has_any_digital_text=False)
        assert run is False

    def test_valid_digital_text_skips_ocr(self):
        block = make_mapped_block(BlockType.TEXT, extracted_text="Clean valid text")
        run, reason = _should_run_ocr(block, page_has_any_digital_text=True)
        assert run is False
        assert reason is None  # No anomaly, no reason string

    def test_empty_eligible_block_triggers_rule3(self):
        block = make_mapped_block(BlockType.TEXT, extracted_text=None)
        run, reason = _should_run_ocr(block, page_has_any_digital_text=True)
        assert run is True
        assert reason is not None

    def test_corrupted_text_triggers_rule4(self):
        corrupted = "\ufffd" * 5 + "ab"  # ~71% replacement chars
        block = make_mapped_block(BlockType.TEXT, extracted_text=corrupted)
        run, reason = _should_run_ocr(block, page_has_any_digital_text=True)
        assert run is True
        assert "corrupted" in reason.lower()

    def test_empty_block_on_ghost_page_triggers_rule5(self):
        block = make_mapped_block(BlockType.TEXT, extracted_text=None)
        run, reason = _should_run_ocr(block, page_has_any_digital_text=False)
        assert run is True
        assert "ghost" in reason.lower() or "scanned" in reason.lower()

    def test_empty_caption_block_is_eligible(self):
        block = make_mapped_block(BlockType.CAPTION, extracted_text=None)
        run, _ = _should_run_ocr(block, page_has_any_digital_text=True)
        assert run is True

    def test_header_block_eligible_when_empty(self):
        block = make_mapped_block(BlockType.HEADER, extracted_text=None)
        run, _ = _should_run_ocr(block, page_has_any_digital_text=True)
        assert run is True


# ─── Block reconciliation tests (with mocked Tesseract) ──────────────────────


class TestReconcileBlock:
    """Tests for _reconcile_block(). Tesseract is always mocked."""

    def _mock_tesseract(self, words, confidences, boxes):
        """Build a mock pytesseract.image_to_data return value."""
        import pytesseract
        n = len(words)
        return {
            "text": words,
            "conf": confidences,
            "left": [b[0] for b in boxes],
            "top": [b[1] for b in boxes],
            "width": [b[2] for b in boxes],
            "height": [b[3] for b in boxes],
        }

    def test_valid_digital_text_kept_no_ocr(self):
        block = make_mapped_block(BlockType.TEXT, extracted_text="Clean text here")
        rb = _reconcile_block(block, page_image=None, page_has_any_digital_text=True)

        assert rb.text_source == "digital"
        assert rb.final_text == "Clean text here"
        assert rb.ocr_spans == []
        assert rb.ocr_text is None

    def test_phase2_fields_preserved(self):
        block = make_mapped_block(
            BlockType.TEXT, extracted_text="Text",
            confidence=0.77, needs_review=True, review_reason="Phase2 reason"
        )
        rb = _reconcile_block(block, page_image=None, page_has_any_digital_text=True)

        assert rb.confidence == 0.77
        assert rb.block_type == BlockType.TEXT
        assert rb.bbox == block.bbox
        # Phase 2 review_reason must NOT be erased
        assert "Phase2 reason" in (rb.review_reason or "")

    def test_phase3_extracted_text_preserved_after_ocr(self):
        """Even when OCR replaces final_text, extracted_text must survive."""
        corrupted = "\ufffd" * 5 + "ab"
        block = make_mapped_block(BlockType.TEXT, extracted_text=corrupted)
        img = make_dummy_image()

        mock_data = {
            "text": ["OCR", "result"],
            "conf": [90, 88],
            "left": [10, 60], "top": [5, 5],
            "width": [40, 50], "height": [20, 20],
        }

        with patch("pytesseract.image_to_data", return_value=mock_data):
            rb = _reconcile_block(block, img, page_has_any_digital_text=True)

        # OCR replaced final_text
        assert rb.text_source == "ocr"
        assert "OCR" in rb.final_text

        # But extracted_text (the corrupted digital evidence) must NOT be erased
        assert rb.extracted_text == corrupted

    def test_empty_block_ocr_produces_final_text(self):
        block = make_mapped_block(BlockType.TEXT, extracted_text=None)
        img = make_dummy_image()

        mock_data = {
            "text": ["Hello", "World"],
            "conf": [95, 93],
            "left": [10, 70], "top": [5, 5],
            "width": [50, 50], "height": [20, 20],
        }

        with patch("pytesseract.image_to_data", return_value=mock_data):
            rb = _reconcile_block(block, img, page_has_any_digital_text=False)

        assert rb.text_source == "ocr"
        assert rb.final_text is not None
        assert "Hello" in rb.final_text
        assert "World" in rb.final_text

    def test_ocr_returning_nothing_gives_none_final_text(self):
        block = make_mapped_block(BlockType.TEXT, extracted_text=None)
        img = make_dummy_image()

        mock_data = {
            "text": ["", "   "],
            "conf": [-1, -1],
            "left": [0, 0], "top": [0, 0],
            "width": [0, 0], "height": [0, 0],
        }

        with patch("pytesseract.image_to_data", return_value=mock_data):
            rb = _reconcile_block(block, img, page_has_any_digital_text=False)

        assert rb.final_text is None
        assert rb.text_source == "none"
        assert rb.needs_review is True

    def test_low_confidence_ocr_flags_review(self):
        block = make_mapped_block(BlockType.TEXT, extracted_text=None)
        img = make_dummy_image()

        # Confidence 30% → mean = 0.30, below 0.60 threshold
        mock_data = {
            "text": ["fuzzy"],
            "conf": [30],
            "left": [5], "top": [5],
            "width": [80], "height": [20],
        }

        with patch("pytesseract.image_to_data", return_value=mock_data):
            rb = _reconcile_block(block, img, page_has_any_digital_text=False)

        assert rb.needs_review is True
        assert any("confidence" in w.lower() for w in rb.reconciliation_warnings)

    def test_figure_block_empty_never_ocrd(self):
        block = make_mapped_block(BlockType.FIGURE, extracted_text=None)
        rb = _reconcile_block(block, page_image=make_dummy_image(), page_has_any_digital_text=True)

        assert rb.ocr_spans == []
        assert rb.ocr_text is None
        assert rb.text_source == "none"

    def test_no_image_with_ocr_trigger_adds_warning(self):
        """If OCR is needed but no image available, warn and do not crash."""
        block = make_mapped_block(BlockType.TEXT, extracted_text=None)
        rb = _reconcile_block(block, page_image=None, page_has_any_digital_text=False)

        assert any("image" in w.lower() for w in rb.reconciliation_warnings)
        assert rb.needs_review is True

    def test_phase3_mapping_warnings_preserved(self):
        block = make_mapped_block(
            BlockType.TEXT, extracted_text="Some text",
            mapping_warnings=["Phase3: ambiguous assignment"]
        )
        rb = _reconcile_block(block, page_image=None, page_has_any_digital_text=True)
        assert "Phase3: ambiguous assignment" in rb.mapping_warnings


# ─── Page reconciliation tests ────────────────────────────────────────────────


class TestReconcilePage:
    def test_fully_digital_page_no_ocr(self):
        blocks = [
            make_mapped_block(BlockType.TEXT, extracted_text="Para one"),
            make_mapped_block(BlockType.TITLE, extracted_text="Title here",
                              block_id="p1_b0001"),
        ]
        page = make_mapped_page(blocks)
        img = make_dummy_image()

        rp = _reconcile_page(page, img)

        assert rp.page_ocr_triggered is False
        assert all(b.text_source == "digital" for b in rp.blocks)

    def test_scanned_page_triggers_ocr_on_eligible_blocks(self):
        # No digital text anywhere on the page
        blocks = [
            make_mapped_block(BlockType.TEXT, extracted_text=None),
            make_mapped_block(BlockType.FIGURE, extracted_text=None, block_id="p1_b0001"),
        ]
        page = make_mapped_page(blocks)
        img = make_dummy_image()

        mock_data = {
            "text": ["ScannedWord"],
            "conf": [85],
            "left": [10], "top": [5],
            "width": [80], "height": [20],
        }

        with patch("pytesseract.image_to_data", return_value=mock_data):
            rp = _reconcile_page(page, img)

        assert rp.page_ocr_triggered is True
        # TEXT block must have OCR result
        text_block = next(b for b in rp.blocks if b.block_type == BlockType.TEXT)
        assert text_block.text_source == "ocr"
        # FIGURE block must never have OCR run
        figure_block = next(b for b in rp.blocks if b.block_type == BlockType.FIGURE)
        assert figure_block.ocr_spans == []

    def test_phase3_page_needs_review_inherited(self):
        blocks = [make_mapped_block(BlockType.TEXT, extracted_text="text")]
        page = make_mapped_page(
            blocks, page_needs_review=True, page_review_reason="Phase3 orphans"
        )
        rp = _reconcile_page(page, make_dummy_image())

        assert rp.page_needs_review is True
        assert "Phase3 orphans" in (rp.page_review_reason or "")

    def test_orphan_spans_forwarded_unchanged(self):
        blocks = [make_mapped_block(BlockType.TEXT, extracted_text="text")]
        page = make_mapped_page(blocks)
        orphan = make_span("Orphaned text")
        page.orphan_spans = [orphan]

        rp = _reconcile_page(page, make_dummy_image())

        assert len(rp.orphan_spans) == 1
        assert rp.orphan_spans[0].text == "Orphaned text"
