"""
Phase 2 tests: Layout detector label mapping and threshold logic.

Uses unittest.mock to avoid requiring Surya to be installed.
Tests the internal mapping and filtering logic deterministically.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch
import pytest

from src.schemas.core import BoundingBox
from src.schemas.layout import BlockType, DetectionSource, SemanticBlock
from src.extract.layout_detector import (
    _CONFIDENCE_DISCARD_THRESHOLD,
    _CONFIDENCE_REVIEW_THRESHOLD,
    _SURYA_LABEL_MAP,
    _map_surya_label,
    _surya_bbox_to_bounding_box,
)


# ─── Label Mapping ────────────────────────────────────────────────────────────

class TestSuryaLabelMapping:
    def test_known_labels_map_correctly(self):
        cases = [
            ("Text", BlockType.TEXT),
            ("Title", BlockType.TITLE),
            ("Section-header", BlockType.HEADER),
            ("Page-header", BlockType.HEADER),
            ("Page-footer", BlockType.FOOTER),
            ("Caption", BlockType.CAPTION),
            ("Table", BlockType.TABLE),
            ("Figure", BlockType.FIGURE),
            ("Picture", BlockType.FIGURE),
            ("Formula", BlockType.TEXT),
            ("Sidebar", BlockType.SIDEBAR),
        ]
        for raw_label, expected_type in cases:
            block_type, needs_review, reason = _map_surya_label(raw_label)
            assert block_type == expected_type, f"Failed for '{raw_label}'"
            assert needs_review is False, f"Should not flag '{raw_label}'"
            assert reason is None

    def test_unknown_label_flags_review(self):
        block_type, needs_review, reason = _map_surya_label("FutureSuryaLabel")
        assert block_type == BlockType.UNKNOWN
        assert needs_review is True
        assert "FutureSuryaLabel" in reason

    def test_empty_string_flags_unknown(self):
        block_type, needs_review, reason = _map_surya_label("")
        assert block_type == BlockType.UNKNOWN
        assert needs_review is True


# ─── BBox Parsing ────────────────────────────────────────────────────────────

class TestSuryaBboxParsing:
    def test_valid_bbox(self):
        bb = _surya_bbox_to_bounding_box([10.5, 20.0, 300.0, 400.5])
        assert bb.x0 == 10.5
        assert bb.y0 == 20.0
        assert bb.x1 == 300.0
        assert bb.y1 == 400.5

    def test_inverted_x_is_corrected(self):
        # Surya occasionally returns x1 < x0; we must clamp, not crash
        bb = _surya_bbox_to_bounding_box([300.0, 0.0, 10.0, 100.0])
        assert bb.x0 <= bb.x1

    def test_inverted_y_is_corrected(self):
        bb = _surya_bbox_to_bounding_box([0.0, 200.0, 100.0, 50.0])
        assert bb.y0 <= bb.y1


# ─── Detector Threshold Logic (mocked) ───────────────────────────────────────

class TestSuryaDetectorThresholds:
    """
    Tests the confidence threshold filtering and needs_review flagging
    without loading actual Surya models.
    """

    def _make_mock_detection(self, label: str, score: float, bbox: list) -> MagicMock:
        d = MagicMock()
        d.label = label
        d.score = score
        d.bbox = bbox
        return d

    def _make_detector(self) -> "SuryaLayoutDetector":
        """Build a SuryaLayoutDetector with models bypassed."""
        with patch("src.extract.layout_detector.SuryaLayoutDetector._verify_surya"):
            with patch("src.extract.layout_detector.SuryaLayoutDetector._load_models"):
                from src.extract.layout_detector import SuryaLayoutDetector
                detector = SuryaLayoutDetector.__new__(SuryaLayoutDetector)
                detector._model = MagicMock()
                detector._processor = MagicMock()
                return detector

    def test_high_confidence_block_is_clean(self):
        from PIL import Image
        from src.extract.layout_detector import SuryaLayoutDetector

        detector = self._make_detector()
        mock_det = self._make_mock_detection("Text", 0.95, [10, 20, 300, 100])
        mock_page = MagicMock()
        mock_page.bboxes = [mock_det]

        with patch("src.extract.layout_detector.batch_layout_detection", return_value=[mock_page]):
            img = Image.new("RGB", (1275, 1650))
            blocks = detector.detect(img, page_number=1)

        assert len(blocks) == 1
        assert blocks[0].block_type == BlockType.TEXT
        assert blocks[0].needs_review is False
        assert blocks[0].confidence == 0.95

    def test_low_confidence_block_flagged(self):
        from PIL import Image
        from src.extract.layout_detector import SuryaLayoutDetector

        detector = self._make_detector()
        low_conf = _CONFIDENCE_REVIEW_THRESHOLD - 0.1
        mock_det = self._make_mock_detection("Title", low_conf, [50, 30, 600, 80])
        mock_page = MagicMock()
        mock_page.bboxes = [mock_det]

        with patch("src.extract.layout_detector.batch_layout_detection", return_value=[mock_page]):
            img = Image.new("RGB", (1275, 1650))
            blocks = detector.detect(img, page_number=1)

        assert len(blocks) == 1
        assert blocks[0].needs_review is True
        assert "Low confidence" in blocks[0].review_reason

    def test_below_discard_threshold_dropped(self):
        from PIL import Image
        from src.extract.layout_detector import SuryaLayoutDetector

        detector = self._make_detector()
        very_low = _CONFIDENCE_DISCARD_THRESHOLD - 0.01
        mock_det = self._make_mock_detection("Text", very_low, [0, 0, 100, 100])
        mock_page = MagicMock()
        mock_page.bboxes = [mock_det]

        with patch("src.extract.layout_detector.batch_layout_detection", return_value=[mock_page]):
            img = Image.new("RGB", (1275, 1650))
            blocks = detector.detect(img, page_number=1)

        # Block must be discarded entirely
        assert len(blocks) == 0

    def test_unknown_label_flagged(self):
        from PIL import Image
        from src.extract.layout_detector import SuryaLayoutDetector

        detector = self._make_detector()
        mock_det = self._make_mock_detection("NewFutureLabel", 0.88, [10, 10, 200, 200])
        mock_page = MagicMock()
        mock_page.bboxes = [mock_det]

        with patch("src.extract.layout_detector.batch_layout_detection", return_value=[mock_page]):
            img = Image.new("RGB", (1275, 1650))
            blocks = detector.detect(img, page_number=1)

        assert len(blocks) == 1
        assert blocks[0].block_type == BlockType.UNKNOWN
        assert blocks[0].needs_review is True
        assert "NewFutureLabel" in blocks[0].review_reason

    def test_zero_blocks_returns_empty_list(self):
        from PIL import Image
        from src.extract.layout_detector import SuryaLayoutDetector

        detector = self._make_detector()
        mock_page = MagicMock()
        mock_page.bboxes = []

        with patch("src.extract.layout_detector.batch_layout_detection", return_value=[mock_page]):
            img = Image.new("RGB", (1275, 1650))
            blocks = detector.detect(img, page_number=1)

        assert blocks == []

    def test_block_id_is_deterministic(self):
        from PIL import Image
        from src.extract.layout_detector import SuryaLayoutDetector

        detector = self._make_detector()
        dets = [
            self._make_mock_detection("Text", 0.9, [0, 0, 100, 50]),
            self._make_mock_detection("Title", 0.92, [0, 60, 500, 100]),
        ]
        mock_page = MagicMock()
        mock_page.bboxes = dets

        with patch("src.extract.layout_detector.batch_layout_detection", return_value=[mock_page]):
            img = Image.new("RGB", (1275, 1650))
            blocks = detector.detect(img, page_number=3)

        assert blocks[0].block_id == "p3_b0000"
        assert blocks[1].block_id == "p3_b0001"
