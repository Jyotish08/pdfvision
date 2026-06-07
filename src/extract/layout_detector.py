from __future__ import annotations

import logging
from typing import Dict, List, Optional

from PIL import Image

from src.schemas.core import BoundingBox
from src.schemas.layout import (
    BlockType,
    DetectionSource,
    SemanticBlock,
)

logger = logging.getLogger(__name__)

# Surya label → BlockType mapping.
# If a Surya label is not present here, the block is classified as UNKNOWN
# and needs_review is set to True. This prevents silent corruption.
_SURYA_LABEL_MAP: Dict[str, BlockType] = {
    "Text":            BlockType.TEXT,
    "Title":           BlockType.TITLE,
    "Section-header":  BlockType.HEADER,
    "Page-header":     BlockType.HEADER,
    "Page-footer":     BlockType.FOOTER,
    "Caption":         BlockType.CAPTION,
    "Table":           BlockType.TABLE,
    "Figure":          BlockType.FIGURE,
    "Picture":         BlockType.FIGURE,
    "Formula":         BlockType.TEXT,    # Treat math formulas as text for now
    "Sidebar":         BlockType.SIDEBAR,
    "Background":      BlockType.BACKGROUND,
    "Footnote":        BlockType.TEXT,
    "List-item":       BlockType.TEXT,
    "Code":            BlockType.TEXT,
}

# Blocks below this confidence are passed through but flagged needs_review.
# This is intentionally NOT a hard filter — we preserve uncertain evidence.
_CONFIDENCE_REVIEW_THRESHOLD: float = 0.65

# Blocks below this confidence are outright discarded.
# We do not preserve blocks that are almost certainly noise.
_CONFIDENCE_DISCARD_THRESHOLD: float = 0.30


def _map_surya_label(raw_label: str) -> tuple[BlockType, bool, Optional[str]]:
    """
    Map a raw Surya label string to a BlockType enum value.

    Returns:
        (block_type, needs_review, review_reason)
    """
    block_type = _SURYA_LABEL_MAP.get(raw_label)
    if block_type is None:
        return BlockType.UNKNOWN, True, f"Unmapped Surya label: '{raw_label}'"
    return block_type, False, None


def _surya_bbox_to_bounding_box(bbox_list: list) -> BoundingBox:
    """
    Convert a Surya bbox (list of 4 floats: [x0, y0, x1, y1]) to our BoundingBox.
    Surya returns coordinates in pixel space of the input image — no scaling needed.
    """
    x0, y0, x1, y1 = float(bbox_list[0]), float(bbox_list[1]), float(bbox_list[2]), float(bbox_list[3])

    # Guard: Surya occasionally returns degenerate boxes. Clamp and flag.
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0

    return BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


class SuryaLayoutDetector:
    """
    Wraps the Surya layout detection model.

    Surya is a vision transformer trained on document layouts. It takes a PIL Image
    and returns a list of detected regions with labels, bounding boxes, and confidence.

    This class is responsible for:
    1. Loading Surya models once on initialization.
    2. Running inference on a PIL image.
    3. Normalizing Surya output into our SemanticBlock schema.
    4. Applying confidence thresholds and needs_review flags.

    It does NOT:
    - Modify Phase 1 coordinate math.
    - Perform OCR.
    - Determine reading order.
    - Parse table contents.
    """

    def __init__(self) -> None:
        self._model = None
        self._processor = None
        self._verify_surya()
        self._load_models()

    @staticmethod
    def _verify_surya() -> None:
        try:
            import surya  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "surya-ocr is required for Phase 2 layout detection. "
                "Install it with: pip install surya-ocr"
            ) from exc

    def _load_models(self) -> None:
        """Load Surya layout model and processor. Called once at init."""
        logger.info("Loading Surya layout detection models…")
        try:
            from surya.model.layout.encoderdecoder import SuryaLayoutModel
            from surya.model.layout.processor import LayoutProcessor

            self._processor = LayoutProcessor()
            self._model = SuryaLayoutModel()
            logger.info("Surya layout models loaded successfully.")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Surya layout models: {exc}\n"
                "Ensure surya-ocr is fully installed and models are downloaded."
            ) from exc

    def detect(
        self,
        image: Image.Image,
        page_number: int,
    ) -> List[SemanticBlock]:
        """
        Run layout detection on a single rendered page image.

        Args:
            image: PIL Image in RGB mode (from PageRenderer).
            page_number: 1-indexed page number. Used to build deterministic block IDs.

        Returns:
            List of SemanticBlock objects in pixel coordinates of the input image.
            Blocks below _CONFIDENCE_DISCARD_THRESHOLD are excluded entirely.
            Blocks below _CONFIDENCE_REVIEW_THRESHOLD are included but flagged.
        """
        from surya.layout import batch_layout_detection

        if image.mode != "RGB":
            image = image.convert("RGB")

        try:
            predictions = batch_layout_detection(
                [image],
                self._model,
                self._processor,
            )
        except Exception as exc:
            logger.error("Surya inference failed on page %d: %s", page_number, exc)
            raise RuntimeError(
                f"Surya layout detection failed on page {page_number}: {exc}"
            ) from exc

        if not predictions or not predictions[0].bboxes:
            logger.warning("Surya returned 0 blocks for page %d.", page_number)
            return []

        page_prediction = predictions[0]
        blocks: List[SemanticBlock] = []
        block_index = 0

        for detection in page_prediction.bboxes:
            raw_label: str = detection.label
            confidence: float = float(detection.score)

            # Discard outright below discard threshold
            if confidence < _CONFIDENCE_DISCARD_THRESHOLD:
                logger.debug(
                    "Page %d: discarding block '%s' (confidence %.2f < %.2f)",
                    page_number, raw_label, confidence, _CONFIDENCE_DISCARD_THRESHOLD,
                )
                continue

            block_type, type_needs_review, type_review_reason = _map_surya_label(raw_label)

            # Flag for low confidence
            confidence_needs_review = confidence < _CONFIDENCE_REVIEW_THRESHOLD
            confidence_review_reason = (
                f"Low confidence ({confidence:.2f} < {_CONFIDENCE_REVIEW_THRESHOLD})"
                if confidence_needs_review else None
            )

            needs_review = type_needs_review or confidence_needs_review
            review_reasons = [r for r in [type_review_reason, confidence_review_reason] if r]
            review_reason = "; ".join(review_reasons) if review_reasons else None

            try:
                bbox = _surya_bbox_to_bounding_box(detection.bbox)
            except Exception as exc:
                logger.warning(
                    "Page %d: could not parse bbox for block '%s': %s — skipping.",
                    page_number, raw_label, exc,
                )
                continue

            block_id = f"p{page_number}_b{block_index:04d}"

            blocks.append(
                SemanticBlock(
                    block_id=block_id,
                    block_type=block_type,
                    bbox=bbox,
                    page_number=page_number,
                    confidence=confidence,
                    detection_source=DetectionSource.SURYA,
                    needs_review=needs_review,
                    review_reason=review_reason,
                    raw_label=raw_label,
                )
            )
            block_index += 1

        logger.info(
            "Page %d: detected %d blocks (%d flagged for review).",
            page_number,
            len(blocks),
            sum(1 for b in blocks if b.needs_review),
        )
        return blocks
