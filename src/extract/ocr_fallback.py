from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

from PIL import Image

from src.schemas.core import BoundingBox
from src.schemas.layout import BlockType
from src.schemas.mapping import MappedBlock, MappedPage, MappedDocument
from src.schemas.reconciliation import (
    OcrSpan,
    ReconciledBlock,
    ReconciledDocument,
    ReconciledPage,
)

logger = logging.getLogger(__name__)


# ─── Constants ────────────────────────────────────────────────────────────────

# Block types that are ELIGIBLE to receive OCR.
# Any block type not in this set will NEVER be OCR'd, even if empty.
_OCR_ELIGIBLE_TYPES = frozenset({
    BlockType.TEXT,
    BlockType.TITLE,
    BlockType.HEADER,
    BlockType.FOOTER,
    BlockType.TABLE,
    BlockType.CAPTION,
    BlockType.SIDEBAR,
})

# Ratio of Unicode replacement characters (U+FFFD) or null bytes above which
# digital text is considered corrupted and OCR may be attempted.
_CORRUPTION_THRESHOLD: float = 0.10

# Minimum Tesseract confidence (0–100) for an OCR span to be included.
# Tokens below this are discarded as noise. This is NOT a trigger threshold —
# it only affects which individual words from a Tesseract response are kept.
_OCR_WORD_CONFIDENCE_MIN: int = 20

# If the mean OCR confidence for a block falls below this, the block is flagged.
_OCR_BLOCK_LOW_CONFIDENCE_THRESHOLD: float = 0.60

# Minimum crop dimensions in pixels. If the block bbox is smaller than this
# in either dimension, OCR is skipped (likely a phantom/noise block).
_MIN_CROP_PX: int = 5

# Padding added around the crop bbox (pixels). Helps Tesseract detect text
# near the edge of a block. Clamped to page boundaries.
_CROP_PADDING_PX: int = 4


# ─── Corruption detection ─────────────────────────────────────────────────────


def _is_corrupted(text: str) -> bool:
    """
    Return True if the digital text appears corrupted.

    Corruption signals:
    - High ratio of Unicode replacement characters (U+FFFD).
    - High ratio of null bytes embedded as characters.

    This check is intentionally conservative. We only trigger OCR replacement
    when the corruption is statistically clear, not on a single bad character.
    """
    if not text:
        return False

    n = len(text)
    replacement_count = text.count("\ufffd") + text.count("\x00")
    ratio = replacement_count / n
    return ratio > _CORRUPTION_THRESHOLD


# ─── OCR trigger rules ────────────────────────────────────────────────────────


def _should_run_ocr(block: MappedBlock, page_has_any_digital_text: bool) -> Tuple[bool, Optional[str]]:
    """
    Deterministic OCR trigger gate.

    Returns (should_run: bool, reason: Optional[str]).
    reason is a human-readable string explaining the decision, for auditability.

    Rules (checked in order):
    1. Block type ineligible → never OCR.
    2. Block has valid, non-corrupted digital text → do not OCR.
    3. Block is empty and page has digital text elsewhere → OCR (empty eligible block).
    4. Block has corrupted digital text → OCR (corruption repair).
    5. Block is empty and page has ZERO digital text (ghost/scanned page) → OCR.
    6. Fallthrough: do not OCR.
    """
    # Rule 1: Type-based hard exclusion
    if block.block_type not in _OCR_ELIGIBLE_TYPES:
        return False, f"Block type '{block.block_type}' is not eligible for OCR."

    has_digital = bool(block.extracted_text and block.extracted_text.strip())

    # Rule 2: Good digital text → do not touch it
    if has_digital and not _is_corrupted(block.extracted_text):
        return False, None  # reason=None means "no OCR, no anomaly"

    # Rule 3: Empty eligible block on a page with some digital content
    if not has_digital and page_has_any_digital_text:
        return True, "Empty eligible block on a page with digital text — likely scanned region."

    # Rule 4: Corrupted digital text
    if has_digital and _is_corrupted(block.extracted_text):
        return True, f"Digital text appears corrupted ({_CORRUPTION_THRESHOLD:.0%} replacement-char threshold exceeded)."

    # Rule 5: Ghost/scanned page — no digital text anywhere on the page
    if not has_digital and not page_has_any_digital_text:
        return True, "Ghost/scanned page — no digital text found anywhere on this page."

    return False, "No OCR trigger conditions met."


# ─── OCR execution ────────────────────────────────────────────────────────────


def _verify_tesseract() -> None:
    """Raise ImportError with a clear message if pytesseract is not installed."""
    try:
        import pytesseract  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "pytesseract is required for Phase 4 OCR fallback.\n"
            "Install it with: pip install pytesseract\n"
            "Also ensure Tesseract 5 is installed on your system:\n"
            "  Windows: https://github.com/UB-Mannheim/tesseract/wiki\n"
            "  Linux:   sudo apt-get install tesseract-ocr\n"
            "  macOS:   brew install tesseract"
        ) from exc


def _crop_block_image(
    page_image: Image.Image,
    bbox: BoundingBox,
    padding: int = _CROP_PADDING_PX,
) -> Optional[Image.Image]:
    """
    Crop the block region from the rendered page image.

    Adds padding around the bbox, clamped to page boundaries.
    Returns None if the crop would be too small to be useful.
    """
    w, h = page_image.size
    x0 = max(0, math.floor(bbox.x0) - padding)
    y0 = max(0, math.floor(bbox.y0) - padding)
    x1 = min(w, math.ceil(bbox.x1) + padding)
    y1 = min(h, math.ceil(bbox.y1) + padding)

    crop_w = x1 - x0
    crop_h = y1 - y0

    if crop_w < _MIN_CROP_PX or crop_h < _MIN_CROP_PX:
        logger.debug(
            "Block crop too small (%dx%d px) — skipping OCR.", crop_w, crop_h
        )
        return None

    return page_image.crop((x0, y0, x1, y1))


def _run_tesseract_on_crop(
    crop: Image.Image,
    block_bbox: BoundingBox,
    padding: int = _CROP_PADDING_PX,
) -> List[OcrSpan]:
    """
    Run Tesseract on a cropped block image and return OcrSpan objects.

    Coordinates returned by Tesseract are relative to the crop origin.
    We translate them back to absolute page pixel space by adding the
    block's top-left corner (minus padding, clamped to 0).

    Only words with Tesseract confidence >= _OCR_WORD_CONFIDENCE_MIN are kept.
    """
    import pytesseract

    origin_x = max(0, math.floor(block_bbox.x0) - padding)
    origin_y = max(0, math.floor(block_bbox.y0) - padding)

    try:
        data = pytesseract.image_to_data(
            crop,
            output_type=pytesseract.Output.DICT,
            config="--psm 6",  # Assume a uniform block of text
        )
    except Exception as exc:
        logger.error("Tesseract failed on crop: %s", exc)
        return []

    spans: List[OcrSpan] = []
    n = len(data["text"])

    for i in range(n):
        raw_text = data["text"][i].strip()
        if not raw_text:
            continue

        try:
            conf_raw = int(data["conf"][i])
        except (ValueError, TypeError):
            conf_raw = -1

        if conf_raw < _OCR_WORD_CONFIDENCE_MIN:
            continue

        # Tesseract bbox is (left, top, width, height) relative to crop
        rel_x0 = int(data["left"][i])
        rel_y0 = int(data["top"][i])
        rel_w  = int(data["width"][i])
        rel_h  = int(data["height"][i])

        # Convert to absolute page pixel coordinates
        abs_x0 = float(origin_x + rel_x0)
        abs_y0 = float(origin_y + rel_y0)
        abs_x1 = float(origin_x + rel_x0 + rel_w)
        abs_y1 = float(origin_y + rel_y0 + rel_h)

        # Guard against degenerate boxes that would fail BoundingBox validation
        if abs_x1 <= abs_x0:
            abs_x1 = abs_x0 + 1.0
        if abs_y1 <= abs_y0:
            abs_y1 = abs_y0 + 1.0

        confidence_normalized = max(0.0, min(1.0, conf_raw / 100.0))

        spans.append(OcrSpan(
            text=raw_text,
            confidence=confidence_normalized,
            bbox=BoundingBox(x0=abs_x0, y0=abs_y0, x1=abs_x1, y1=abs_y1),
        ))

    return spans


# ─── Per-block reconciliation ─────────────────────────────────────────────────


def _reconcile_block(
    mapped_block: MappedBlock,
    page_image: Optional[Image.Image],
    page_has_any_digital_text: bool,
) -> ReconciledBlock:
    """
    Apply Phase 4 reconciliation to a single MappedBlock.

    This function is pure in the sense that it never modifies the input block.
    It always returns a new ReconciledBlock.
    """
    rb = ReconciledBlock.from_mapped_block(mapped_block)

    should_ocr, ocr_reason = _should_run_ocr(mapped_block, page_has_any_digital_text)

    if not should_ocr:
        # No OCR. Determine final_text from digital evidence only.
        rb.ocr_run_reason = ocr_reason  # None if no anomaly, or ineligibility reason
        if mapped_block.extracted_text and mapped_block.extracted_text.strip():
            rb.final_text = mapped_block.extracted_text
            rb.text_source = "digital"
        else:
            rb.final_text = None
            rb.text_source = "none"
        return rb

    # OCR is triggered.
    rb.ocr_run_reason = ocr_reason
    logger.info(
        "Page %d block '%s': OCR triggered — %s",
        mapped_block.page_number, mapped_block.block_id, ocr_reason,
    )

    if page_image is None:
        rb.reconciliation_warnings.append(
            "OCR was triggered but no page image was provided — OCR skipped."
        )
        rb.needs_review = True
        _append_review_reason(rb, "Phase4: OCR triggered but image unavailable.")
        rb.final_text = mapped_block.extracted_text  # fall back to whatever digital has
        rb.text_source = "digital" if mapped_block.extracted_text else "none"
        return rb

    crop = _crop_block_image(page_image, mapped_block.bbox)
    if crop is None:
        rb.reconciliation_warnings.append(
            "Block bbox is too small to crop — OCR skipped."
        )
        rb.needs_review = True
        _append_review_reason(rb, "Phase4: block crop too small for OCR.")
        rb.final_text = mapped_block.extracted_text
        rb.text_source = "digital" if mapped_block.extracted_text else "none"
        return rb

    ocr_spans = _run_tesseract_on_crop(crop, mapped_block.bbox)
    rb.ocr_spans = ocr_spans

    if not ocr_spans:
        rb.reconciliation_warnings.append(
            "OCR was triggered but returned no usable text."
        )
        # If we have corrupted digital text, preserve it; else none
        rb.final_text = None
        rb.text_source = "none"
        rb.needs_review = True
        _append_review_reason(rb, "Phase4: OCR returned no text.")
        return rb

    # Build ocr_text from spans sorted by visual position
    sorted_spans = sorted(ocr_spans, key=lambda s: (s.bbox.y0, s.bbox.x0))
    rb.ocr_spans = sorted_spans
    rb.ocr_text = " ".join(s.text for s in sorted_spans)
    rb.final_text = rb.ocr_text
    rb.text_source = "ocr"

    # Check mean OCR confidence
    mean_conf = sum(s.confidence for s in sorted_spans) / len(sorted_spans)
    if mean_conf < _OCR_BLOCK_LOW_CONFIDENCE_THRESHOLD:
        warning = (
            f"OCR mean confidence {mean_conf:.2f} is below "
            f"threshold {_OCR_BLOCK_LOW_CONFIDENCE_THRESHOLD:.2f}."
        )
        rb.reconciliation_warnings.append(warning)
        rb.needs_review = True
        _append_review_reason(rb, f"Phase4: low OCR confidence ({mean_conf:.2f}).")

    logger.info(
        "Page %d block '%s': OCR produced %d spans, mean conf=%.2f.",
        mapped_block.page_number, mapped_block.block_id, len(sorted_spans), mean_conf,
    )
    return rb


def _append_review_reason(block: ReconciledBlock, reason: str) -> None:
    """Append to review_reason without overwriting existing Phase 2/3 reasons."""
    if block.review_reason:
        block.review_reason = block.review_reason + " | " + reason
    else:
        block.review_reason = reason


# ─── Per-page reconciliation ──────────────────────────────────────────────────


def _reconcile_page(
    mapped_page: MappedPage,
    page_image: Optional[Image.Image],
) -> ReconciledPage:
    """
    Apply Phase 4 OCR reconciliation to a single MappedPage.
    """
    # Determine if this page has ANY usable digital text
    # (drives Rule 3 vs. Rule 5 differentiation)
    page_has_any_digital_text = any(
        bool(b.extracted_text and b.extracted_text.strip())
        for b in mapped_page.blocks
    )

    reconciled_blocks: List[ReconciledBlock] = []
    page_ocr_triggered = False

    for mapped_block in mapped_page.blocks:
        rb = _reconcile_block(mapped_block, page_image, page_has_any_digital_text)
        reconciled_blocks.append(rb)
        if rb.ocr_spans:  # At least one OCR span produced → OCR ran on this block
            page_ocr_triggered = True

    logger.info(
        "Page %d reconciled: %d blocks, OCR triggered=%s.",
        mapped_page.page_number, len(reconciled_blocks), page_ocr_triggered,
    )

    return ReconciledPage(
        page_number=mapped_page.page_number,
        blocks=reconciled_blocks,
        orphan_spans=mapped_page.orphan_spans,
        render_width_px=mapped_page.render_width_px,
        render_height_px=mapped_page.render_height_px,
        render_dpi=mapped_page.render_dpi,
        page_needs_review=mapped_page.page_needs_review,
        page_review_reason=mapped_page.page_review_reason,
        page_ocr_triggered=page_ocr_triggered,
    )


# ─── Public API ───────────────────────────────────────────────────────────────


class OcrFallbackReconciler:
    """
    Phase 4: Selective OCR Fallback and Reconciliation.

    Accepts the Phase 3 MappedDocument and a callable that returns a rendered
    PIL Image for a given page number. The image callable decouples this module
    from the rendering infrastructure — pass a lambda wrapping PageRenderer.

    For a born-digital PDF with perfect Phase 2 layout alignment, this class
    must produce page_ocr_triggered = False for every page.

    It does NOT:
    - OCR the full page.
    - OCR FIGURE, BACKGROUND, or UNKNOWN blocks.
    - Overwrite valid, non-corrupted digital text.
    - Reconstruct reading order (Phase 5).
    - Parse table structure (Phase 6).
    - Modify the input MappedDocument.
    """

    def __init__(self) -> None:
        _verify_tesseract()

    def reconcile(
        self,
        mapped_doc: MappedDocument,
        image_provider,  # Callable[[int], Optional[Image.Image]]
    ) -> ReconciledDocument:
        """
        Run Phase 4 reconciliation over the full document.

        Args:
            mapped_doc: Phase 3 output (MappedDocument).
            image_provider: Callable[int → Optional[PIL.Image.Image]].
                            Receives a 1-indexed page number.
                            Returns the rendered page image or None if unavailable.

        Returns:
            ReconciledDocument.
        """
        reconciled_pages: List[ReconciledPage] = []

        for mapped_page in mapped_doc.pages:
            page_num = mapped_page.page_number
            try:
                page_image = image_provider(page_num)
            except Exception as exc:
                logger.error(
                    "Page %d: image_provider raised %s — proceeding without image.",
                    page_num, exc,
                )
                page_image = None

            rp = _reconcile_page(mapped_page, page_image)
            reconciled_pages.append(rp)

        pages_with_ocr = sum(1 for p in reconciled_pages if p.page_ocr_triggered)
        logger.info(
            "Phase 4 complete: %d pages, %d page(s) with OCR triggered.",
            len(reconciled_pages), pages_with_ocr,
        )

        return ReconciledDocument(
            filename=mapped_doc.filename,
            total_pages=len(reconciled_pages),
            render_dpi=mapped_doc.render_dpi,
            pages=reconciled_pages,
        )
