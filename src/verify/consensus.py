from __future__ import annotations

import logging
import math
from typing import Dict, List, Tuple

from src.schemas.core import BoundingBox
from src.schemas.layout import BlockType
from src.schemas.linking import LinkedDocument
from src.schemas.verification import Contradiction, Severity, VerifiedBlock, VerifiedDocument, VerifiedPage

logger = logging.getLogger(__name__)


_BLOCK_WARNING_PENALTY = 0.08
_BLOCK_CRITICAL_PENALTY = 0.30
_PAGE_WARNING_PENALTY = 0.07
_PAGE_CRITICAL_PENALTY = 0.25

_BLOCK_SAFE_THRESHOLD = 0.70
_PAGE_SAFE_THRESHOLD = 0.75

_ORPHAN_RATIO_CRITICAL = 0.30
_FIGURE_TEXT_DENSITY_CRITICAL = 2.2  # chars per 1000 px^2
_TEXT_DENSITY_CRITICAL = 8.0
_OCR_WARNING_RATIO = 0.50
_OCR_CRITICAL_RATIO = 0.80
_JUMP_DISTANCE_RATIO = 0.62
_PINGPONG_MIN_ALTERNATIONS = 3
_PINGPONG_JUMP_RATIO = 0.35
_WEAK_LINK_DISTANCE_RATIO = 0.85
_MAX_LINK_DISTANCE_PX = 220.0  # mirrors Phase 7 threshold


def _area(b: BoundingBox) -> float:
    return max(0.0, b.x1 - b.x0) * max(0.0, b.y1 - b.y0)


def _center_x(b: BoundingBox) -> float:
    return (b.x0 + b.x1) / 2.0


def _center_y(b: BoundingBox) -> float:
    return (b.y0 + b.y1) / 2.0


def _distance(a: BoundingBox, b: BoundingBox) -> float:
    return math.hypot(_center_x(a) - _center_x(b), _center_y(a) - _center_y(b))


def _text_length(block: VerifiedBlock) -> int:
    if block.final_text and block.final_text.strip():
        return len(block.final_text.strip())
    if block.extracted_text and block.extracted_text.strip():
        return len(block.extracted_text.strip())
    if block.ocr_text and block.ocr_text.strip():
        return len(block.ocr_text.strip())
    return 0


def _contradiction(code: str, message: str, severity: Severity, ids: List[str]) -> Contradiction:
    return Contradiction(code=code, message=message, severity=severity, affected_block_ids=ids)


def _compute_orphan_ratio(page: VerifiedPage) -> float:
    orphan_area = 0.0
    for span in page.orphan_spans:
        orphan_area += _area(span.bbox)

    assigned_area = 0.0
    for block in page.blocks:
        for span in block.text_spans:
            assigned_area += _area(span.bbox)

    total = orphan_area + assigned_area
    if total <= 0.0:
        return 0.0
    return orphan_area / total


def _page_flow_contradictions(page: VerifiedPage) -> List[Contradiction]:
    contradictions: List[Contradiction] = []
    blocks = sorted(page.blocks, key=lambda b: (b.reading_order_index, b.block_id))
    flow_blocks = [b for b in blocks if b.block_type not in {BlockType.HEADER, BlockType.FOOTER, BlockType.BACKGROUND}]
    if len(flow_blocks) < 2:
        return contradictions

    page_diag = math.hypot(page.render_width_px, page.render_height_px)
    large_jumps: List[Tuple[str, str]] = []
    for i in range(len(flow_blocks) - 1):
        a = flow_blocks[i]
        b = flow_blocks[i + 1]
        if _distance(a.bbox, b.bbox) > (page_diag * _JUMP_DISTANCE_RATIO):
            large_jumps.append((a.block_id, b.block_id))

    if large_jumps:
        ids = sorted({bid for pair in large_jumps for bid in pair})
        contradictions.append(
            _contradiction(
                "READING_ORDER_JUMP",
                f"Detected {len(large_jumps)} unnatural large jumps in reading sequence.",
                Severity.CRITICAL,
                ids,
            )
        )

    # Ping-pong style alternation check
    split_x = page.render_width_px / 2.0
    alternations = 0
    prev_side = "L" if _center_x(flow_blocks[0].bbox) < split_x else "R"
    prev_cx = _center_x(flow_blocks[0].bbox)
    for blk in flow_blocks[1:]:
        cx = _center_x(blk.bbox)
        side = "L" if cx < split_x else "R"
        if side != prev_side and abs(cx - prev_cx) >= page.render_width_px * _PINGPONG_JUMP_RATIO:
            alternations += 1
        prev_side = side
        prev_cx = cx

    if alternations >= _PINGPONG_MIN_ALTERNATIONS or page.reading_order_ambiguous:
        ids = [b.block_id for b in flow_blocks]
        contradictions.append(
            _contradiction(
                "READING_ORDER_PINGPONG",
                "Ping-pong or ambiguous reading-order signal detected from geometric flow.",
                Severity.CRITICAL,
                ids,
            )
        )
    return contradictions


def _attach_block_contradictions(page: VerifiedPage) -> None:
    by_id: Dict[str, VerifiedBlock] = {b.block_id: b for b in page.blocks}

    for block in page.blocks:
        # Density mismatch
        txt_len = _text_length(block)
        area_k = max(1.0, _area(block.bbox) / 1000.0)
        density = txt_len / area_k

        if block.block_type == BlockType.FIGURE and txt_len > 0 and density >= _FIGURE_TEXT_DENSITY_CRITICAL:
            block.contradictions.append(
                _contradiction(
                    "FIGURE_TEXT_DENSITY",
                    f"Figure contains unusually dense text (density={density:.2f} chars/1000px^2).",
                    Severity.CRITICAL,
                    [block.block_id],
                )
            )

        if block.block_type in {BlockType.TEXT, BlockType.TITLE, BlockType.CAPTION} and txt_len > 0 and density >= _TEXT_DENSITY_CRITICAL:
            block.contradictions.append(
                _contradiction(
                    "TEXT_DENSITY_SPIKE",
                    f"Text density is unusually high (density={density:.2f} chars/1000px^2).",
                    Severity.WARNING,
                    [block.block_id],
                )
            )

        # Table uncertainty
        if block.block_type == BlockType.TABLE and block.downgraded_to_text:
            block.contradictions.append(
                _contradiction(
                    "TABLE_DOWNGRADED",
                    "Table structure was downgraded to text in Phase 6.",
                    Severity.WARNING,
                    [block.block_id],
                )
            )

        # Weak/candidate link contradictions
        if block.block_type == BlockType.FIGURE and block.linked_caption_id is not None:
            cap = by_id.get(block.linked_caption_id)
            if cap is not None:
                fb, cb = block.bbox, cap.bbox
                if cb.y0 >= fb.y1:
                    dist = cb.y0 - fb.y1
                elif cb.y1 <= fb.y0:
                    dist = fb.y0 - cb.y1
                else:
                    dist = _MAX_LINK_DISTANCE_PX
                if dist >= _MAX_LINK_DISTANCE_PX * _WEAK_LINK_DISTANCE_RATIO:
                    block.contradictions.append(
                        _contradiction(
                            "WEAK_FIGURE_CAPTION_LINK",
                            f"Linked caption is near max distance threshold ({dist:.1f}px).",
                            Severity.WARNING,
                            [block.block_id, cap.block_id],
                        )
                    )

        if block.link_warnings:
            sev = Severity.WARNING
            code = "LINK_WARNING"
            if any("ambiguous" in w.lower() or "competition" in w.lower() for w in block.link_warnings):
                code = "LINK_AMBIGUITY"
            block.contradictions.append(
                _contradiction(
                    code,
                    "Phase 7 emitted link warning(s): " + " | ".join(block.link_warnings),
                    sev,
                    [block.block_id],
                )
            )


def _attach_page_contradictions(page: VerifiedPage) -> None:
    # High orphan ratio
    orphan_ratio = _compute_orphan_ratio(page)
    if orphan_ratio >= _ORPHAN_RATIO_CRITICAL:
        page.page_contradictions.append(
            _contradiction(
                "ORPHAN_SPAN_RATIO",
                f"High orphan span area ratio detected ({orphan_ratio:.2f}).",
                Severity.CRITICAL,
                [],
            )
        )

    # OCR reliance
    ocr_chars = 0
    total_chars = 0
    for b in page.blocks:
        chars = _text_length(b)
        total_chars += chars
        if b.text_source == "ocr":
            ocr_chars += chars
    ocr_ratio = (ocr_chars / total_chars) if total_chars > 0 else 0.0
    if ocr_ratio >= _OCR_CRITICAL_RATIO:
        page.page_contradictions.append(
            _contradiction(
                "OCR_RELIANCE_CRITICAL",
                f"OCR text dominates page content (ocr_ratio={ocr_ratio:.2f}).",
                Severity.CRITICAL,
                [],
            )
        )
    elif ocr_ratio >= _OCR_WARNING_RATIO:
        page.page_contradictions.append(
            _contradiction(
                "OCR_RELIANCE_WARNING",
                f"High OCR reliance detected (ocr_ratio={ocr_ratio:.2f}).",
                Severity.WARNING,
                [],
            )
        )

    page.page_contradictions.extend(_page_flow_contradictions(page))


def _apply_scoring(page: VerifiedPage) -> None:
    for block in page.blocks:
        penalty = 0.0
        has_critical = False
        for c in block.contradictions:
            if c.severity == Severity.CRITICAL:
                penalty += _BLOCK_CRITICAL_PENALTY
                has_critical = True
            else:
                penalty += _BLOCK_WARNING_PENALTY
        block.block_confidence = max(0.0, min(1.0, 1.0 - penalty))
        block.is_safe = (not has_critical) and (block.block_confidence >= _BLOCK_SAFE_THRESHOLD)

    page_penalty = 0.0
    page_critical = False
    for c in page.page_contradictions:
        if c.severity == Severity.CRITICAL:
            page_penalty += _PAGE_CRITICAL_PENALTY
            page_critical = True
        else:
            page_penalty += _PAGE_WARNING_PENALTY
    page.page_confidence = max(0.0, min(1.0, 1.0 - page_penalty))

    any_unsafe_block = any(not b.is_safe for b in page.blocks)
    page.needs_review = (
        page.page_needs_review
        or any_unsafe_block
        or page_critical
        or (page.page_confidence < _PAGE_SAFE_THRESHOLD)
    )


def _verify_page(linked_page) -> VerifiedPage:
    verified_blocks = [VerifiedBlock.from_linked_block(b) for b in linked_page.blocks]
    page_payload = linked_page.model_dump()
    page_payload["blocks"] = verified_blocks
    page = VerifiedPage(**page_payload)

    _attach_block_contradictions(page)
    _attach_page_contradictions(page)
    _apply_scoring(page)
    return page


class ConsensusVerifier:
    """
    Phase 8 deterministic verification and consensus gate.
    Consumes Phase 7 LinkedDocument and emits VerifiedDocument with explicit
    contradictions, confidence, and safety flags.
    """

    def verify(self, linked_doc: LinkedDocument) -> VerifiedDocument:
        pages: List[VerifiedPage] = []
        for linked_page in linked_doc.pages:
            page = _verify_page(linked_page)
            pages.append(page)
            logger.info(
                "Verified page %d: conf=%.2f, needs_review=%s, block_unsafe=%d, contradictions=%d",
                page.page_number,
                page.page_confidence,
                page.needs_review,
                sum(1 for b in page.blocks if not b.is_safe),
                len(page.page_contradictions),
            )

        return VerifiedDocument(
            filename=linked_doc.filename,
            total_pages=len(pages),
            render_dpi=linked_doc.render_dpi,
            pages=pages,
        )
