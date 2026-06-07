from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.schemas.core import BoundingBox
from src.schemas.layout import BlockType
from src.schemas.linking import LinkedBlock, LinkedDocument, LinkedPage
from src.schemas.tables import TableDocument, TablePage

logger = logging.getLogger(__name__)


_CAPTION_PATTERNS = [
    re.compile(r"^\s*Figure\s+\d+", re.IGNORECASE),
    re.compile(r"^\s*Fig\.\s*\d+", re.IGNORECASE),
    re.compile(r"^\s*Table\s+\d+", re.IGNORECASE),
    re.compile(r"^\s*Source:", re.IGNORECASE),
]

_MIN_DECORATIVE_AREA_PX = 2500.0
_MIN_DECORATIVE_AREA_RATIO = 0.003
_MAX_DECORATIVE_AREA_RATIO = 0.85
_MAX_LINK_DISTANCE_PX = 220.0
_MIN_HORIZONTAL_OVERLAP_RATIO = 0.10
_MAX_CENTER_X_DELTA_RATIO = 0.35
_AMBIGUOUS_DISTANCE_DELTA_PX = 20.0
_SPLIT_CAPTION_VERTICAL_GAP_PX = 28.0
_SPLIT_CAPTION_READING_GAP = 2


@dataclass(frozen=True)
class _CandidateCaption:
    block_id: str
    text: str


@dataclass(frozen=True)
class _ScoredCandidate:
    figure_id: str
    caption_id: str
    distance_px: float
    center_dx_px: float
    position: str  # "below" | "above"


def _area(b: BoundingBox) -> float:
    return max(0.0, b.x1 - b.x0) * max(0.0, b.y1 - b.y0)


def _center_x(b: BoundingBox) -> float:
    return (b.x0 + b.x1) / 2.0


def _center_y(b: BoundingBox) -> float:
    return (b.y0 + b.y1) / 2.0


def _overlap_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _block_text(block: LinkedBlock) -> str:
    if block.final_text and block.final_text.strip():
        return block.final_text.strip()
    if block.extracted_text and block.extracted_text.strip():
        return block.extracted_text.strip()
    if block.ocr_text and block.ocr_text.strip():
        return block.ocr_text.strip()
    return ""


def _is_caption_candidate(block: LinkedBlock) -> bool:
    if block.block_type == BlockType.CAPTION:
        return True
    if block.block_type != BlockType.TEXT:
        return False
    text = _block_text(block)
    if not text:
        return False
    first_line = text.splitlines()[0].strip()
    return any(p.match(first_line) for p in _CAPTION_PATTERNS)


def _is_decorative_figure(block: LinkedBlock, page: LinkedPage) -> bool:
    block_area = _area(block.bbox)
    page_area = float(page.render_width_px * page.render_height_px)
    ratio = (block_area / page_area) if page_area > 0.0 else 1.0
    return (
        block_area < _MIN_DECORATIVE_AREA_PX
        or ratio < _MIN_DECORATIVE_AREA_RATIO
        or ratio > _MAX_DECORATIVE_AREA_RATIO
    )


def _distance_and_alignment(
    figure: LinkedBlock,
    caption: LinkedBlock,
) -> Optional[Tuple[float, float, str]]:
    fb = figure.bbox
    cb = caption.bbox

    if cb.y0 >= fb.y1:
        distance = cb.y0 - fb.y1
        position = "below"
    elif cb.y1 <= fb.y0:
        distance = fb.y0 - cb.y1
        position = "above"
    else:
        return None

    overlap_x = _overlap_1d(fb.x0, fb.x1, cb.x0, cb.x1)
    min_width = max(1.0, min(fb.x1 - fb.x0, cb.x1 - cb.x0))
    overlap_ratio = overlap_x / min_width

    center_dx = abs(_center_x(fb) - _center_x(cb))
    max_width = max(1.0, max(fb.x1 - fb.x0, cb.x1 - cb.x0))
    center_ok = center_dx <= (max_width * _MAX_CENTER_X_DELTA_RATIO)

    if overlap_ratio < _MIN_HORIZONTAL_OVERLAP_RATIO and not center_ok:
        return None
    if distance > _MAX_LINK_DISTANCE_PX:
        return None
    return distance, center_dx, position


def _sorted_by_reading(blocks: List[LinkedBlock]) -> List[LinkedBlock]:
    return sorted(blocks, key=lambda b: (b.reading_order_index, b.block_id))


def _find_split_caption_tail_ids(anchor: LinkedBlock, caption_blocks: List[LinkedBlock]) -> List[str]:
    tails: List[str] = []
    for cb in caption_blocks:
        if cb.block_id == anchor.block_id:
            continue
        if cb.reading_order_index < anchor.reading_order_index:
            continue
        if cb.reading_order_index > anchor.reading_order_index + _SPLIT_CAPTION_READING_GAP:
            continue

        vertical_gap = cb.bbox.y0 - anchor.bbox.y1
        if vertical_gap < 0 or vertical_gap > _SPLIT_CAPTION_VERTICAL_GAP_PX:
            continue
        overlap_x = _overlap_1d(anchor.bbox.x0, anchor.bbox.x1, cb.bbox.x0, cb.bbox.x1)
        min_w = max(1.0, min(anchor.bbox.x1 - anchor.bbox.x0, cb.bbox.x1 - cb.bbox.x0))
        if overlap_x / min_w < 0.4:
            continue
        tails.append(cb.block_id)
    return sorted(tails)


def _process_page(table_page: TablePage) -> LinkedPage:
    linked_blocks = [LinkedBlock.from_table_block(b) for b in _sorted_by_reading(table_page.blocks)]
    linked_page = LinkedPage.from_table_page(table_page, linked_blocks)

    by_id: Dict[str, LinkedBlock] = {b.block_id: b for b in linked_page.blocks}
    figure_blocks = [b for b in linked_page.blocks if b.block_type == BlockType.FIGURE]
    caption_blocks = [b for b in linked_page.blocks if _is_caption_candidate(b)]

    # Decorative pruning
    linkable_figures: List[LinkedBlock] = []
    for fig in figure_blocks:
        if _is_decorative_figure(fig, linked_page):
            fig.is_decorative = True
            fig.link_warnings.append("Decorative figure pruned from linking pool (size threshold).")
            continue
        linkable_figures.append(fig)

    # Candidate scoring per figure
    per_figure_choices: Dict[str, List[_ScoredCandidate]] = {}
    for fig in linkable_figures:
        scored: List[_ScoredCandidate] = []
        for cap in caption_blocks:
            if cap.block_id == fig.block_id:
                continue
            result = _distance_and_alignment(fig, cap)
            if result is None:
                continue
            distance, center_dx, position = result
            scored.append(
                _ScoredCandidate(
                    figure_id=fig.block_id,
                    caption_id=cap.block_id,
                    distance_px=distance,
                    center_dx_px=center_dx,
                    position=position,
                )
            )
        scored.sort(key=lambda s: (s.distance_px, s.center_dx_px, s.caption_id))
        per_figure_choices[fig.block_id] = scored

    proposals: Dict[str, _ScoredCandidate] = {}
    for fig in linkable_figures:
        options = per_figure_choices.get(fig.block_id, [])
        if not options:
            if caption_blocks:
                fig.link_warnings.append(
                    f"No caption candidate satisfied spatial threshold (max distance {_MAX_LINK_DISTANCE_PX:.0f}px)."
                )
            continue

        if len(options) > 1 and abs(options[1].distance_px - options[0].distance_px) <= _AMBIGUOUS_DISTANCE_DELTA_PX:
            fig.link_warnings.append(
                "Ambiguous caption proximity: multiple candidates at similar distance. Link skipped."
            )
            continue
        proposals[fig.block_id] = options[0]

    # Conflict resolution: one caption for multiple figures -> reject all involved
    caption_to_figures: Dict[str, List[str]] = {}
    for fig_id, prop in proposals.items():
        caption_to_figures.setdefault(prop.caption_id, []).append(fig_id)

    rejected_figures: set[str] = set()
    rejected_captions: set[str] = set()
    for cap_id, fig_ids in caption_to_figures.items():
        if len(fig_ids) <= 1:
            continue
        rejected_captions.add(cap_id)
        for fig_id in fig_ids:
            rejected_figures.add(fig_id)
            by_id[fig_id].link_warnings.append(
                "Ambiguous multi-figure competition for one caption. Link skipped."
            )
        by_id[cap_id].link_warnings.append(
            "Caption competed by multiple figures on the same page. Link skipped."
        )

    # Apply accepted links with symmetric pointers
    for fig_id, prop in proposals.items():
        if fig_id in rejected_figures or prop.caption_id in rejected_captions:
            continue
        fig = by_id[fig_id]
        cap = by_id[prop.caption_id]
        fig.linked_caption_id = cap.block_id
        cap.linked_figure_id = fig.block_id

        split_tail_ids = _find_split_caption_tail_ids(cap, caption_blocks)
        if split_tail_ids:
            msg = (
                "Caption appears split across adjacent blocks; "
                f"anchor={cap.block_id}, continuation={','.join(split_tail_ids)}."
            )
            fig.link_warnings.append(msg)
            cap.link_warnings.append(msg)

    return linked_page


class FigureCaptionLinker:
    """
    Phase 7 deterministic spatial linker.
    Links FIGURE blocks to strong caption candidates on the same page only.
    """

    def link(self, table_doc: TableDocument) -> LinkedDocument:
        pages: List[LinkedPage] = []
        for page in table_doc.pages:
            pages.append(_process_page(page))

        return LinkedDocument(
            filename=table_doc.filename,
            total_pages=len(pages),
            render_dpi=table_doc.render_dpi,
            pages=pages,
        )
