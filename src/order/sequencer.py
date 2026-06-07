from __future__ import annotations

import logging
from typing import Dict, FrozenSet, List, Tuple

from src.schemas.core import BoundingBox
from src.schemas.layout import BlockType
from src.schemas.reconciliation import ReconciledBlock, ReconciledDocument, ReconciledPage
from src.schemas.ordering import OrderedBlock, OrderedDocument, OrderedPage

logger = logging.getLogger(__name__)


# ─── Configuration constants ───────────────────────────────────────────────────

# Block types that should be extracted from the main flow and placed at fixed
# positions in the sequence (headers first, footers last).
_HEADER_TYPES: FrozenSet[BlockType] = frozenset({BlockType.HEADER})
_FOOTER_TYPES: FrozenSet[BlockType] = frozenset({BlockType.FOOTER})

# Block types that are completely non-flow and receive an index but are NOT
# used in column detection or ping-pong analysis.
_NON_FLOW_TYPES: FrozenSet[BlockType] = frozenset({
    BlockType.BACKGROUND,
})

# Minimum gutter width in pixels.
# A vertical slice of whitespace narrower than this does NOT count as a column separator.
# At 150 DPI: 20px ≈ 9.5mm, which is a reasonable column gutter minimum.
_MIN_GUTTER_WIDTH_PX: float = 20.0

# Maximum fraction of flow blocks allowed to occupy an X-slice for it to still
# be considered a candidate gutter.
_GUTTER_MAX_OCCUPANCY_RATIO: float = 0.35

# Ignore candidate gutters too close to page edges; those are usually margins,
# not true inter-column separators.
_GUTTER_EDGE_MARGIN_FRACTION: float = 0.15

# If a block crosses a gutter and has at least this much width on BOTH sides
# of that gutter, treat it as spanning rather than a member of one column.
_SPANNING_COVERAGE_THRESHOLD: float = 0.2

# After sequencing, if the difference in center-X between consecutive flow blocks
# exceeds this fraction of the page width AND the sequence alternates direction,
# the ping-pong detector fires.
_PINGPONG_PAGE_FRACTION: float = 0.35

# Minimum number of alternations required to trigger the ping-pong detector.
# 3 alternations on a 2-column page is strong evidence of a sequencing failure.
_PINGPONG_MIN_ALTERNATIONS: int = 3

# If this fraction of flow blocks crosses the same gutter, column structure is
# too weak to trust and we fall back to safe Y-order.
_GUTTER_CROSSING_AMBIGUITY_THRESHOLD: float = 0.5

# If overlap area exceeds this ratio of the smaller block, ordering is unsafe.
_OVERLAP_AMBIGUITY_THRESHOLD: float = 0.35

# Ordering confidence values for different scenarios
_CONF_CLEAN_SINGLE_COL: float = 1.0
_CONF_CLEAN_MULTI_COL: float = 0.9
_CONF_SPANNING_BLOCKS: float = 0.8
_CONF_AMBIGUOUS_FALLBACK: float = 0.3
_CONF_PINGPONG_DETECTED: float = 0.5


# ─── Pure geometry functions ─────────────────────────────────────────────────


def _center_x(bbox: BoundingBox) -> float:
    return (bbox.x0 + bbox.x1) / 2.0


def _center_y(bbox: BoundingBox) -> float:
    return (bbox.y0 + bbox.y1) / 2.0


def _block_width(bbox: BoundingBox) -> float:
    return max(0.0, bbox.x1 - bbox.x0)


def _block_area(bbox: BoundingBox) -> float:
    return max(0.0, bbox.x1 - bbox.x0) * max(0.0, bbox.y1 - bbox.y0)


def _intersection_area(a: BoundingBox, b: BoundingBox) -> float:
    x0 = max(a.x0, b.x0)
    y0 = max(a.y0, b.y0)
    x1 = min(a.x1, b.x1)
    y1 = min(a.y1, b.y1)
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _find_gutters(
    blocks: List[ReconciledBlock],
    page_width: float,
) -> List[float]:
    """
    Identify vertical gutter positions (X-coordinates) that cleanly split
    the page into columns.

    Algorithm (X-axis projection):
    1. Build X intervals [x0, x1] for every flow block.
    2. Sweep the X-axis and track how many intervals cover each segment.
    3. Convert to occupancy ratio = active_cover_count / total_flow_blocks.
    4. A gutter is a maximal run where occupancy ratio <=
       _GUTTER_MAX_OCCUPANCY_RATIO and width >= _MIN_GUTTER_WIDTH_PX.
    5. Return the center of each gutter run.

    This is the core geometric primitive. It is deterministic and has no
    hidden state.
    """
    if not blocks:
        return []

    # Build sorted list of (x0, x1) intervals, clipped to [0, page_width]
    intervals: List[Tuple[float, float]] = []
    for b in blocks:
        x0 = max(0.0, b.bbox.x0)
        x1 = min(page_width, b.bbox.x1)
        if x1 > x0:
            intervals.append((x0, x1))

    if not intervals:
        return []

    # Sweep events for interval coverage count.
    events: List[Tuple[float, int]] = []
    for x0, x1 in intervals:
        events.append((x0, 1))
        events.append((x1, -1))
    events.sort(key=lambda e: (e[0], -e[1]))

    total = float(len(intervals))
    active = 0
    prev_x = 0.0
    gutters: List[float] = []

    idx = 0
    while idx < len(events):
        x = max(0.0, min(page_width, events[idx][0]))
        if x > prev_x and prev_x > 0.0 and x < page_width:
            occupancy = active / total if total > 0 else 1.0
            if occupancy <= _GUTTER_MAX_OCCUPANCY_RATIO and (x - prev_x) >= _MIN_GUTTER_WIDTH_PX:
                center = (prev_x + x) / 2.0
                if (
                    center > page_width * _GUTTER_EDGE_MARGIN_FRACTION
                    and center < page_width * (1.0 - _GUTTER_EDGE_MARGIN_FRACTION)
                ):
                    gutters.append(center)

        delta = 0
        event_x = events[idx][0]
        while idx < len(events) and events[idx][0] == event_x:
            delta += events[idx][1]
            idx += 1
        active += delta
        prev_x = x

    return gutters


def _classify_blocks_to_columns(
    blocks: List[ReconciledBlock],
    gutters: List[float],
) -> Tuple[Dict[int, List[ReconciledBlock]], List[ReconciledBlock]]:
    """
    Assign each block to a column index or to the spanning tier.

    Column index is determined by center-X position relative to gutters.
    A block whose horizontal span CROSSES a gutter by more than
    _SPANNING_COVERAGE_THRESHOLD of its own width is classified as spanning.

    Returns:
        columns: Dict[column_index → List[ReconciledBlock]], sorted L→R.
        spanning: List[ReconciledBlock] (blocks that cross a gutter).
    """
    if not gutters:
        # Single column: all blocks go to column 0
        return {0: list(blocks)}, []

    columns: Dict[int, List[ReconciledBlock]] = {i: [] for i in range(len(gutters) + 1)}
    spanning: List[ReconciledBlock] = []

    for block in blocks:
        bw = _block_width(block.bbox)
        cx = _center_x(block.bbox)

        # Determine which gutter(s) the block crosses
        crossed_gutters = []
        for gutter_x in gutters:
            # Block crosses the gutter if gutter_x falls inside [x0, x1]
            if block.bbox.x0 < gutter_x < block.bbox.x1:
                # How much of the block's width is on each side?
                left_portion = gutter_x - block.bbox.x0
                right_portion = block.bbox.x1 - gutter_x
                coverage = min(left_portion, right_portion) / max(bw, 1.0)
                if coverage >= _SPANNING_COVERAGE_THRESHOLD:
                    crossed_gutters.append(gutter_x)

        if crossed_gutters:
            spanning.append(block)
            continue

        # Assign to column by center-X
        col_index = 0
        for i, gutter_x in enumerate(gutters):
            if cx >= gutter_x:
                col_index = i + 1
        columns[col_index].append(block)

    return columns, spanning


def _ysort(blocks: List[ReconciledBlock]) -> List[ReconciledBlock]:
    """Sort blocks top-to-bottom (ascending y0), then left-to-right (ascending x0)."""
    return sorted(blocks, key=lambda b: (b.bbox.y0, b.bbox.x0))


def _detect_pingpong(ordered_flow: List[ReconciledBlock], page_width: float, gutters: List[float]) -> bool:
    """
    Detect whether the ordered sequence alternates left and right across a
    column gutter in a way that indicates column interleaving (ping-pong).

    Algorithm:
    1. For each consecutive pair of blocks, determine which side of the
       FIRST gutter each block's center falls on.
    2. Count how many times the side switches (L→R or R→L).
    3. If switches >= _PINGPONG_MIN_ALTERNATIONS, the sequence is corrupted.

    This check is only meaningful when gutters exist (multi-column pages).
    On single-column pages it always returns False.
    """
    if not gutters or len(ordered_flow) < _PINGPONG_MIN_ALTERNATIONS + 1:
        return False

    # Use the first gutter as the column split reference
    split_x = gutters[0]

    alternations = 0
    prev_side = "L" if _center_x(ordered_flow[0].bbox) < split_x else "R"
    prev_cx = _center_x(ordered_flow[0].bbox)
    jump_threshold = page_width * _PINGPONG_PAGE_FRACTION

    for block in ordered_flow[1:]:
        cx = _center_x(block.bbox)
        side = "L" if cx < split_x else "R"
        if side != prev_side and abs(cx - prev_cx) >= jump_threshold:
            alternations += 1
        prev_side = side
        prev_cx = cx

    return alternations >= _PINGPONG_MIN_ALTERNATIONS


def _layout_ambiguity_warnings(
    flow: List[ReconciledBlock],
    gutters: List[float],
    page_width: float,
) -> List[str]:
    """
    Return page-level warnings for layouts that are too ambiguous to trust
    column ordering. Caller decides fallback behavior.
    """
    warnings: List[str] = []
    if not flow:
        return warnings

    # Rule 1: significant geometric overlaps in flow blocks.
    for i in range(len(flow)):
        for j in range(i + 1, len(flow)):
            a = flow[i].bbox
            b = flow[j].bbox
            inter = _intersection_area(a, b)
            if inter <= 0.0:
                continue
            denom = min(_block_area(a), _block_area(b))
            if denom <= 0.0:
                continue
            overlap_ratio = inter / denom
            if overlap_ratio >= _OVERLAP_AMBIGUITY_THRESHOLD:
                warnings.append(
                    "Significant block overlap detected; column order is ambiguous."
                )
                break
        if warnings:
            break

    # Rule 2: gutter crossed by too many blocks (column split unreliable).
    for gutter_x in gutters:
        crossings = sum(1 for b in flow if b.bbox.x0 < gutter_x < b.bbox.x1)
        if crossings / max(len(flow), 1) >= _GUTTER_CROSSING_AMBIGUITY_THRESHOLD:
            warnings.append(
                "Gutter crossed by >=50% of flow blocks; reliable column split not possible."
            )
            break

    # Rule 3: no clear gutter plus strong left/right + wide-crossing mixture.
    if not gutters and len(flow) >= 4:
        left_count = sum(1 for b in flow if _center_x(b.bbox) < page_width * 0.35)
        right_count = sum(1 for b in flow if _center_x(b.bbox) > page_width * 0.65)
        crossing_wide = sum(
            1
            for b in flow
            if b.bbox.x0 < page_width * 0.35 and b.bbox.x1 > page_width * 0.65
        )
        if left_count > 0 and right_count > 0 and crossing_wide >= 2:
            warnings.append(
                "Mixed left/right and wide-crossing blocks without a clear gutter; layout is chaotic."
            )

    return warnings


# ─── Per-page sequencing ──────────────────────────────────────────────────────


def _sequence_page(reconciled_page: ReconciledPage) -> OrderedPage:
    """
    Core Phase 5 logic for a single page.

    Steps:
    1. Promote all ReconciledBlock objects to OrderedBlock (Phase 5 fields = defaults).
    2. Separate HEADER, FOOTER, BACKGROUND, and other non-flow blocks.
    3. Run gutter detection on the remaining flow blocks.
    4. Assign blocks to columns.
    5. Sort each column top-to-bottom.
    6. Interleave columns (spanning blocks placed by their vertical position).
    7. Detect ping-pong. If detected, revert to Y-sort fallback and mark ambiguous.
    8. Prepend headers, append footers, intersperse background at end.
    9. Assign reading_order_index to every block.
    10. Build OrderedPage.
    """
    page_width = float(reconciled_page.render_width_px)
    # ── Step 1: Promote all blocks ─────────────────────────────────────────────
    all_ordered: Dict[str, OrderedBlock] = {}
    for rb in reconciled_page.blocks:
        all_ordered[rb.block_id] = OrderedBlock.from_reconciled_block(rb)

    blocks = list(reconciled_page.blocks)

    # ── Step 2: Separate by role ───────────────────────────────────────────────
    headers = [b for b in blocks if b.block_type in _HEADER_TYPES]
    footers = [b for b in blocks if b.block_type in _FOOTER_TYPES]
    non_flow = [b for b in blocks if b.block_type in _NON_FLOW_TYPES]
    flow = [
        b for b in blocks
        if b.block_type not in _HEADER_TYPES
        and b.block_type not in _FOOTER_TYPES
        and b.block_type not in _NON_FLOW_TYPES
    ]

    # ── Step 3: Gutter detection ───────────────────────────────────────────────
    gutters = _find_gutters(flow, page_width)

    # ── Step 4: Classify blocks to columns ────────────────────────────────────
    columns, spanning = _classify_blocks_to_columns(flow, gutters)

    # ── Step 5: Sort each column top-to-bottom ─────────────────────────────────
    sorted_columns: Dict[int, List[ReconciledBlock]] = {
        col_idx: _ysort(col_blocks) for col_idx, col_blocks in columns.items()
    }

    # ── Step 6: Build the primary flow sequence ────────────────────────────────
    #
    # Interleaving strategy for spanning blocks:
    # A spanning block is placed into the sequence at the position after which
    # ALL column blocks whose y0 < spanning_block.y0 have been consumed.
    # This ensures a spanning figure that appears below the top portion of
    # two columns is sequenced after those column tops.
    #
    # Algorithm: merge sorted column streams with spanning block insertion points.

    flow_sequence = _sequence_columns_with_spanning(sorted_columns, spanning)

    # ── Step 7: Ping-pong detection ────────────────────────────────────────────
    reading_order_ambiguous = False
    ordering_confidence = _CONF_CLEAN_SINGLE_COL
    page_warnings: List[str] = []

    if len(gutters) == 0:
        ordering_confidence = _CONF_CLEAN_SINGLE_COL
    elif spanning:
        ordering_confidence = _CONF_SPANNING_BLOCKS
    else:
        ordering_confidence = _CONF_CLEAN_MULTI_COL

    ambiguity_warnings = _layout_ambiguity_warnings(flow, gutters, page_width)
    if ambiguity_warnings:
        reading_order_ambiguous = True
        ordering_confidence = _CONF_AMBIGUOUS_FALLBACK
        page_warnings.extend(ambiguity_warnings)
        flow_sequence = _ysort(flow)

    pingpong = _detect_pingpong(flow_sequence, page_width, gutters)
    if pingpong and not ambiguity_warnings:
        reading_order_ambiguous = True
        ordering_confidence = _CONF_PINGPONG_DETECTED
        page_warnings.append(
            "Ping-pong detected: sequence alternates across column gutter "
            f">={_PINGPONG_MIN_ALTERNATIONS} times. Falling back to Y-sort."
        )
        logger.warning(
            "Page %d: ping-pong detected in %d-gutter layout. Using Y-sort fallback.",
            reconciled_page.page_number, len(gutters),
        )
        flow_sequence = _ysort(flow)
        ordering_confidence = _CONF_PINGPONG_DETECTED

    # Additional ambiguity: if no flow blocks but we had spanning blocks, flag it
    if spanning and not flow_sequence and not pingpong:
        page_warnings.append(
            f"{len(spanning)} spanning block(s) found but no column blocks present."
        )

    # ── Step 8: Build final ordered list ──────────────────────────────────────
    # Order: sorted headers, then flow_sequence (+ spanning already merged),
    # then sorted footers, then non_flow blocks (background, etc.)
    sorted_headers = _ysort(headers)
    sorted_footers = _ysort(footers)
    sorted_non_flow = _ysort(non_flow)

    final_sequence: List[ReconciledBlock] = (
        sorted_headers +
        flow_sequence +
        sorted_footers +
        sorted_non_flow
    )

    # ── Step 9: Assign reading_order_index ────────────────────────────────────
    for idx, rb in enumerate(final_sequence):
        ob = all_ordered[rb.block_id]
        ob.reading_order_index = idx

    # Annotate spanning blocks with a per-block warning
    spanning_ids = {b.block_id for b in spanning}
    for bid in spanning_ids:
        ob = all_ordered[bid]
        w = "Block spans a column gutter; placed between column tiers by vertical anchor."
        ob.ordering_warnings.append(w)

    # If page is ambiguous, annotate every flow block with the fallback reason
    if reading_order_ambiguous:
        for b in flow:
            all_ordered[b.block_id].ordering_warnings.append(
                "Reading order may be incorrect - safe Y-sort fallback applied."
            )

    ordered_blocks = [all_ordered[rb.block_id] for rb in final_sequence]

    # ── Step 10: Build OrderedPage ─────────────────────────────────────────────
    # Preserve Phase 4 page_needs_review additively
    page_needs_review = reconciled_page.page_needs_review or reading_order_ambiguous
    page_review_reason = reconciled_page.page_review_reason
    if page_warnings:
        joined = " | ".join(page_warnings)
        page_review_reason = (
            (page_review_reason + " | " + joined) if page_review_reason else joined
        )

    logger.info(
        "Page %d sequenced: %d blocks, %d gutters, ambiguous=%s, conf=%.2f.",
        reconciled_page.page_number,
        len(ordered_blocks),
        len(gutters),
        reading_order_ambiguous,
        ordering_confidence,
    )

    return OrderedPage(
        page_number=reconciled_page.page_number,
        blocks=ordered_blocks,
        orphan_spans=reconciled_page.orphan_spans,
        render_width_px=reconciled_page.render_width_px,
        render_height_px=reconciled_page.render_height_px,
        render_dpi=reconciled_page.render_dpi,
        page_needs_review=page_needs_review,
        page_review_reason=page_review_reason,
        page_ocr_triggered=reconciled_page.page_ocr_triggered,
        reading_order_ambiguous=reading_order_ambiguous,
        ordering_confidence=ordering_confidence,
        ordering_warnings=page_warnings,
    )


def _sequence_columns_with_spanning(
    sorted_columns: Dict[int, List[ReconciledBlock]],
    spanning: List[ReconciledBlock],
) -> List[ReconciledBlock]:
    """
    Sequence by column (left->right), preserving top->bottom inside each column.
    Spanning blocks are inserted by vertical tiers.

    Example (2 columns with a middle spanning figure):
      left-top -> right-top -> [spanning] -> left-bottom -> right-bottom
    """
    col_indices = sorted(sorted_columns.keys())
    sorted_spanning = _ysort(spanning)
    col_ptrs: Dict[int, int] = {i: 0 for i in col_indices}
    result: List[ReconciledBlock] = []

    def emit_until(y_limit: float) -> None:
        """Emit per-column blocks with y0 < y_limit, left->right by column."""
        for ci in col_indices:
            col = sorted_columns[ci]
            ptr = col_ptrs[ci]
            while ptr < len(col) and col[ptr].bbox.y0 < y_limit:
                result.append(col[ptr])
                ptr += 1
            col_ptrs[ci] = ptr

    for sb in sorted_spanning:
        emit_until(sb.bbox.y0)
        result.append(sb)

    emit_until(float("inf"))

    return result


# ─── Public API ───────────────────────────────────────────────────────────────


class XYCutSequencer:
    """
    Phase 5: Deterministic Reading-Order Reconstruction.

    Implements an XY-Cut style column detection algorithm with:
    - Gutter-based column splitting via X-axis projection.
    - Spanning block detection and vertical insertion.
    - Ping-pong corruption detection with Y-sort fallback.
    - Explicit ambiguity flags and confidence scores.
    - Full preservation of all Phase 1–4 evidence.

    This class is stateless. Each call to sequence() is fully independent.

    It does NOT:
    - Run OCR (Phase 4).
    - Map text to blocks (Phase 3).
    - Parse table cell structure (Phase 6).
    - Link figures to captions (Phase 7).
    - Modify final_text or any Phase 4 evidence.
    """

    def sequence(self, reconciled_doc: ReconciledDocument) -> OrderedDocument:
        """
        Assign reading order to every block in the document.

        Args:
            reconciled_doc: Phase 4 output (ReconciledDocument).

        Returns:
            OrderedDocument with reading_order_index assigned to every block.
        """
        ordered_pages: List[OrderedPage] = []

        for reconciled_page in reconciled_doc.pages:
            try:
                ordered_page = _sequence_page(reconciled_page)
            except Exception as exc:
                # A sequencing failure on page N must not abort the document.
                # Degrade to a raw Y-sort with ambiguous=True and continue.
                logger.error(
                    "Sequencer failed on page %d: %s — applying emergency Y-sort.",
                    reconciled_page.page_number, exc,
                )
                ordered_page = _emergency_ysort_page(reconciled_page, str(exc))
            ordered_pages.append(ordered_page)

        total_ambiguous = sum(1 for p in ordered_pages if p.reading_order_ambiguous)
        logger.info(
            "Phase 5 complete: %d pages, %d ambiguous.",
            len(ordered_pages), total_ambiguous,
        )

        return OrderedDocument(
            filename=reconciled_doc.filename,
            total_pages=len(ordered_pages),
            render_dpi=reconciled_doc.render_dpi,
            pages=ordered_pages,
        )


def _emergency_ysort_page(
    reconciled_page: ReconciledPage,
    error_message: str,
) -> OrderedPage:
    """
    Emergency fallback: assign reading order by pure Y-sort.
    Used only when _sequence_page() raises an unexpected exception.
    Every block is flagged with an ordering_warning.
    """
    sorted_blocks = _ysort(reconciled_page.blocks)
    ordered_blocks: List[OrderedBlock] = []
    for idx, rb in enumerate(sorted_blocks):
        ob = OrderedBlock.from_reconciled_block(rb)
        ob.reading_order_index = idx
        ob.ordering_warnings.append(
            f"Emergency Y-sort fallback due to sequencer error: {error_message}"
        )
        ordered_blocks.append(ob)

    reason = f"Sequencer error — emergency Y-sort applied: {error_message}"
    page_review_reason = (
        (reconciled_page.page_review_reason + " | " + reason)
        if reconciled_page.page_review_reason
        else reason
    )

    return OrderedPage(
        page_number=reconciled_page.page_number,
        blocks=ordered_blocks,
        orphan_spans=reconciled_page.orphan_spans,
        render_width_px=reconciled_page.render_width_px,
        render_height_px=reconciled_page.render_height_px,
        render_dpi=reconciled_page.render_dpi,
        page_needs_review=True,
        page_review_reason=page_review_reason,
        page_ocr_triggered=reconciled_page.page_ocr_triggered,
        reading_order_ambiguous=True,
        ordering_confidence=_CONF_AMBIGUOUS_FALLBACK,
        ordering_warnings=[reason],
    )
