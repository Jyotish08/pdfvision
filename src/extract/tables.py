from __future__ import annotations

import logging
import re
import statistics
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.schemas.core import BoundingBox
from src.schemas.layout import BlockType
from src.schemas.ordering import OrderedBlock, OrderedDocument, OrderedPage
from src.schemas.tables import TableBlock, TableCell, TableDocument, TablePage, TableStructure

logger = logging.getLogger(__name__)


_EPS = 1e-6
_MIN_TABLE_ROWS = 2
_MIN_TABLE_COLS = 2
_ASSIGN_OVERLAP_RATIO = 0.15
_MAX_CELL_OVERLAP_RATIO = 0.05
_MAX_ORPHAN_RATIO = 0.2
_MIN_MATRIX_COVERAGE = 0.6
_LINE_DEDUP_TOLERANCE = 4.0
_NESTED_CONTAINMENT_RATIO = 0.9

_VECTOR_LINE_RE = re.compile(
    r"vector_line:(?P<axis>[vh]):(?P<a>-?\d+(?:\.\d+)?):(?P<b>-?\d+(?:\.\d+)?):(?P<c>-?\d+(?:\.\d+)?)"
)


@dataclass(frozen=True)
class _TextUnit:
    text: str
    bbox: BoundingBox
    source: str


@dataclass(frozen=True)
class _LineDef:
    axis: str
    a: float
    b: float
    c: float


@dataclass
class _CandidateCell:
    text_parts: List[str]
    x0: float
    y0: float
    x1: float
    y1: float
    row_index: int
    col_index: int
    row_span: int
    col_span: int

    def add(self, text: str, bbox: BoundingBox) -> None:
        self.text_parts.append(text)
        self.x0 = min(self.x0, bbox.x0)
        self.y0 = min(self.y0, bbox.y0)
        self.x1 = max(self.x1, bbox.x1)
        self.y1 = max(self.y1, bbox.y1)

    def to_cell(self) -> TableCell:
        return TableCell(
            text=" ".join(t for t in self.text_parts if t.strip()).strip(),
            bbox=BoundingBox(x0=self.x0, y0=self.y0, x1=self.x1, y1=self.y1),
            row_index=self.row_index,
            col_index=self.col_index,
            row_span=self.row_span,
            col_span=self.col_span,
        )


def _bbox_area(b: BoundingBox) -> float:
    return max(0.0, b.x1 - b.x0) * max(0.0, b.y1 - b.y0)


def _intersection(a: BoundingBox, b: BoundingBox) -> float:
    x0 = max(a.x0, b.x0)
    y0 = max(a.y0, b.y0)
    x1 = min(a.x1, b.x1)
    y1 = min(a.y1, b.y1)
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _overlap_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _center_x(b: BoundingBox) -> float:
    return (b.x0 + b.x1) / 2.0


def _center_y(b: BoundingBox) -> float:
    return (b.y0 + b.y1) / 2.0


def _median(values: Sequence[float], default: float) -> float:
    if not values:
        return default
    return float(statistics.median(values))


def _sorted_unique(values: Iterable[float], tol: float) -> List[float]:
    vals = sorted(values)
    if not vals:
        return []
    out = [vals[0]]
    for v in vals[1:]:
        if abs(v - out[-1]) > tol:
            out.append(v)
        else:
            out[-1] = (out[-1] + v) / 2.0
    return out


def _collect_text_units(block: OrderedBlock) -> List[_TextUnit]:
    units: List[_TextUnit] = []

    use_ocr = block.text_source == "ocr" and len(block.ocr_spans) > 0
    if use_ocr:
        for s in block.ocr_spans:
            t = s.text.strip()
            if t:
                units.append(_TextUnit(text=t, bbox=s.bbox, source="ocr"))
    elif len(block.text_spans) > 0:
        for s in block.text_spans:
            t = s.text.strip()
            if t:
                units.append(_TextUnit(text=t, bbox=s.bbox, source="digital"))
    else:
        for s in block.ocr_spans:
            t = s.text.strip()
            if t:
                units.append(_TextUnit(text=t, bbox=s.bbox, source="ocr"))

    units.sort(key=lambda u: (u.bbox.y0, u.bbox.x0))
    return units


def _detect_nested_units(units: List[_TextUnit]) -> bool:
    for i in range(len(units)):
        a = units[i].bbox
        a_area = _bbox_area(a)
        if a_area <= _EPS:
            continue
        for j in range(len(units)):
            if i == j:
                continue
            b = units[j].bbox
            b_area = _bbox_area(b)
            if b_area <= _EPS:
                continue
            inter = _intersection(a, b)
            if inter / b_area >= _NESTED_CONTAINMENT_RATIO and a_area >= b_area * 4.0:
                return True
    return False


def _parse_vector_lines(block: OrderedBlock) -> List[_LineDef]:
    raw: List[str] = []
    raw.extend(block.mapping_warnings)
    raw.extend(block.reconciliation_warnings)
    raw.extend(block.ordering_warnings)

    out: List[_LineDef] = []
    for message in raw:
        m = _VECTOR_LINE_RE.search(message)
        if m is None:
            continue
        out.append(
            _LineDef(
                axis=m.group("axis"),
                a=float(m.group("a")),
                b=float(m.group("b")),
                c=float(m.group("c")),
            )
        )
    return out


def _assign_interval_span(
    start: float,
    end: float,
    intervals: List[Tuple[float, float]],
) -> Optional[Tuple[int, int]]:
    width = max(end - start, _EPS)
    covered: List[int] = []
    for idx, (i0, i1) in enumerate(intervals):
        ov = _overlap_1d(start, end, i0, i1)
        if (ov / width) >= _ASSIGN_OVERLAP_RATIO:
            covered.append(idx)
    if not covered:
        return None
    return covered[0], covered[-1]


def _build_cells_from_units(
    units: List[_TextUnit],
    row_intervals: List[Tuple[float, float]],
    col_intervals: List[Tuple[float, float]],
) -> Tuple[List[TableCell], int]:
    grouped: Dict[Tuple[int, int, int, int], _CandidateCell] = {}
    orphan_count = 0

    for u in units:
        col_span = _assign_interval_span(u.bbox.x0, u.bbox.x1, col_intervals)
        row_span = _assign_interval_span(u.bbox.y0, u.bbox.y1, row_intervals)
        if col_span is None or row_span is None:
            orphan_count += 1
            continue

        c0, c1 = col_span
        r0, r1 = row_span
        key = (r0, c0, r1, c1)
        if key not in grouped:
            grouped[key] = _CandidateCell(
                text_parts=[u.text],
                x0=u.bbox.x0,
                y0=u.bbox.y0,
                x1=u.bbox.x1,
                y1=u.bbox.y1,
                row_index=r0,
                col_index=c0,
                row_span=(r1 - r0 + 1),
                col_span=(c1 - c0 + 1),
            )
        else:
            grouped[key].add(u.text, u.bbox)

    cells = [grouped[k].to_cell() for k in sorted(grouped.keys())]
    return cells, orphan_count


def _validate_structure(
    num_rows: int,
    num_cols: int,
    cells: List[TableCell],
    orphan_count: int,
    total_units: int,
) -> Tuple[bool, List[str]]:
    warnings: List[str] = []

    if num_rows < _MIN_TABLE_ROWS or num_cols < _MIN_TABLE_COLS:
        warnings.append(
            f"Invalid grid size: rows={num_rows}, cols={num_cols}; minimum is "
            f"{_MIN_TABLE_ROWS}x{_MIN_TABLE_COLS}."
        )
        return False, warnings

    if len(cells) == 0:
        warnings.append("No cells reconstructed from detected table text.")
        return False, warnings

    occupancy = [[0 for _ in range(num_cols)] for _ in range(num_rows)]
    for c in cells:
        if c.row_index < 0 or c.col_index < 0:
            warnings.append("Cell index below zero.")
            return False, warnings
        if c.row_index + c.row_span > num_rows or c.col_index + c.col_span > num_cols:
            warnings.append("Cell span exceeds matrix bounds.")
            return False, warnings
        for r in range(c.row_index, c.row_index + c.row_span):
            for k in range(c.col_index, c.col_index + c.col_span):
                occupancy[r][k] += 1

    overlap_slots = sum(1 for r in range(num_rows) for c in range(num_cols) if occupancy[r][c] > 1)
    if overlap_slots > 0:
        ratio = overlap_slots / float(num_rows * num_cols)
        if ratio > _MAX_CELL_OVERLAP_RATIO:
            warnings.append(
                f"Overlapping cell coverage too high: {overlap_slots} overlapping slots."
            )
            return False, warnings

    orphan_ratio = (orphan_count / float(total_units)) if total_units > 0 else 1.0
    if orphan_ratio > _MAX_ORPHAN_RATIO:
        warnings.append(
            f"Orphan text ratio too high: orphan_ratio={orphan_ratio:.2f}, maximum={_MAX_ORPHAN_RATIO:.2f}."
        )
        return False, warnings

    filled = sum(1 for r in range(num_rows) for c in range(num_cols) if occupancy[r][c] > 0)
    coverage = filled / float(num_rows * num_cols)
    if coverage < _MIN_MATRIX_COVERAGE:
        warnings.append(
            f"Matrix coverage too sparse: coverage={coverage:.2f}, minimum={_MIN_MATRIX_COVERAGE:.2f}."
        )
        return False, warnings

    row_has_value = [any(occupancy[r][c] > 0 for c in range(num_cols)) for r in range(num_rows)]
    col_has_value = [any(occupancy[r][c] > 0 for r in range(num_rows)) for c in range(num_cols)]
    if not all(row_has_value):
        warnings.append("At least one reconstructed row has no occupied cells.")
        return False, warnings
    if not all(col_has_value):
        warnings.append("At least one reconstructed column has no occupied cells.")
        return False, warnings

    return True, warnings


def _confidence(is_bordered: bool, orphan_count: int, total_units: int) -> float:
    orphan_ratio = (orphan_count / float(total_units)) if total_units > 0 else 1.0
    base = 0.95 if is_bordered else 0.85
    score = max(0.0, min(1.0, base - (orphan_ratio * 0.5)))
    return score


def _reconstruct_from_lines(
    block: OrderedBlock,
    units: List[_TextUnit],
) -> Tuple[Optional[TableStructure], List[str]]:
    warnings: List[str] = []
    lines = _parse_vector_lines(block)
    if not lines:
        return None, ["No vector lines available for bordered-grid reconstruction."]

    vlines = _sorted_unique([ln.a for ln in lines if ln.axis == "v"], _LINE_DEDUP_TOLERANCE)
    hlines = _sorted_unique([ln.a for ln in lines if ln.axis == "h"], _LINE_DEDUP_TOLERANCE)

    if len(vlines) < 3 or len(hlines) < 3:
        return None, ["Insufficient vector lines for a valid bordered grid."]

    if not (block.bbox.x0 <= vlines[0] <= block.bbox.x1 and block.bbox.x0 <= vlines[-1] <= block.bbox.x1):
        return None, ["Vector vertical lines are outside table block bounds."]
    if not (block.bbox.y0 <= hlines[0] <= block.bbox.y1 and block.bbox.y0 <= hlines[-1] <= block.bbox.y1):
        return None, ["Vector horizontal lines are outside table block bounds."]

    col_intervals = [(vlines[i], vlines[i + 1]) for i in range(len(vlines) - 1)]
    row_intervals = [(hlines[i], hlines[i + 1]) for i in range(len(hlines) - 1)]
    num_cols = len(col_intervals)
    num_rows = len(row_intervals)

    cells, orphan_count = _build_cells_from_units(units, row_intervals, col_intervals)
    ok, val_warnings = _validate_structure(num_rows, num_cols, cells, orphan_count, len(units))
    warnings.extend(val_warnings)
    if not ok:
        return None, warnings

    return (
        TableStructure(
            num_rows=num_rows,
            num_cols=num_cols,
            cells=cells,
            is_bordered=True,
            table_confidence=_confidence(True, orphan_count, len(units)),
        ),
        warnings,
    )


def _row_clusters(units: List[_TextUnit]) -> List[List[_TextUnit]]:
    if not units:
        return []
    heights = [max(1.0, u.bbox.y1 - u.bbox.y0) for u in units]
    row_tol = max(6.0, _median(heights, 8.0) * 0.7)

    clusters: List[List[_TextUnit]] = []
    centers: List[float] = []
    for u in sorted(units, key=lambda x: (_center_y(x.bbox), x.bbox.x0)):
        cy = _center_y(u.bbox)
        if not clusters:
            clusters.append([u])
            centers.append(cy)
            continue
        if abs(cy - centers[-1]) <= row_tol:
            clusters[-1].append(u)
            n = len(clusters[-1])
            centers[-1] = ((centers[-1] * (n - 1)) + cy) / n
        else:
            clusters.append([u])
            centers.append(cy)
    return clusters


def _merge_row_segments(row_units: List[_TextUnit]) -> List[_TextUnit]:
    sorted_row = sorted(row_units, key=lambda u: u.bbox.x0)
    if not sorted_row:
        return []

    widths = [max(1.0, u.bbox.x1 - u.bbox.x0) for u in sorted_row]
    gap_tol = max(8.0, _median(widths, 20.0) * 0.5)

    merged: List[_TextUnit] = []
    cur = sorted_row[0]
    for nxt in sorted_row[1:]:
        gap = nxt.bbox.x0 - cur.bbox.x1
        if gap <= gap_tol:
            joiner = "" if (cur.text.endswith(".") or nxt.text.startswith(".")) else " "
            cur = _TextUnit(
                text=(cur.text + joiner + nxt.text).strip(),
                bbox=BoundingBox(
                    x0=min(cur.bbox.x0, nxt.bbox.x0),
                    y0=min(cur.bbox.y0, nxt.bbox.y0),
                    x1=max(cur.bbox.x1, nxt.bbox.x1),
                    y1=max(cur.bbox.y1, nxt.bbox.y1),
                ),
                source=cur.source,
            )
        else:
            merged.append(cur)
            cur = nxt
    merged.append(cur)
    return merged


def _build_row_intervals(block_bbox: BoundingBox, row_groups: List[List[_TextUnit]]) -> List[Tuple[float, float]]:
    centers = [_median([_center_y(u.bbox) for u in grp], block_bbox.y0) for grp in row_groups]
    if not centers:
        return []
    centers = sorted(centers)
    boundaries = [block_bbox.y0]
    for i in range(len(centers) - 1):
        boundaries.append((centers[i] + centers[i + 1]) / 2.0)
    boundaries.append(block_bbox.y1)
    return [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]


def _build_col_intervals_from_anchor_rows(row_segments: List[List[_TextUnit]]) -> Optional[List[Tuple[float, float]]]:
    if not row_segments:
        return None
    num_cols = max(len(r) for r in row_segments)
    if num_cols < _MIN_TABLE_COLS:
        return None

    anchors = [r for r in row_segments if len(r) == num_cols]
    if not anchors:
        return None

    intervals: List[Tuple[float, float]] = []
    for col_idx in range(num_cols):
        starts = [row[col_idx].bbox.x0 for row in anchors]
        ends = [row[col_idx].bbox.x1 for row in anchors]
        x0 = _median(starts, 0.0)
        x1 = _median(ends, x0 + 1.0)
        if x1 <= x0 + _EPS:
            return None
        intervals.append((x0, x1))

    for i in range(len(intervals) - 1):
        a0, a1 = intervals[i]
        b0, b1 = intervals[i + 1]
        ov = _overlap_1d(a0, a1, b0, b1)
        if ov > min(a1 - a0, b1 - b0) * 0.2:
            return None
    return intervals


def _reconstruct_from_whitespace(
    block: OrderedBlock,
    units: List[_TextUnit],
) -> Tuple[Optional[TableStructure], List[str]]:
    warnings: List[str] = []
    row_groups = _row_clusters(units)
    if len(row_groups) < _MIN_TABLE_ROWS:
        return None, ["Whitespace projection found fewer than 2 rows."]

    row_segments = [_merge_row_segments(grp) for grp in row_groups]
    col_intervals = _build_col_intervals_from_anchor_rows(row_segments)
    if col_intervals is None:
        return None, ["Could not derive consistent columns from whitespace projection."]

    row_intervals = _build_row_intervals(block.bbox, row_groups)
    if len(row_intervals) < _MIN_TABLE_ROWS:
        return None, ["Could not derive consistent row intervals from whitespace projection."]

    cells, orphan_count = _build_cells_from_units(units, row_intervals, col_intervals)
    ok, val_warnings = _validate_structure(
        len(row_intervals),
        len(col_intervals),
        cells,
        orphan_count,
        len(units),
    )
    warnings.extend(val_warnings)
    if not ok:
        return None, warnings

    return (
        TableStructure(
            num_rows=len(row_intervals),
            num_cols=len(col_intervals),
            cells=cells,
            is_bordered=False,
            table_confidence=_confidence(False, orphan_count, len(units)),
        ),
        warnings,
    )


def _reconstruct_table_structure(block: OrderedBlock) -> Tuple[Optional[TableStructure], List[str], bool]:
    units = _collect_text_units(block)
    warnings: List[str] = []

    if len(units) == 0:
        return None, ["No table text units available for reconstruction."], True

    if _detect_nested_units(units):
        return None, ["Nested/contained text geometry detected; table structure is ambiguous."], True

    has_vector_lines = len(_parse_vector_lines(block)) > 0
    line_structure, line_warnings = _reconstruct_from_lines(block, units)
    if line_structure is not None:
        return line_structure, line_warnings, False
    warnings.extend(line_warnings)
    if has_vector_lines:
        # Contract: whitespace projection is only used when explicit lines are absent.
        return None, warnings, True

    whitespace_structure, ws_warnings = _reconstruct_from_whitespace(block, units)
    if whitespace_structure is not None:
        return whitespace_structure, warnings + ws_warnings, False
    warnings.extend(ws_warnings)

    return None, warnings, True


def _process_table_block(block: OrderedBlock) -> TableBlock:
    out = TableBlock.from_ordered_block(block)

    if block.block_type != BlockType.TABLE:
        return out

    structure, warnings, downgrade = _reconstruct_table_structure(block)
    out.table_warnings.extend(warnings)
    if downgrade or structure is None:
        out.table_structure = None
        out.downgraded_to_text = True
        if not any("downgrade" in w.lower() for w in out.table_warnings):
            out.table_warnings.append(
                "Downgraded to text: table structure validation failed or remained ambiguous."
            )
        logger.warning(
            "Table block %s on page %d downgraded. Reasons: %s",
            out.block_id,
            out.page_number,
            " | ".join(out.table_warnings),
        )
        return out

    out.table_structure = structure
    out.downgraded_to_text = False
    return out


def _process_page(page: OrderedPage) -> TablePage:
    table_blocks = [_process_table_block(b) for b in sorted(page.blocks, key=lambda x: x.reading_order_index)]
    table_page = TablePage.from_ordered_page(page, table_blocks)
    return table_page


class TableStructureReconstructor:
    """
    Phase 6 deterministic table reconstruction engine.
    Consumes Phase 5 OrderedDocument and emits TableDocument.
    """

    def reconstruct(self, ordered_doc: OrderedDocument) -> TableDocument:
        pages: List[TablePage] = []
        for page in ordered_doc.pages:
            pages.append(_process_page(page))

        return TableDocument(
            filename=ordered_doc.filename,
            total_pages=len(pages),
            render_dpi=ordered_doc.render_dpi,
            pages=pages,
        )
