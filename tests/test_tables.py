from __future__ import annotations

from typing import List, Optional

from src.extract.tables import TableStructureReconstructor
from src.schemas.core import BoundingBox, TextSpan
from src.schemas.layout import BlockType, DetectionSource
from src.schemas.ordering import OrderedBlock, OrderedDocument, OrderedPage


def make_bbox(x0: float, y0: float, x1: float, y1: float) -> BoundingBox:
    return BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


def make_span(text: str, x0: float, y0: float, x1: float, y1: float, page: int = 1) -> TextSpan:
    return TextSpan(text=text, bbox=make_bbox(x0, y0, x1, y1), page_number=page)


def make_ordered_block(
    block_id: str,
    block_type: BlockType,
    bbox: BoundingBox,
    spans: Optional[List[TextSpan]] = None,
    page: int = 1,
    mapping_warnings: Optional[List[str]] = None,
    final_text: Optional[str] = None,
) -> OrderedBlock:
    spans = spans or []
    if final_text is None:
        final_text = " ".join(s.text for s in spans).strip() or None
    return OrderedBlock(
        block_id=block_id,
        block_type=block_type,
        bbox=bbox,
        page_number=page,
        confidence=0.95,
        detection_source=DetectionSource.SURYA,
        text_spans=spans,
        extracted_text=final_text,
        mapping_warnings=mapping_warnings or [],
        final_text=final_text,
        text_source="digital" if final_text else "none",
        reading_order_index=0,
    )


def make_page(blocks: List[OrderedBlock], page: int = 1) -> OrderedPage:
    for idx, b in enumerate(blocks):
        b.reading_order_index = idx
    return OrderedPage(
        page_number=page,
        blocks=blocks,
        orphan_spans=[],
        render_width_px=1000,
        render_height_px=1400,
        render_dpi=150,
    )


def make_doc(pages: List[OrderedPage]) -> OrderedDocument:
    return OrderedDocument(
        filename="tables.pdf",
        total_pages=len(pages),
        render_dpi=150,
        pages=pages,
    )


def _first_table_block(table_doc):
    for p in table_doc.pages:
        for b in p.blocks:
            if b.block_type == BlockType.TABLE:
                return b
    raise AssertionError("No table block found")


def test_clean_bordered_table():
    bbox = make_bbox(100, 100, 900, 700)
    spans = [
        make_span("A1", 140, 140, 250, 220),
        make_span("A2", 560, 140, 680, 220),
        make_span("B1", 140, 420, 250, 520),
        make_span("B2", 560, 420, 680, 520),
    ]
    warnings = [
        "vector_line:v:100:100:700",
        "vector_line:v:500:100:700",
        "vector_line:v:900:100:700",
        "vector_line:h:100:100:900",
        "vector_line:h:350:100:900",
        "vector_line:h:700:100:900",
    ]
    table = make_ordered_block("p1_b0000", BlockType.TABLE, bbox, spans=spans, mapping_warnings=warnings)
    doc = make_doc([make_page([table])])
    out = TableStructureReconstructor().reconstruct(doc)
    tb = _first_table_block(out)

    assert tb.downgraded_to_text is False
    assert tb.table_structure is not None
    assert tb.table_structure.is_bordered is True
    assert tb.table_structure.num_rows == 2
    assert tb.table_structure.num_cols == 2
    assert len(tb.table_structure.cells) == 4


def test_clean_borderless_table():
    bbox = make_bbox(100, 100, 900, 700)
    spans = [
        make_span("R1C1", 120, 130, 260, 180),
        make_span("R1C2", 380, 130, 520, 180),
        make_span("R1C3", 700, 130, 840, 180),
        make_span("R2C1", 120, 280, 260, 330),
        make_span("R2C2", 380, 280, 520, 330),
        make_span("R2C3", 700, 280, 840, 330),
        make_span("R3C1", 120, 430, 260, 480),
        make_span("R3C2", 380, 430, 520, 480),
        make_span("R3C3", 700, 430, 840, 480),
    ]
    table = make_ordered_block("p1_b0000", BlockType.TABLE, bbox, spans=spans)
    doc = make_doc([make_page([table])])
    out = TableStructureReconstructor().reconstruct(doc)
    tb = _first_table_block(out)

    assert tb.downgraded_to_text is False
    assert tb.table_structure is not None
    assert tb.table_structure.is_bordered is False
    assert tb.table_structure.num_rows == 3
    assert tb.table_structure.num_cols == 3


def test_merged_header_cell():
    bbox = make_bbox(100, 100, 900, 700)
    spans = [
        make_span("HEADER", 140, 120, 860, 190),
        make_span("L1", 130, 300, 420, 360),
        make_span("R1", 580, 300, 860, 360),
        make_span("L2", 130, 460, 420, 520),
        make_span("R2", 580, 460, 860, 520),
    ]
    table = make_ordered_block("p1_b0000", BlockType.TABLE, bbox, spans=spans)
    doc = make_doc([make_page([table])])
    out = TableStructureReconstructor().reconstruct(doc)
    tb = _first_table_block(out)

    assert tb.downgraded_to_text is False
    assert tb.table_structure is not None
    merged = [c for c in tb.table_structure.cells if c.row_index == 0 and c.col_index == 0]
    assert len(merged) == 1
    assert merged[0].col_span == 2


def test_malformed_table_downgrades():
    bbox = make_bbox(100, 100, 900, 700)
    spans = [
        make_span("Only1", 120, 130, 260, 180),
        make_span("Only2", 500, 130, 640, 180),
    ]
    table = make_ordered_block("p1_b0000", BlockType.TABLE, bbox, spans=spans)
    doc = make_doc([make_page([table])])
    out = TableStructureReconstructor().reconstruct(doc)
    tb = _first_table_block(out)

    assert tb.downgraded_to_text is True
    assert tb.table_structure is None
    assert any("downgraded" in w.lower() for w in tb.table_warnings)


def test_nested_table_downgrades():
    bbox = make_bbox(100, 100, 900, 700)
    spans = [
        make_span("Outer", 120, 120, 880, 680),
        make_span("Inner1", 180, 220, 320, 280),
        make_span("Inner2", 520, 220, 680, 280),
        make_span("Inner3", 180, 420, 320, 480),
        make_span("Inner4", 520, 420, 680, 480),
    ]
    table = make_ordered_block("p1_b0000", BlockType.TABLE, bbox, spans=spans)
    doc = make_doc([make_page([table])])
    out = TableStructureReconstructor().reconstruct(doc)
    tb = _first_table_block(out)

    assert tb.downgraded_to_text is True
    assert tb.table_structure is None
    assert any("nested" in w.lower() for w in tb.table_warnings)


def test_financial_table_with_dot_leaders():
    bbox = make_bbox(100, 100, 950, 760)
    spans = [
        make_span("Revenue", 110, 130, 250, 180),
        make_span("..........", 370, 130, 650, 180),
        make_span("1200", 760, 130, 860, 180),
        make_span("Expenses", 110, 270, 260, 320),
        make_span("..........", 370, 270, 650, 320),
        make_span("900", 770, 270, 850, 320),
        make_span("Profit", 110, 410, 220, 460),
        make_span("..........", 370, 410, 650, 460),
        make_span("300", 780, 410, 850, 460),
    ]
    table = make_ordered_block("p1_b0000", BlockType.TABLE, bbox, spans=spans)
    doc = make_doc([make_page([table])])
    out = TableStructureReconstructor().reconstruct(doc)
    tb = _first_table_block(out)

    assert tb.downgraded_to_text is False
    assert tb.table_structure is not None
    assert tb.table_structure.num_rows == 3
    assert tb.table_structure.num_cols == 3


def test_orphan_threshold_triggers_downgrade():
    bbox = make_bbox(100, 50, 900, 750)
    spans = [
        make_span("A1", 150, 150, 260, 220),
        make_span("A2", 560, 150, 680, 220),
        make_span("ORPHAN1", 130, 70, 240, 95),
        make_span("ORPHAN2", 560, 720, 710, 740),
    ]
    warnings = [
        "vector_line:v:100:100:700",
        "vector_line:v:500:100:700",
        "vector_line:v:900:100:700",
        "vector_line:h:100:100:900",
        "vector_line:h:350:100:900",
        "vector_line:h:700:100:900",
    ]
    table = make_ordered_block("p1_b0000", BlockType.TABLE, bbox, spans=spans, mapping_warnings=warnings)
    doc = make_doc([make_page([table])])
    out = TableStructureReconstructor().reconstruct(doc)
    tb = _first_table_block(out)

    assert tb.downgraded_to_text is True
    assert tb.table_structure is None
    assert any("orphan" in w.lower() for w in tb.table_warnings)


def test_deterministic_repeated_runs():
    bbox = make_bbox(100, 100, 900, 700)
    spans = [
        make_span("R1C1", 120, 130, 260, 180),
        make_span("R1C2", 380, 130, 520, 180),
        make_span("R2C1", 120, 280, 260, 330),
        make_span("R2C2", 380, 280, 520, 330),
    ]
    table = make_ordered_block("p1_b0000", BlockType.TABLE, bbox, spans=spans)
    text = make_ordered_block(
        "p1_b0001",
        BlockType.TEXT,
        make_bbox(50, 760, 950, 900),
        spans=[make_span("Narrative", 70, 780, 260, 840)],
    )
    doc = make_doc([make_page([table, text])])

    recon = TableStructureReconstructor()
    out_a = recon.reconstruct(doc)
    out_b = recon.reconstruct(doc)
    assert out_a.model_dump() == out_b.model_dump()
