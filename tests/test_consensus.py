from __future__ import annotations

from typing import List, Optional

from src.schemas.core import BoundingBox, TextSpan
from src.schemas.layout import BlockType, DetectionSource
from src.schemas.linking import LinkedBlock, LinkedDocument, LinkedPage
from src.verify.consensus import ConsensusVerifier


def make_bbox(x0: float, y0: float, x1: float, y1: float) -> BoundingBox:
    return BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


def make_span(text: str, x0: float, y0: float, x1: float, y1: float, page: int = 1) -> TextSpan:
    return TextSpan(text=text, bbox=make_bbox(x0, y0, x1, y1), page_number=page)


def make_block(
    block_id: str,
    block_type: BlockType,
    bbox: BoundingBox,
    page: int = 1,
    reading_order_index: int = 0,
    final_text: Optional[str] = None,
    text_source: str = "digital",
    linked_caption_id: Optional[str] = None,
    linked_figure_id: Optional[str] = None,
    is_decorative: bool = False,
    downgraded_to_text: bool = False,
    link_warnings: Optional[List[str]] = None,
    text_spans: Optional[List[TextSpan]] = None,
) -> LinkedBlock:
    return LinkedBlock(
        block_id=block_id,
        block_type=block_type,
        bbox=bbox,
        page_number=page,
        confidence=0.95,
        detection_source=DetectionSource.SURYA,
        final_text=final_text,
        extracted_text=final_text,
        text_source=text_source,
        reading_order_index=reading_order_index,
        linked_caption_id=linked_caption_id,
        linked_figure_id=linked_figure_id,
        is_decorative=is_decorative,
        downgraded_to_text=downgraded_to_text,
        link_warnings=link_warnings or [],
        text_spans=text_spans or [],
    )


def make_page(
    blocks: List[LinkedBlock],
    page_number: int = 1,
    orphan_spans: Optional[List[TextSpan]] = None,
    reading_order_ambiguous: bool = False,
) -> LinkedPage:
    return LinkedPage(
        page_number=page_number,
        blocks=blocks,
        orphan_spans=orphan_spans or [],
        render_width_px=1000,
        render_height_px=1400,
        render_dpi=150,
        reading_order_ambiguous=reading_order_ambiguous,
    )


def make_doc(pages: List[LinkedPage]) -> LinkedDocument:
    return LinkedDocument(
        filename="verify.pdf",
        total_pages=len(pages),
        render_dpi=150,
        pages=pages,
    )


def _codes(items) -> List[str]:
    return sorted(c.code for c in items)


def _get_block(page, block_id: str):
    for b in page.blocks:
        if b.block_id == block_id:
            return b
    raise AssertionError(f"Missing block {block_id}")


def test_perfect_clean_page():
    b1 = make_block("b1", BlockType.TITLE, make_bbox(80, 80, 920, 140), reading_order_index=0, final_text="Title")
    b2 = make_block("b2", BlockType.TEXT, make_bbox(90, 170, 930, 260), reading_order_index=1, final_text="Clean text")
    page = make_page([b1, b2])
    out = ConsensusVerifier().verify(make_doc([page]))
    vp = out.pages[0]

    assert vp.needs_review is False
    assert vp.page_confidence == 1.0
    assert vp.page_contradictions == []
    assert all(b.is_safe for b in vp.blocks)
    assert all(b.block_confidence == 1.0 for b in vp.blocks)


def test_orphan_disaster():
    b1 = make_block(
        "b1",
        BlockType.TEXT,
        make_bbox(90, 100, 930, 220),
        reading_order_index=0,
        final_text="tiny",
        text_spans=[make_span("tiny", 10, 10, 20, 20)],
    )
    orphan = [make_span("orph", 0, 0, 1000, 1000)]
    page = make_page([b1], orphan_spans=orphan)
    out = ConsensusVerifier().verify(make_doc([page]))
    vp = out.pages[0]

    assert "ORPHAN_SPAN_RATIO" in _codes(vp.page_contradictions)
    assert vp.needs_review is True
    assert vp.page_confidence < 1.0


def test_dense_figure_contradiction():
    fig = make_block(
        "f1",
        BlockType.FIGURE,
        make_bbox(100, 100, 300, 220),
        reading_order_index=0,
        final_text="X" * 140,
    )
    page = make_page([fig])
    out = ConsensusVerifier().verify(make_doc([page]))
    vb = _get_block(out.pages[0], "f1")

    assert "FIGURE_TEXT_DENSITY" in _codes(vb.contradictions)
    assert vb.is_safe is False
    assert vb.block_confidence < 1.0


def test_zigzag_reading_order_contradiction():
    blocks = [
        make_block("l1", BlockType.TEXT, make_bbox(60, 100, 260, 180), reading_order_index=0, final_text="a"),
        make_block("r1", BlockType.TEXT, make_bbox(760, 200, 960, 280), reading_order_index=1, final_text="b"),
        make_block("l2", BlockType.TEXT, make_bbox(50, 300, 250, 380), reading_order_index=2, final_text="c"),
        make_block("r2", BlockType.TEXT, make_bbox(750, 400, 950, 480), reading_order_index=3, final_text="d"),
    ]
    page = make_page(blocks)
    out = ConsensusVerifier().verify(make_doc([page]))
    vp = out.pages[0]

    codes = _codes(vp.page_contradictions)
    assert "READING_ORDER_PINGPONG" in codes
    assert vp.needs_review is True


def test_weak_figure_caption_link():
    fig = make_block(
        "f1",
        BlockType.FIGURE,
        make_bbox(100, 100, 500, 300),
        reading_order_index=0,
        final_text=None,
        linked_caption_id="c1",
    )
    cap = make_block(
        "c1",
        BlockType.CAPTION,
        make_bbox(110, 500, 490, 560),
        reading_order_index=1,
        final_text="Figure 1",
        linked_figure_id="f1",
    )
    page = make_page([fig, cap])
    out = ConsensusVerifier().verify(make_doc([page]))
    vb = _get_block(out.pages[0], "f1")

    assert "WEAK_FIGURE_CAPTION_LINK" in _codes(vb.contradictions)
    assert vb.is_safe is True


def test_ocr_heavy_page():
    b1 = make_block("b1", BlockType.TEXT, make_bbox(90, 100, 930, 220), reading_order_index=0, final_text="A" * 200, text_source="ocr")
    b2 = make_block("b2", BlockType.TEXT, make_bbox(90, 240, 930, 360), reading_order_index=1, final_text="B" * 150, text_source="ocr")
    page = make_page([b1, b2])
    out = ConsensusVerifier().verify(make_doc([page]))
    vp = out.pages[0]

    assert "OCR_RELIANCE_CRITICAL" in _codes(vp.page_contradictions)
    assert vp.needs_review is True


def test_downgraded_table_warning_and_no_repair():
    tbl = make_block(
        "t1",
        BlockType.TABLE,
        make_bbox(80, 120, 900, 620),
        reading_order_index=0,
        final_text="table text",
        downgraded_to_text=True,
    )
    page = make_page([tbl])
    doc = make_doc([page])
    out = ConsensusVerifier().verify(doc)
    vb = _get_block(out.pages[0], "t1")

    assert "TABLE_DOWNGRADED" in _codes(vb.contradictions)
    assert vb.is_safe is True
    # No repair mutation
    assert vb.downgraded_to_text is True
    assert vb.final_text == "table text"


def test_deterministic_repeated_runs():
    fig = make_block(
        "f1",
        BlockType.FIGURE,
        make_bbox(100, 100, 300, 220),
        reading_order_index=0,
        final_text="X" * 140,
    )
    doc = make_doc([make_page([fig])])
    verifier = ConsensusVerifier()
    out_a = verifier.verify(doc)
    out_b = verifier.verify(doc)
    assert out_a.model_dump() == out_b.model_dump()
