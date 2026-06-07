from __future__ import annotations

from typing import List, Optional

from src.extract.linker import FigureCaptionLinker
from src.schemas.core import BoundingBox
from src.schemas.layout import BlockType, DetectionSource
from src.schemas.tables import TableBlock, TableDocument, TablePage


def make_bbox(x0: float, y0: float, x1: float, y1: float) -> BoundingBox:
    return BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


def make_block(
    block_id: str,
    block_type: BlockType,
    bbox: BoundingBox,
    page: int = 1,
    reading_order_index: int = 0,
    final_text: Optional[str] = None,
) -> TableBlock:
    return TableBlock(
        block_id=block_id,
        block_type=block_type,
        bbox=bbox,
        page_number=page,
        confidence=0.95,
        detection_source=DetectionSource.SURYA,
        final_text=final_text,
        extracted_text=final_text,
        text_source="digital" if final_text else "none",
        reading_order_index=reading_order_index,
    )


def make_page(blocks: List[TableBlock], page_number: int = 1) -> TablePage:
    return TablePage(
        page_number=page_number,
        blocks=blocks,
        orphan_spans=[],
        render_width_px=1000,
        render_height_px=1400,
        render_dpi=150,
    )


def make_doc(pages: List[TablePage]) -> TableDocument:
    return TableDocument(
        filename="phase7.pdf",
        total_pages=len(pages),
        render_dpi=150,
        pages=pages,
    )


def _block(linked_doc, page_idx: int, block_id: str):
    page = linked_doc.pages[page_idx]
    for b in page.blocks:
        if b.block_id == block_id:
            return b
    raise AssertionError(f"Missing block {block_id}")


def test_figure_with_caption_below():
    fig = make_block("f1", BlockType.FIGURE, make_bbox(100, 100, 500, 400), reading_order_index=1)
    cap = make_block("c1", BlockType.CAPTION, make_bbox(110, 430, 480, 500), reading_order_index=2, final_text="Figure 1. Sample")
    doc = make_doc([make_page([fig, cap])])

    out = FigureCaptionLinker().link(doc)
    f = _block(out, 0, "f1")
    c = _block(out, 0, "c1")
    assert f.linked_caption_id == "c1"
    assert c.linked_figure_id == "f1"


def test_figure_with_caption_above():
    cap = make_block("c1", BlockType.CAPTION, make_bbox(110, 100, 480, 160), reading_order_index=1, final_text="Fig. 2 Details")
    fig = make_block("f1", BlockType.FIGURE, make_bbox(100, 190, 500, 480), reading_order_index=2)
    doc = make_doc([make_page([cap, fig])])

    out = FigureCaptionLinker().link(doc)
    assert _block(out, 0, "f1").linked_caption_id == "c1"
    assert _block(out, 0, "c1").linked_figure_id == "f1"


def test_logo_pruning():
    fig = make_block("logo", BlockType.FIGURE, make_bbox(50, 50, 80, 80), reading_order_index=1)
    cap = make_block("c1", BlockType.CAPTION, make_bbox(40, 90, 220, 130), reading_order_index=2, final_text="Figure 3 Logo")
    doc = make_doc([make_page([fig, cap])])

    out = FigureCaptionLinker().link(doc)
    f = _block(out, 0, "logo")
    assert f.is_decorative is True
    assert f.linked_caption_id is None


def test_distant_caption_rejection_and_no_body_text_link():
    fig = make_block("f1", BlockType.FIGURE, make_bbox(100, 100, 500, 380), reading_order_index=1)
    body = make_block(
        "t1",
        BlockType.TEXT,
        make_bbox(120, 420, 900, 520),
        reading_order_index=2,
        final_text="This paragraph discusses results and observations.",
    )
    far_cap = make_block(
        "c_far",
        BlockType.CAPTION,
        make_bbox(120, 760, 500, 830),
        reading_order_index=3,
        final_text="Figure 4. Far caption",
    )
    doc = make_doc([make_page([fig, body, far_cap])])

    out = FigureCaptionLinker().link(doc)
    f = _block(out, 0, "f1")
    assert f.linked_caption_id is None
    assert all(b.linked_figure_id is None for b in out.pages[0].blocks if b.block_id != "f1")


def test_multiple_figures_competing_for_one_caption():
    f1 = make_block("f1", BlockType.FIGURE, make_bbox(80, 100, 380, 350), reading_order_index=1)
    f2 = make_block("f2", BlockType.FIGURE, make_bbox(420, 100, 720, 350), reading_order_index=2)
    c = make_block("c1", BlockType.CAPTION, make_bbox(220, 380, 560, 450), reading_order_index=3, final_text="Figure 5 Shared")
    doc = make_doc([make_page([f1, f2, c])])

    out = FigureCaptionLinker().link(doc)
    assert _block(out, 0, "f1").linked_caption_id is None
    assert _block(out, 0, "f2").linked_caption_id is None
    assert _block(out, 0, "c1").linked_figure_id is None
    assert any("competition" in w.lower() for w in _block(out, 0, "f1").link_warnings)


def test_multi_panel_figure_ambiguity():
    fig = make_block("f1", BlockType.FIGURE, make_bbox(100, 200, 700, 560), reading_order_index=1)
    c_above = make_block("c1", BlockType.CAPTION, make_bbox(140, 130, 660, 180), reading_order_index=0, final_text="Figure 6A")
    c_below = make_block("c2", BlockType.CAPTION, make_bbox(140, 580, 660, 630), reading_order_index=2, final_text="Figure 6B")
    doc = make_doc([make_page([c_above, fig, c_below])])

    out = FigureCaptionLinker().link(doc)
    f = _block(out, 0, "f1")
    assert f.linked_caption_id is None
    assert any("ambiguous" in w.lower() for w in f.link_warnings)


def test_caption_split_blocks_anchor_first_line():
    fig = make_block("f1", BlockType.FIGURE, make_bbox(100, 100, 700, 400), reading_order_index=1)
    c_anchor = make_block(
        "c1",
        BlockType.CAPTION,
        make_bbox(120, 420, 680, 460),
        reading_order_index=2,
        final_text="Figure 7. Multi-line caption",
    )
    c_tail = make_block(
        "c2",
        BlockType.CAPTION,
        make_bbox(130, 468, 670, 500),
        reading_order_index=3,
        final_text="continued descriptive text",
    )
    doc = make_doc([make_page([fig, c_anchor, c_tail])])

    out = FigureCaptionLinker().link(doc)
    f = _block(out, 0, "f1")
    assert f.linked_caption_id == "c1"
    assert _block(out, 0, "c1").linked_figure_id == "f1"
    assert any("split" in w.lower() for w in f.link_warnings)


def test_decorative_large_image_not_linked():
    fig = make_block("bg", BlockType.FIGURE, make_bbox(0, 0, 1000, 1400), reading_order_index=1)
    cap = make_block("c1", BlockType.CAPTION, make_bbox(120, 420, 680, 470), reading_order_index=2, final_text="Figure 8")
    doc = make_doc([make_page([fig, cap])])

    out = FigureCaptionLinker().link(doc)
    f = _block(out, 0, "bg")
    assert f.is_decorative is True
    assert f.linked_caption_id is None


def test_no_cross_page_links():
    p1_fig = make_block("p1_f", BlockType.FIGURE, make_bbox(100, 100, 500, 400), page=1, reading_order_index=1)
    p2_cap = make_block(
        "p2_c",
        BlockType.CAPTION,
        make_bbox(110, 430, 500, 500),
        page=2,
        reading_order_index=1,
        final_text="Figure 9",
    )
    doc = make_doc([make_page([p1_fig], page_number=1), make_page([p2_cap], page_number=2)])

    out = FigureCaptionLinker().link(doc)
    assert _block(out, 0, "p1_f").linked_caption_id is None
    assert _block(out, 1, "p2_c").linked_figure_id is None


def test_deterministic_repeated_runs():
    fig = make_block("f1", BlockType.FIGURE, make_bbox(100, 100, 500, 400), reading_order_index=1)
    cap = make_block("c1", BlockType.CAPTION, make_bbox(110, 430, 480, 500), reading_order_index=2, final_text="Figure 10")
    doc = make_doc([make_page([fig, cap])])

    linker = FigureCaptionLinker()
    out_a = linker.link(doc)
    out_b = linker.link(doc)
    assert out_a.model_dump() == out_b.model_dump()
