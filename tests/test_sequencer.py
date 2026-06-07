from __future__ import annotations

from typing import List

import src.order.sequencer as sequencer_module
from src.order.sequencer import XYCutSequencer, _detect_pingpong, _sequence_page
from src.schemas.core import BoundingBox
from src.schemas.layout import BlockType, DetectionSource
from src.schemas.reconciliation import ReconciledBlock, ReconciledDocument, ReconciledPage


def make_bbox(x0: float, y0: float, x1: float, y1: float) -> BoundingBox:
    return BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


def make_block(
    block_id: str,
    block_type: BlockType,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    page: int = 1,
) -> ReconciledBlock:
    return ReconciledBlock(
        block_id=block_id,
        block_type=block_type,
        bbox=make_bbox(x0, y0, x1, y1),
        page_number=page,
        confidence=0.95,
        detection_source=DetectionSource.SURYA,
    )


def make_page(blocks: List[ReconciledBlock], page: int = 1) -> ReconciledPage:
    return ReconciledPage(
        page_number=page,
        blocks=blocks,
        orphan_spans=[],
        render_width_px=1000,
        render_height_px=1400,
        render_dpi=150,
    )


def ordered_ids(ordered_page) -> List[str]:
    return [b.block_id for b in sorted(ordered_page.blocks, key=lambda b: b.reading_order_index)]


def test_one_column_layout_with_header_footer_background():
    page = make_page(
        [
            make_block("h", BlockType.HEADER, 50, 10, 950, 60),
            make_block("t1", BlockType.TEXT, 80, 120, 920, 200),
            make_block("t2", BlockType.TEXT, 80, 240, 920, 320),
            make_block("f", BlockType.FOOTER, 50, 1280, 950, 1360),
            make_block("bg", BlockType.BACKGROUND, 0, 0, 1000, 1400),
        ]
    )
    out = _sequence_page(page)

    assert ordered_ids(out) == ["h", "t1", "t2", "f", "bg"]
    assert [b.reading_order_index for b in out.blocks] == [0, 1, 2, 3, 4]
    assert out.reading_order_ambiguous is False
    assert out.ordering_confidence == 1.0


def test_two_column_layout_orders_left_column_then_right_column():
    page = make_page(
        [
            make_block("l1", BlockType.TEXT, 50, 100, 430, 170),
            make_block("l2", BlockType.TEXT, 60, 220, 440, 290),
            make_block("r1", BlockType.TEXT, 560, 110, 940, 180),
            make_block("r2", BlockType.TEXT, 570, 230, 950, 300),
        ]
    )
    out = _sequence_page(page)

    assert ordered_ids(out) == ["l1", "l2", "r1", "r2"]
    assert out.reading_order_ambiguous is False
    assert out.ordering_confidence == 0.9


def test_spanning_figure_inserted_between_column_tiers():
    page = make_page(
        [
            make_block("l_top", BlockType.TEXT, 50, 100, 430, 170),
            make_block("r_top", BlockType.TEXT, 560, 110, 940, 180),
            make_block("fig", BlockType.FIGURE, 100, 185, 900, 260),
            make_block("l_bot", BlockType.TEXT, 60, 320, 440, 390),
            make_block("r_bot", BlockType.TEXT, 570, 330, 950, 400),
        ]
    )
    out = _sequence_page(page)
    by_id = {b.block_id: b for b in out.blocks}

    assert ordered_ids(out) == ["l_top", "r_top", "fig", "l_bot", "r_bot"]
    assert out.reading_order_ambiguous is False
    assert out.ordering_confidence == 0.8
    assert any("spans a column gutter" in w.lower() for w in by_id["fig"].ordering_warnings)


def test_sidebar_and_caption_keep_column_consistency():
    page = make_page(
        [
            make_block("l_text", BlockType.TEXT, 50, 100, 430, 180),
            make_block("l_caption", BlockType.CAPTION, 60, 420, 440, 490),
            make_block("r_sidebar", BlockType.SIDEBAR, 560, 120, 940, 380),
            make_block("r_text", BlockType.TEXT, 570, 450, 950, 520),
        ]
    )
    out = _sequence_page(page)

    assert ordered_ids(out) == ["l_text", "l_caption", "r_sidebar", "r_text"]
    assert out.reading_order_ambiguous is False


def test_overlapping_blocks_trigger_ambiguous_fallback():
    page = make_page(
        [
            make_block("a", BlockType.TEXT, 100, 100, 600, 400),
            make_block("b", BlockType.TEXT, 220, 160, 680, 460),
            make_block("c", BlockType.TEXT, 120, 520, 620, 620),
        ]
    )
    out = _sequence_page(page)

    assert out.reading_order_ambiguous is True
    assert out.ordering_confidence == 0.3
    assert any("overlap" in w.lower() for w in out.ordering_warnings)
    assert all(
        any("safe y-sort fallback" in w.lower() for w in b.ordering_warnings)
        for b in out.blocks
        if b.block_type not in (BlockType.HEADER, BlockType.FOOTER, BlockType.BACKGROUND)
    )


def test_chaotic_layout_with_heavy_gutter_crossing_is_ambiguous():
    page = make_page(
        [
            make_block("l1", BlockType.TEXT, 60, 80, 430, 150),
            make_block("r1", BlockType.TEXT, 570, 90, 940, 160),
            make_block("x1", BlockType.TEXT, 180, 240, 820, 300),
            make_block("x2", BlockType.TEXT, 170, 340, 830, 400),
            make_block("x3", BlockType.TEXT, 160, 440, 840, 500),
            make_block("x4", BlockType.TEXT, 190, 540, 810, 600),
        ]
    )
    out = _sequence_page(page)

    assert out.reading_order_ambiguous is True
    assert out.ordering_confidence == 0.3
    assert any(
        ("gutter crossed" in w.lower()) or ("chaotic" in w.lower())
        for w in out.ordering_warnings
    )


def test_pingpong_detector_flags_alternating_jumps():
    ordered_flow = [
        make_block("l1", BlockType.TEXT, 50, 100, 300, 160),
        make_block("r1", BlockType.TEXT, 700, 180, 950, 240),
        make_block("l2", BlockType.TEXT, 60, 260, 310, 320),
        make_block("r2", BlockType.TEXT, 710, 340, 960, 400),
    ]
    assert _detect_pingpong(ordered_flow, page_width=1000.0, gutters=[500.0]) is True


def test_pingpong_fallback_applied_when_interleaving_is_unstable(monkeypatch):
    page = make_page(
        [
            make_block("l1", BlockType.TEXT, 50, 100, 430, 160),
            make_block("l2", BlockType.TEXT, 60, 300, 440, 360),
            make_block("r1", BlockType.TEXT, 560, 200, 940, 260),
            make_block("r2", BlockType.TEXT, 570, 400, 950, 460),
        ]
    )

    def fake_sequence(sorted_columns, spanning):
        col0 = sorted_columns.get(0, [])
        col1 = sorted_columns.get(1, [])
        return [col1[1], col0[0], col1[0], col0[1]]

    monkeypatch.setattr(sequencer_module, "_sequence_columns_with_spanning", fake_sequence)
    out = _sequence_page(page)

    assert out.reading_order_ambiguous is True
    assert out.ordering_confidence == 0.5
    assert any("ping-pong detected" in w.lower() for w in out.ordering_warnings)
    assert ordered_ids(out) == ["l1", "r1", "l2", "r2"]


def test_deterministic_repeated_runs_identical():
    page1 = make_page(
        [
            make_block("p1_l1", BlockType.TEXT, 50, 90, 430, 160, page=1),
            make_block("p1_r1", BlockType.TEXT, 560, 110, 940, 180, page=1),
            make_block("p1_l2", BlockType.TEXT, 60, 220, 440, 290, page=1),
            make_block("p1_r2", BlockType.TEXT, 570, 240, 950, 310, page=1),
        ],
        page=1,
    )
    page2 = make_page(
        [
            make_block("p2_h", BlockType.HEADER, 50, 20, 950, 60, page=2),
            make_block("p2_t", BlockType.TEXT, 80, 140, 920, 210, page=2),
            make_block("p2_f", BlockType.FOOTER, 50, 1280, 950, 1360, page=2),
        ],
        page=2,
    )

    doc = ReconciledDocument(
        filename="test.pdf",
        total_pages=2,
        render_dpi=150,
        pages=[page1, page2],
    )

    sequencer = XYCutSequencer()
    run_a = sequencer.sequence(doc)
    run_b = sequencer.sequence(doc)

    assert run_a.model_dump() == run_b.model_dump()
