"""
scripts/verify_order.py

Phase 5 visual verification script.

Renders each page and overlays:
  - block boxes
  - reading_order_index labels
  - arrows connecting consecutive flow blocks

Arrow color:
  - Blue: expected progression
  - Red: large left-right alternation (possible zigzag/ping-pong)

Usage:
    python scripts/verify_order.py --reconciled reconciled.json --pdf file.pdf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw


_ARROW_OK = (30, 144, 255)
_ARROW_WARN = (220, 20, 60)
_OUTLINE_NORMAL = (50, 50, 50)
_OUTLINE_REVIEW = (255, 215, 0)
_FILL_ALPHA = 35
_PINGPONG_JUMP_FRACTION = 0.35


def _center(bbox) -> Tuple[float, float]:
    return (bbox.x0 + bbox.x1) / 2.0, (bbox.y0 + bbox.y1) / 2.0


def _is_flow(block) -> bool:
    bt = block.block_type.value if hasattr(block.block_type, "value") else str(block.block_type)
    return bt not in {"Header", "Footer", "Background"}


def _draw_arrow(draw: ImageDraw.ImageDraw, p0: Tuple[float, float], p1: Tuple[float, float], color):
    draw.line([p0, p1], fill=color, width=3)
    # simple arrow head
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    n = (dx * dx + dy * dy) ** 0.5
    if n < 1e-6:
        return
    ux, uy = dx / n, dy / n
    left = (p1[0] - 10 * ux - 4 * uy, p1[1] - 10 * uy + 4 * ux)
    right = (p1[0] - 10 * ux + 4 * uy, p1[1] - 10 * uy - 4 * ux)
    draw.polygon([p1, left, right], fill=color)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 5 reading-order verifier.")
    parser.add_argument("--reconciled", required=True, help="Phase 4 reconciled JSON path.")
    parser.add_argument("--pdf", help="Optional PDF path for background rendering.")
    parser.add_argument("--pages", type=int, default=3, help="Number of pages to render.")
    parser.add_argument("--output", default="verify_order_out", help="Output directory.")
    parser.add_argument("--dpi", type=int, default=150, help="Render DPI.")
    args = parser.parse_args()

    reconciled_path = Path(args.reconciled)
    if not reconciled_path.exists():
        print(f"Error: File not found: {reconciled_path}", file=sys.stderr)
        return 1

    pdf_path = Path(args.pdf) if args.pdf else None
    if pdf_path and not pdf_path.exists():
        print(f"Error: File not found: {pdf_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from src.order.sequencer import XYCutSequencer
        from src.schemas.reconciliation import ReconciledDocument
        from src.ingest.renderer import PageRenderer
    except ImportError as exc:
        print(f"Import error: {exc}", file=sys.stderr)
        return 1

    with reconciled_path.open("r", encoding="utf-8") as f:
        reconciled_doc = ReconciledDocument.model_validate(json.load(f))

    ordered_doc = XYCutSequencer().sequence(reconciled_doc)
    renderer: Optional[PageRenderer] = None
    if pdf_path:
        renderer = PageRenderer(dpi=args.dpi)

    for page in ordered_doc.pages[: args.pages]:
        if renderer is not None:
            try:
                canvas = renderer.render_page(str(pdf_path), page.page_number).convert("RGBA")
            except Exception as exc:
                print(f"Page {page.page_number}: render failed ({exc}), using blank canvas.")
                canvas = Image.new("RGBA", (page.render_width_px, page.render_height_px), (255, 255, 255, 255))
        else:
            canvas = Image.new("RGBA", (page.render_width_px, page.render_height_px), (255, 255, 255, 255))

        draw = ImageDraw.Draw(canvas)
        ordered_blocks = sorted(page.blocks, key=lambda b: b.reading_order_index)
        flow_blocks = [b for b in ordered_blocks if _is_flow(b)]

        for b in ordered_blocks:
            bb = b.bbox
            outline = _OUTLINE_REVIEW if b.needs_review else _OUTLINE_NORMAL
            draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], fill=(180, 180, 180, _FILL_ALPHA))
            draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], outline=outline, width=2)
            draw.text((bb.x0 + 2, bb.y0 + 2), f"{b.reading_order_index}:{b.block_id}", fill=outline + (230,))

        zigzag_edges = 0
        if len(flow_blocks) > 1:
            split_x = page.render_width_px / 2.0
            prev_side = "L" if _center(flow_blocks[0].bbox)[0] < split_x else "R"
            prev_center = _center(flow_blocks[0].bbox)

            for cur in flow_blocks[1:]:
                cur_center = _center(cur.bbox)
                cur_side = "L" if cur_center[0] < split_x else "R"
                jump = abs(cur_center[0] - prev_center[0])
                zigzag = cur_side != prev_side and jump >= page.render_width_px * _PINGPONG_JUMP_FRACTION
                if zigzag:
                    zigzag_edges += 1
                _draw_arrow(draw, prev_center, cur_center, _ARROW_WARN if zigzag else _ARROW_OK)
                prev_side = cur_side
                prev_center = cur_center

        out_path = out_dir / f"page_{page.page_number:04d}_order.png"
        canvas.convert("RGB").save(out_path)
        print(
            f"Page {page.page_number}: ambiguous={page.reading_order_ambiguous}, "
            f"confidence={page.ordering_confidence:.2f}, zigzag_edges={zigzag_edges}, file={out_path}"
        )
        for warning in page.ordering_warnings:
            print(f"  warning: {warning}")

    print(f"Saved verification images to: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
