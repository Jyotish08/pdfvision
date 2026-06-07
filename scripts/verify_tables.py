"""
scripts/verify_tables.py

Phase 6 visual verification script.

Renders pages and overlays:
  - table block bounding boxes
  - reconstructed grid lines
  - individual cell boundaries
  - downgraded table blocks
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image, ImageDraw


_TABLE_BLOCK_COLOR = (30, 144, 255)
_CELL_COLOR = (34, 139, 34)
_DOWNGRADE_COLOR = (220, 20, 60)
_TEXT_COLOR = (20, 20, 20)


def _center(bbox) -> Tuple[float, float]:
    return (bbox.x0 + bbox.x1) / 2.0, (bbox.y0 + bbox.y1) / 2.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6 table reconstruction verifier.")
    parser.add_argument("--ordered", required=True, help="Phase 5 ordered JSON path.")
    parser.add_argument("--pdf", help="Optional PDF path for page rendering.")
    parser.add_argument("--pages", type=int, default=3, help="Number of pages to render.")
    parser.add_argument("--output", default="verify_tables_out", help="Output directory.")
    parser.add_argument("--dpi", type=int, default=150, help="Render DPI.")
    args = parser.parse_args()

    ordered_path = Path(args.ordered)
    if not ordered_path.exists():
        print(f"Error: File not found: {ordered_path}", file=sys.stderr)
        return 1

    pdf_path = Path(args.pdf) if args.pdf else None
    if pdf_path and not pdf_path.exists():
        print(f"Error: File not found: {pdf_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from src.extract.tables import TableStructureReconstructor
        from src.schemas.ordering import OrderedDocument
        from src.ingest.renderer import PageRenderer
    except ImportError as exc:
        print(f"Import error: {exc}", file=sys.stderr)
        return 1

    with ordered_path.open("r", encoding="utf-8") as f:
        ordered_doc = OrderedDocument.model_validate(json.load(f))

    table_doc = TableStructureReconstructor().reconstruct(ordered_doc)
    renderer: Optional[PageRenderer] = None
    if pdf_path:
        renderer = PageRenderer(dpi=args.dpi)

    for page in table_doc.pages[: args.pages]:
        if renderer is not None:
            try:
                canvas = renderer.render_page(str(pdf_path), page.page_number).convert("RGBA")
            except Exception as exc:
                print(f"Page {page.page_number}: render failed ({exc}), using blank canvas.")
                canvas = Image.new("RGBA", (page.render_width_px, page.render_height_px), (255, 255, 255, 255))
        else:
            canvas = Image.new("RGBA", (page.render_width_px, page.render_height_px), (255, 255, 255, 255))

        draw = ImageDraw.Draw(canvas)
        print(f"\nPage {page.page_number}:")

        for block in sorted(page.blocks, key=lambda b: b.reading_order_index):
            if block.block_type.value != "Table":
                continue

            bb = block.bbox
            if block.downgraded_to_text:
                draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], outline=_DOWNGRADE_COLOR, width=3)
                draw.text((bb.x0 + 2, bb.y0 + 2), f"{block.block_id} DOWNGRADED", fill=_DOWNGRADE_COLOR + (230,))
                print(f"  {block.block_id}: downgraded_to_text=True")
                for w in block.table_warnings:
                    print(f"    validation_failure: {w}")
                continue

            draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], outline=_TABLE_BLOCK_COLOR, width=3)
            draw.text((bb.x0 + 2, bb.y0 + 2), block.block_id, fill=_TABLE_BLOCK_COLOR + (230,))

            ts = block.table_structure
            if ts is None:
                print(f"  {block.block_id}: no table structure.")
                continue

            print(
                f"  {block.block_id}: rows={ts.num_rows}, cols={ts.num_cols}, "
                f"bordered={ts.is_bordered}, confidence={ts.table_confidence:.2f}"
            )
            for w in block.table_warnings:
                print(f"    warning: {w}")

            for cell in ts.cells:
                cbb = cell.bbox
                draw.rectangle([cbb.x0, cbb.y0, cbb.x1, cbb.y1], outline=_CELL_COLOR, width=2)
                cx, cy = _center(cbb)
                draw.text(
                    (cx + 2, cy + 2),
                    f"r{cell.row_index}c{cell.col_index}[{cell.row_span}x{cell.col_span}]",
                    fill=_TEXT_COLOR + (220,),
                )

        out_path = out_dir / f"page_{page.page_number:04d}_tables.png"
        canvas.convert("RGB").save(out_path)
        print(f"  saved: {out_path}")

    print(f"\nVerification output: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
