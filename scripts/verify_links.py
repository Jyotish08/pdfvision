"""
scripts/verify_links.py

Phase 7 visual verification script.

Highlights:
  - figure blocks
  - caption candidates
  - accepted figure/caption links
  - decorative figures
  - unlinked figures
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

from PIL import Image, ImageDraw


_FIGURE_COLOR = (30, 144, 255)
_CAPTION_COLOR = (34, 139, 34)
_LINK_COLOR = (255, 140, 0)
_UNLINKED_COLOR = (255, 69, 0)
_DECORATIVE_COLOR = (220, 20, 60)

_PATTERNS = [
    re.compile(r"^\s*Figure\s+\d+", re.IGNORECASE),
    re.compile(r"^\s*Fig\.\s*\d+", re.IGNORECASE),
    re.compile(r"^\s*Table\s+\d+", re.IGNORECASE),
    re.compile(r"^\s*Source:", re.IGNORECASE),
]


def _center(bbox) -> Tuple[float, float]:
    return (bbox.x0 + bbox.x1) / 2.0, (bbox.y0 + bbox.y1) / 2.0


def _is_caption_candidate(block) -> bool:
    bt = block.block_type.value if hasattr(block.block_type, "value") else str(block.block_type)
    if bt == "Caption":
        return True
    if bt != "Text":
        return False
    txt = (block.final_text or block.extracted_text or block.ocr_text or "").strip()
    if not txt:
        return False
    first_line = txt.splitlines()[0].strip()
    return any(p.match(first_line) for p in _PATTERNS)


def _draw_x(draw: ImageDraw.ImageDraw, bbox, color):
    draw.line([(bbox.x0, bbox.y0), (bbox.x1, bbox.y1)], fill=color, width=3)
    draw.line([(bbox.x0, bbox.y1), (bbox.x1, bbox.y0)], fill=color, width=3)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 7 figure/caption link verifier.")
    parser.add_argument("--tables", required=True, help="Phase 6 tables JSON path.")
    parser.add_argument("--pdf", help="Optional PDF path for page rendering.")
    parser.add_argument("--pages", type=int, default=3, help="Number of pages to render.")
    parser.add_argument("--output", default="verify_links_out", help="Output directory.")
    parser.add_argument("--dpi", type=int, default=150, help="Render DPI.")
    args = parser.parse_args()

    tables_path = Path(args.tables)
    if not tables_path.exists():
        print(f"Error: File not found: {tables_path}", file=sys.stderr)
        return 1

    pdf_path = Path(args.pdf) if args.pdf else None
    if pdf_path and not pdf_path.exists():
        print(f"Error: File not found: {pdf_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from src.extract.linker import FigureCaptionLinker
        from src.schemas.tables import TableDocument
        from src.ingest.renderer import PageRenderer
    except ImportError as exc:
        print(f"Import error: {exc}", file=sys.stderr)
        return 1

    with tables_path.open("r", encoding="utf-8") as f:
        table_doc = TableDocument.model_validate(json.load(f))

    linked_doc = FigureCaptionLinker().link(table_doc)
    renderer: Optional[PageRenderer] = None
    if pdf_path:
        renderer = PageRenderer(dpi=args.dpi)

    for page in linked_doc.pages[: args.pages]:
        if renderer is not None:
            try:
                canvas = renderer.render_page(str(pdf_path), page.page_number).convert("RGBA")
            except Exception as exc:
                print(f"Page {page.page_number}: render failed ({exc}), using blank canvas.")
                canvas = Image.new("RGBA", (page.render_width_px, page.render_height_px), (255, 255, 255, 255))
        else:
            canvas = Image.new("RGBA", (page.render_width_px, page.render_height_px), (255, 255, 255, 255))

        draw = ImageDraw.Draw(canvas)
        by_id: Dict[str, object] = {b.block_id: b for b in page.blocks}

        print(f"\nPage {page.page_number}:")
        for block in sorted(page.blocks, key=lambda b: b.reading_order_index):
            bt = block.block_type.value if hasattr(block.block_type, "value") else str(block.block_type)
            bb = block.bbox

            if bt == "Figure":
                if block.is_decorative:
                    draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], outline=_DECORATIVE_COLOR, width=3)
                    _draw_x(draw, bb, _DECORATIVE_COLOR)
                    draw.text((bb.x0 + 2, bb.y0 + 2), f"{block.block_id} DECORATIVE", fill=_DECORATIVE_COLOR + (230,))
                    print(f"  {block.block_id}: decorative=True")
                elif block.linked_caption_id is None:
                    draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], outline=_UNLINKED_COLOR, width=3)
                    draw.text((bb.x0 + 2, bb.y0 + 2), f"{block.block_id} UNLINKED", fill=_UNLINKED_COLOR + (230,))
                    print(f"  {block.block_id}: unlinked")
                else:
                    draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], outline=_FIGURE_COLOR, width=3)
                    draw.text((bb.x0 + 2, bb.y0 + 2), block.block_id, fill=_FIGURE_COLOR + (230,))
                    cap = by_id.get(block.linked_caption_id)
                    if cap is not None:
                        draw.line([_center(bb), _center(cap.bbox)], fill=_LINK_COLOR, width=3)
                    print(f"  {block.block_id}: linked_caption_id={block.linked_caption_id}")

                for w in block.link_warnings:
                    print(f"    warning: {w}")
                continue

            if _is_caption_candidate(block):
                draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], outline=_CAPTION_COLOR, width=2)
                draw.text((bb.x0 + 2, bb.y0 + 2), f"{block.block_id} caption?", fill=_CAPTION_COLOR + (220,))
                if block.linked_figure_id:
                    print(f"  {block.block_id}: linked_figure_id={block.linked_figure_id}")
                for w in block.link_warnings:
                    print(f"    warning: {w}")

        out_path = out_dir / f"page_{page.page_number:04d}_links.png"
        canvas.convert("RGB").save(out_path)
        print(f"  saved: {out_path}")

    print(f"\nVerification output: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
