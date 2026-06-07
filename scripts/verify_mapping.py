"""
scripts/verify_mapping.py

Phase 3 visual verification script.

Renders a PDF page, overlays Phase 2 layout blocks, then draws the centroids
of all assigned text spans inside each block. Orphan span centroids are drawn
in a distinct color. Saves PNGs to an output directory.

Color coding:
  Block outlines: color-coded by BlockType (same as verify_layout.py)
  Assigned span centroids: green dot
  Orphan span centroids:   red dot (drawn outside all blocks)

Usage:
    python scripts/verify_mapping.py \\
        --pdf       path/to/document.pdf \\
        --layout    layout.json \\
        --extraction extraction.json \\
        --pages     3 \\
        --output    verify_mapping_out/

On a clean born-digital PDF with accurate Phase 2 layout detection:
  - You should see 0 red dots (zero orphans).
  - Every green dot should visually sit inside its host block outline.
  - If red dots appear inside block outlines, Phase 1↔Phase 2 coordinate
    math is misaligned.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw

_BLOCK_COLORS = {
    "Text":       (70, 130, 180),
    "Title":      (34, 139, 34),
    "Header":     (255, 165, 0),
    "Footer":     (255, 140, 0),
    "Table":      (128, 0, 128),
    "Figure":     (0, 128, 128),
    "Caption":    (100, 149, 237),
    "Sidebar":    (205, 92, 92),
    "Background": (169, 169, 169),
    "Unknown":    (255, 0, 0),
}
_DOT_ASSIGNED = (0, 200, 0)    # green
_DOT_ORPHAN   = (220, 20, 60)  # crimson
_DOT_RADIUS   = 4


def draw_dot(draw: ImageDraw.ImageDraw, cx: float, cy: float, color: Tuple, r: int = _DOT_RADIUS):
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(0, 0, 0))


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 visual verification.")
    parser.add_argument("--pdf",        required=True, help="PDF file path.")
    parser.add_argument("--layout",     required=True, help="Phase 2 layout JSON path.")
    parser.add_argument("--extraction", required=True, help="Phase 1 extraction JSON path.")
    parser.add_argument("--pages",      type=int, default=3,
                        help="Number of pages to verify (default: 3).")
    parser.add_argument("--output",     default="verify_mapping_out",
                        help="Output directory for annotated PNGs.")
    parser.add_argument("--dpi",        type=int, default=150,
                        help="Render DPI (must match Phase 2).")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    layout_path = Path(args.layout)
    extraction_path = Path(args.extraction)

    for p in [pdf_path, layout_path, extraction_path]:
        if not p.exists():
            print(f"Error: File not found: {p}", file=sys.stderr)
            return 1

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from src.schemas.layout import DocumentLayout
        from src.schemas.core import DocumentExtractionResult
        from src.extract.mapper import TextToLayoutMapper
        from src.geometry.mapper import CoordinateMapper
        from src.ingest.renderer import PageRenderer
    except ImportError as e:
        print(f"Import error: {e}", file=sys.stderr)
        return 1

    print("Loading Phase 1 extraction…")
    with extraction_path.open() as f:
        digital_doc = DocumentExtractionResult.model_validate(json.load(f))

    print("Loading Phase 2 layout…")
    with layout_path.open() as f:
        document_layout = DocumentLayout.model_validate(json.load(f))

    print("Running Phase 3 mapper…")
    mapper = TextToLayoutMapper()
    mapped_doc = mapper.map(digital_doc, document_layout)

    print("Rendering pages for annotation…")
    renderer = PageRenderer(dpi=args.dpi)

    for mapped_page in mapped_doc.pages[:args.pages]:
        page_num = mapped_page.page_number
        print(f"\nPage {page_num}:")

        try:
            img = renderer.render_page(str(pdf_path), page_num)
        except Exception as e:
            print(f"  Could not render page {page_num}: {e}")
            continue

        overlay = img.copy().convert("RGBA")
        draw = ImageDraw.Draw(overlay)

        # Draw block outlines
        for block in mapped_page.blocks:
            bb = block.bbox
            color = _BLOCK_COLORS.get(block.block_type, (200, 200, 200))
            fill = color + (35,)
            draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], fill=fill)
            outline = (255, 255, 0) if block.needs_review else color + (200,)
            draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], outline=outline, width=2)

            label = f"{block.block_type} [{len(block.text_spans)}sp]"
            draw.text((bb.x0 + 3, bb.y0 + 2), label, fill=color + (220,))

        # Build CoordinateMapper for this page's pixel ↔ PDF-point space
        digital_page = next(
            (p for p in digital_doc.pages if p.page_number == page_num), None
        )
        if digital_page is None:
            print(f"  No Phase 1 data for page {page_num}.")
            continue

        coord_mapper = CoordinateMapper(
            source_width=digital_page.page_width,
            source_height=digital_page.page_height,
            target_width=float(mapped_page.render_width_px),
            target_height=float(mapped_page.render_height_px),
        )

        # Draw assigned span centroids (green)
        assigned_count = 0
        for block in mapped_page.blocks:
            for span in block.text_spans:
                px_bbox = coord_mapper.map_bbox(span.bbox)
                cx = (px_bbox.x0 + px_bbox.x1) / 2.0
                cy = (px_bbox.y0 + px_bbox.y1) / 2.0
                draw_dot(draw, cx, cy, _DOT_ASSIGNED)
                assigned_count += 1

        # Draw orphan span centroids (red)
        orphan_count = 0
        for span in mapped_page.orphan_spans:
            px_bbox = coord_mapper.map_bbox(span.bbox)
            cx = (px_bbox.x0 + px_bbox.x1) / 2.0
            cy = (px_bbox.y0 + px_bbox.y1) / 2.0
            draw_dot(draw, cx, cy, _DOT_ORPHAN)
            orphan_count += 1

        out_path = out_dir / f"page_{page_num:04d}_mapping.png"
        overlay.convert("RGB").save(out_path)

        print(f"  Assigned spans: {assigned_count} (green dots)")
        print(f"  Orphan spans:   {orphan_count} (red dots)")
        print(f"  Saved: {out_path}")

        if orphan_count > 0:
            print(f"  ⚠  {orphan_count} orphan(s) detected — Phase 1/2 geometry mismatch!")

    print(f"\nVerification output: {out_dir.resolve()}")
    print("Inspect images: green=assigned, red=orphan, yellow-outline=needs_review.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
