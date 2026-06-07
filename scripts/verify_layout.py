"""
scripts/verify_layout.py

Standalone visual verification script for Phase 2.

Runs layout detection on a PDF and renders the first N pages with colored
bounding boxes overlaid on the rendered page image. Saves PNGs to an output
directory for human inspection.

Usage:
    python scripts/verify_layout.py path/to/document.pdf --pages 3 --output verify_out/

Color coding:
    Green   = high confidence, clean block
    Yellow  = needs_review (low confidence or unmapped label)
    Red     = FALLBACK block (0 blocks returned by detector)
    Gray    = Background / decorative
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Color scheme: (R, G, B, alpha)
_BLOCK_COLORS = {
    "Text":       (70, 130, 180),   # steel blue
    "Title":      (34, 139, 34),    # forest green
    "Header":     (255, 165, 0),    # orange
    "Footer":     (255, 140, 0),    # dark orange
    "Table":      (128, 0, 128),    # purple
    "Figure":     (0, 128, 128),    # teal
    "Caption":    (100, 149, 237),  # cornflower blue
    "Sidebar":    (205, 92, 92),    # indian red
    "Background": (169, 169, 169),  # dark gray
    "Unknown":    (255, 0, 0),      # red
}
_FALLBACK_COLOR = (220, 20, 60)   # crimson
_REVIEW_OUTLINE = (255, 255, 0)   # yellow outline for needs_review


def draw_layout_on_image(image: Image.Image, blocks: list) -> Image.Image:
    """Overlay bounding boxes on a PIL image. Returns a new image."""
    overlay = image.copy().convert("RGBA")
    draw = ImageDraw.Draw(overlay)

    for block in blocks:
        bb = block.bbox
        color_rgb = _BLOCK_COLORS.get(block.block_type, (200, 200, 200))

        # Fill with semi-transparent color
        fill = color_rgb + (40,)
        draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], fill=fill)

        # Outline: yellow if needs_review, else match the block type color
        outline_color = _REVIEW_OUTLINE if block.needs_review else color_rgb + (200,)
        draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], outline=outline_color, width=2)

        # Label
        label = f"{block.block_type} ({block.confidence:.2f})"
        draw.text((bb.x0 + 3, bb.y0 + 2), label, fill=color_rgb + (230,))

    return overlay.convert("RGB")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Phase 2 layout detection visually."
    )
    parser.add_argument("pdf_path", help="Path to the PDF file.")
    parser.add_argument(
        "--pages", type=int, default=3,
        help="Number of pages to render (default: 3)."
    )
    parser.add_argument(
        "--output", default="verify_out",
        help="Directory to write annotated page images (default: verify_out/)."
    )
    parser.add_argument(
        "--dpi", type=int, default=150,
        help="Render DPI (default: 150)."
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)
    if not pdf_path.exists():
        print(f"Error: File not found: {pdf_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Import here so the script fails clearly if deps are missing
    try:
        from src.ingest.renderer import PageRenderer
        from src.extract.layout_detector import SuryaLayoutDetector
    except ImportError as e:
        print(f"Import error: {e}", file=sys.stderr)
        return 1

    print(f"Loading Surya models…")
    try:
        renderer = PageRenderer(dpi=args.dpi)
        detector = SuryaLayoutDetector()
    except Exception as e:
        print(f"Initialization error: {e}", file=sys.stderr)
        return 1

    pages_to_render = range(1, args.pages + 1)
    for page_num in pages_to_render:
        print(f"Processing page {page_num}…")
        try:
            img = renderer.render_page(str(pdf_path), page_num)
        except ValueError as e:
            print(f"  Skipping page {page_num}: {e}")
            continue

        blocks = detector.detect(img, page_num)

        if not blocks:
            print(f"  Page {page_num}: 0 blocks detected (fallback applied).")

        annotated = draw_layout_on_image(img, blocks)
        out_path = out_dir / f"page_{page_num:04d}_layout.png"
        annotated.save(out_path)
        print(f"  Saved: {out_path}")

        # Print summary
        for b in blocks:
            flag = "⚠️ " if b.needs_review else "✓ "
            print(f"    {flag}{b.block_id}: {b.block_type} (conf={b.confidence:.2f})")

    print(f"\nVerification images saved to: {out_dir.resolve()}")
    print("Inspect these images to verify bounding box alignment before Phase 3.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
