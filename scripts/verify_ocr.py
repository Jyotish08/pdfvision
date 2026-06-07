"""
scripts/verify_ocr.py

Phase 4 visual verification script.

For each page, renders a summary showing:
  - Which blocks were OCR-triggered and why.
  - Which blocks kept their digital text.
  - Which blocks have final_text=None (no text at all).
  - Which blocks were flagged for review.

For a born-digital PDF with accurate Phase 3 mapping,
the output MUST show 0 OCR-triggered blocks.

Usage:
    python scripts/verify_ocr.py \\
        --mapped    mapped.json \\
        --pdf       path/to/document.pdf \\
        --pages     3 \\
        --output    verify_ocr_out/

Color coding in the generated PNG overlays:
  Blue outline:   digital text, clean
  Green outline:  OCR-triggered, usable result
  Red outline:    OCR-triggered, low confidence or empty result
  Yellow outline: needs_review (inherited or Phase 4 set)
  Gray fill:      FIGURE / BACKGROUND / UNKNOWN — never OCR'd
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw


_OUTLINE_DIGITAL    = (70, 130, 180)   # steel blue
_OUTLINE_OCR_GOOD   = (34, 139, 34)    # forest green
_OUTLINE_OCR_WARN   = (220, 20, 60)    # crimson
_OUTLINE_REVIEW     = (255, 215, 0)    # gold
_FILL_INELIGIBLE    = (169, 169, 169)  # gray
_FILL_ALPHA         = 35               # transparency for fill
_OUTLINE_WIDTH      = 2


def _draw_block(draw: ImageDraw.ImageDraw, rb, *, override_outline=None):
    from src.schemas.layout import BlockType
    bb = rb.bbox

    # Determine fill / outline
    ineligible = rb.block_type in (BlockType.FIGURE, BlockType.BACKGROUND, BlockType.UNKNOWN)
    fill_color = (_FILL_INELIGIBLE + (_FILL_ALPHA,)) if ineligible else (200, 200, 200, _FILL_ALPHA)

    if override_outline:
        outline = override_outline
    elif rb.text_source == "digital":
        outline = _OUTLINE_DIGITAL
    elif rb.text_source == "ocr" and not rb.reconciliation_warnings:
        outline = _OUTLINE_OCR_GOOD
    elif rb.text_source == "ocr":
        outline = _OUTLINE_OCR_WARN
    else:
        outline = _OUTLINE_REVIEW if rb.needs_review else (150, 150, 150)

    if rb.needs_review:
        outline = _OUTLINE_REVIEW

    draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], fill=fill_color)
    draw.rectangle([bb.x0, bb.y0, bb.x1, bb.y1], outline=outline, width=_OUTLINE_WIDTH)

    # Label: source + truncated final_text
    source_tag = f"[{rb.text_source}]"
    preview = (rb.final_text or "")[:40].replace("\n", " ")
    label = f"{rb.block_type} {source_tag}: {preview}"
    draw.text((bb.x0 + 3, bb.y0 + 2), label, fill=outline + (220,))


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4 OCR fallback verification.")
    parser.add_argument("--mapped",  required=True, help="Phase 3 mapped.json path.")
    parser.add_argument("--pdf",     required=True, help="PDF file path.")
    parser.add_argument("--pages",   type=int, default=3, help="Pages to verify.")
    parser.add_argument("--output",  default="verify_ocr_out", help="Output directory.")
    parser.add_argument("--dpi",     type=int, default=150, help="Render DPI.")
    args = parser.parse_args()

    for p in [args.mapped, args.pdf]:
        if not Path(p).exists():
            print(f"Error: Not found: {p}", file=sys.stderr)
            return 1

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from src.schemas.mapping import MappedDocument
        from src.extract.ocr_fallback import OcrFallbackReconciler
        from src.ingest.renderer import PageRenderer
    except ImportError as e:
        print(f"Import error: {e}", file=sys.stderr)
        return 1

    print("Loading Phase 3 mapped document…")
    with open(args.mapped) as f:
        mapped_doc = MappedDocument.model_validate(json.load(f))

    print("Initializing renderer and OCR reconciler…")
    try:
        renderer = PageRenderer(dpi=args.dpi)
        reconciler = OcrFallbackReconciler()
    except (ImportError, Exception) as e:
        print(f"Initialization error: {e}", file=sys.stderr)
        return 1

    page_images = {}
    def image_provider(page_num: int) -> Optional[Image.Image]:
        if page_num not in page_images:
            try:
                page_images[page_num] = renderer.render_page(args.pdf, page_num)
            except Exception as e:
                print(f"  Could not render page {page_num}: {e}")
                return None
        return page_images[page_num]

    print("Running Phase 4 reconciliation…")
    reconciled = reconciler.reconcile(mapped_doc, image_provider)

    total_ocr = sum(1 for p in reconciled.pages if p.page_ocr_triggered)
    print(f"\nSummary: {reconciled.total_pages} pages, {total_ocr} page(s) with OCR triggered.")
    if total_ocr == 0:
        print("✓  Clean born-digital result — Tesseract was NEVER invoked.")
    else:
        print(f"⚠  OCR was invoked on {total_ocr} page(s). Review annotated images.")

    for rp in reconciled.pages[:args.pages]:
        page_num = rp.page_number
        img = image_provider(page_num)
        if img is None:
            continue

        overlay = img.copy().convert("RGBA")
        draw = ImageDraw.Draw(overlay)

        for rb in rp.blocks:
            _draw_block(draw, rb)

        out_path = out_dir / f"page_{page_num:04d}_ocr.png"
        overlay.convert("RGB").save(out_path)
        print(f"\nPage {page_num} → {out_path}")
        print(f"  OCR triggered: {rp.page_ocr_triggered}")
        for rb in rp.blocks:
            src = rb.text_source.upper()
            review = "⚠ " if rb.needs_review else "  "
            preview = (rb.final_text or "<none>")[:50]
            print(f"  {review}{rb.block_id} [{rb.block_type}] {src}: {preview}")

    print(f"\nAnnotated images saved to: {out_dir.resolve()}")
    print("Legend: blue=digital, green=ocr-good, red=ocr-warn, yellow=review, gray=ineligible")
    return 0


if __name__ == "__main__":
    sys.exit(main())
