"""
Phase 9 — local human review UI (Streamlit).

Usage:
  streamlit run app/review_ui.py -- --verified path/to/verified.json --pdf path/to/doc.pdf

Renders page images with block overlays, shows machine evidence read-only,
and stores human decisions only in the review overlay layer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st
from PIL import Image, ImageDraw

from src.ingest.renderer import PageRenderer
from src.review.enforcer import IncompleteReviewError, ReviewEnforcer
from src.schemas.layout import BlockType
from src.schemas.review import ReviewDecision, ReviewedDocument, ReviewedPage
from src.schemas.verification import Severity, VerifiedDocument

_SAFE_COLOR = (34, 197, 94, 180)
_UNSAFE_COLOR = (239, 68, 68, 180)
_SELECTED_COLOR = (59, 130, 246, 220)


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--verified", required=False, help="Phase 8 verified JSON path.")
    parser.add_argument("--pdf", required=False, help="Source PDF path for page rendering.")
    parser.add_argument("--reviewer-id", default="local-reviewer", help="Reviewer identifier.")
    return parser.parse_args(sys.argv[1:] if "--" not in sys.argv else sys.argv[sys.argv.index("--") + 1 :])


def _load_reviewed(verified_path: Path, reviewer_id: str) -> ReviewedDocument:
    with verified_path.open("r", encoding="utf-8") as f:
        verified = VerifiedDocument.model_validate(json.load(f))
    return ReviewEnforcer.load_from_verified(
        verified,
        source_verified_filename=str(verified_path),
        auto_approve_safe=True,
        reviewer_id=reviewer_id,
    )


def _draw_overlays(
    image: Image.Image,
    page: ReviewedPage,
    selected_block_id: Optional[str],
) -> Image.Image:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)

    for block in page.blocks:
        bbox = block.bbox
        color = _SAFE_COLOR if block.is_safe else _UNSAFE_COLOR
        if block.block_id == selected_block_id:
            color = _SELECTED_COLOR
        draw.rectangle(
            [(bbox.x0, bbox.y0), (bbox.x1, bbox.y1)],
            outline=color[:3],
            width=4,
        )
        draw.rectangle(
            [(bbox.x0, bbox.y0), (bbox.x1, bbox.y1)],
            fill=(color[0], color[1], color[2], 40),
        )

    return Image.alpha_composite(base, overlay).convert("RGB")


def _crop_block(image: Image.Image, page: ReviewedPage, block_id: str) -> Optional[Image.Image]:
    for block in page.blocks:
        if block.block_id != block_id:
            continue
        x0 = max(0, int(block.bbox.x0))
        y0 = max(0, int(block.bbox.y0))
        x1 = min(image.width, int(block.bbox.x1))
        y1 = min(image.height, int(block.bbox.y1))
        if x1 <= x0 or y1 <= y0:
            return None
        return image.crop((x0, y0, x1, y1))
    return None


def _critical_sidebar_items(page: ReviewedPage) -> List[Tuple[str, str, str]]:
    items: List[Tuple[str, str, str]] = []
    for c in page.page_contradictions:
        if c.severity == Severity.CRITICAL:
            items.append(("PAGE", c.code, c.message))
    for block in page.blocks:
        for c in block.contradictions:
            if c.severity == Severity.CRITICAL:
                items.append((block.block_id, c.code, c.message))
    return items


def main() -> None:
    args = _parse_cli_args()
    st.set_page_config(page_title="PDF Vision — Phase 9 Review", layout="wide")
    st.title("Phase 9 — Human Review")

    with st.sidebar:
        st.header("Session")
        verified_path = st.text_input("Verified JSON", value=args.verified or "verified.json")
        pdf_path = st.text_input("PDF path", value=args.pdf or "")
        reviewer_id = st.text_input("Reviewer ID", value=args.reviewer_id)

    if "reviewed_doc" not in st.session_state:
        st.session_state.reviewed_doc = None
        st.session_state.page_images: Dict[int, Image.Image] = {}

    if st.sidebar.button("Load verified document"):
        path = Path(verified_path)
        if not path.exists():
            st.error(f"Verified file not found: {path}")
            return
        st.session_state.reviewed_doc = _load_reviewed(path, reviewer_id=reviewer_id)
        st.session_state.page_images = {}
        st.success(f"Loaded {path.name}")

    doc: Optional[ReviewedDocument] = st.session_state.reviewed_doc
    if doc is None:
        st.info("Load a Phase 8 verified JSON file to begin review.")
        return

    page_numbers = [p.page_number for p in doc.pages]
    selected_page_num = st.selectbox("Page", page_numbers)
    page = next(p for p in doc.pages if p.page_number == selected_page_num)
    page_idx = page_numbers.index(selected_page_num)

    if pdf_path:
        renderer = PageRenderer(dpi=doc.render_dpi)
        if selected_page_num not in st.session_state.page_images:
            try:
                st.session_state.page_images[selected_page_num] = renderer.render_page(
                    pdf_path, selected_page_num
                )
            except Exception as exc:
                st.warning(f"Could not render page image: {exc}")
        page_image = st.session_state.page_images.get(selected_page_num)
    else:
        page_image = None
        st.warning("Provide a PDF path to render page overlays and crops.")

    block_ids = [b.block_id for b in page.blocks]
    selected_block_id = st.selectbox("Block", ["—"] + block_ids)
    selected_block_id = None if selected_block_id == "—" else selected_block_id

    col_image, col_details = st.columns([3, 2])

    with col_image:
        if page_image is not None:
            rendered = _draw_overlays(page_image, page, selected_block_id)
            st.image(rendered, use_container_width=True)
        else:
            st.write("Page image unavailable.")

    with col_details:
        st.subheader("CRITICAL contradictions")
        critical_items = _critical_sidebar_items(page)
        if critical_items:
            for scope, code, message in critical_items:
                st.markdown(f"**[{scope}] {code}** — {message}")
        else:
            st.write("None")

        st.subheader("Page status")
        pending = ReviewEnforcer.unsafe_blocks_pending(page)
        st.write(f"needs_review: `{page.needs_review}`")
        st.write(f"page_review_decision: `{page.page_review_decision.value}`")
        st.write(f"unsafe blocks pending: `{len(pending)}`")

        if selected_block_id:
            block = next(b for b in page.blocks if b.block_id == selected_block_id)
            st.subheader(f"Block {block.block_id}")
            st.write(f"safe: `{block.is_safe}` | type: `{block.block_type.value}`")
            st.write(f"**final_text (machine):** {block.final_text!r}")
            st.write(f"**extracted_text:** {block.extracted_text!r}")
            st.write(f"**ocr_text:** {block.ocr_text!r}")
            codes = [c.code for c in block.contradictions]
            st.write(f"**contradiction codes:** {codes or '[]'}")
            if block.review:
                st.write(f"**review decision:** {block.review.decision.value}")

            if page_image is not None:
                crop = _crop_block(page_image, page, selected_block_id)
                if crop is not None:
                    st.image(crop, caption="Block crop", use_container_width=True)

            note = st.text_area("Reviewer note", key=f"note-{selected_block_id}")
            corrected_text = st.text_input(
                "Corrected text (CORRECT only)",
                value="",
                key=f"corr-text-{selected_block_id}",
            )
            corrected_type = st.selectbox(
                "Corrected block type (optional)",
                ["—"] + [t.value for t in BlockType],
                key=f"corr-type-{selected_block_id}",
            )

            c1, c2, c3 = st.columns(3)
            if c1.button("Approve", key=f"approve-{selected_block_id}"):
                page = ReviewEnforcer.apply_block_review(
                    page,
                    selected_block_id,
                    ReviewDecision.APPROVED,
                    reviewer_id,
                )
                st.success("Block approved.")
            if c2.button("Reject", key=f"reject-{selected_block_id}"):
                page = ReviewEnforcer.apply_block_review(
                    page,
                    selected_block_id,
                    ReviewDecision.REJECTED,
                    reviewer_id,
                    reviewer_note=note or None,
                )
                st.warning("Block rejected.")
            if c3.button("Correct", key=f"correct-{selected_block_id}"):
                ctype = None
                if corrected_type != "—":
                    ctype = BlockType(corrected_type)
                page = ReviewEnforcer.apply_block_review(
                    page,
                    selected_block_id,
                    ReviewDecision.CORRECTED,
                    reviewer_id,
                    corrected_text=corrected_text or None,
                    corrected_block_type=ctype,
                    reviewer_note=note or None,
                )
                st.success("Block corrected (overlay only).")

    doc.pages[page_idx] = page
    st.session_state.reviewed_doc = doc

    can_complete = ReviewEnforcer.can_complete_page_review(page)
    st.divider()
    complete_disabled = not can_complete
    if st.button("Complete Page Review", disabled=complete_disabled):
        try:
            doc.pages[page_idx] = ReviewEnforcer.complete_page_review(page, reviewer_id)
            st.session_state.reviewed_doc = doc
            st.success("Page review completed.")
        except IncompleteReviewError as exc:
            st.error(str(exc))

    if complete_disabled:
        st.caption("Complete Page Review is disabled until all unsafe blocks have explicit decisions.")

    export_name = st.text_input("Export filename", value="reviewed.json")
    if st.button("Export reviewed JSON (finalize)"):
        try:
            finalized = ReviewEnforcer.finalize_document(doc)
            out_path = Path(export_name)
            out_path.write_text(finalized.model_dump_json(indent=2), encoding="utf-8")
            st.success(f"Exported {out_path}")
        except IncompleteReviewError as exc:
            st.error(str(exc))


if __name__ == "__main__":
    main()
