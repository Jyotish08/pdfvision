"""PDF Vision CLI.

Subcommands:
  extract     Phase 1 — Digital text extraction.
  layout      Phase 2 — Layout detection on rendered pages.
  map         Phase 3 — Text-to-layout mapping.
  reconcile   Phase 4 — Selective OCR fallback and reconciliation.
  order       Phase 5 — Deterministic reading-order reconstruction.
  review      Phase 9 — Human review layer export (non-destructive overlay).
  assemble    Phase 10 — Final document assembly from reviewed output.
"""
from __future__ import annotations

import argparse
import sys

from src.ingest.validator import PDFValidator
from src.extract.digital import DigitalExtractor
from src.output.serializer import JSONSerializer


def cmd_extract(args: argparse.Namespace) -> int:
    """Phase 1: Extract digital text spans from a PDF."""
    try:
        print(f"Validating {args.pdf_path}...")
        PDFValidator.validate(args.pdf_path)

        print("Extracting digital text spans...")
        extractor = DigitalExtractor()
        result = extractor.extract(args.pdf_path)

        print(f"Extracted {result.total_pages} pages.")

        print(f"Serializing output to {args.output}...")
        JSONSerializer.serialize(result, args.output)

        print("Done!")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def cmd_layout(args: argparse.Namespace) -> int:
    """Phase 2: Detect semantic layout blocks on rendered page images."""
    try:
        from src.extract.layout_pipeline import LayoutPipeline
        from src.output.layout_serializer import LayoutSerializer

        print(f"Validating {args.pdf_path}...")
        PDFValidator.validate(args.pdf_path)

        print(f"Running layout detection at {args.dpi} DPI...")
        pipeline = LayoutPipeline(dpi=args.dpi)
        layout = pipeline.run(args.pdf_path)

        print(f"Detected layout for {layout.total_pages} pages.")

        flagged_pages = sum(1 for p in layout.pages if p.page_needs_review)
        if flagged_pages:
            print(f"  ⚠  {flagged_pages} page(s) flagged for review.")

        print(f"Saving layout to {args.output}...")
        LayoutSerializer.save(layout, args.output)

        print("Done! Run scripts/verify_layout.py to inspect bounding boxes visually.")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

def cmd_map(args: argparse.Namespace) -> int:
    """Phase 3: Map Phase 1 digital spans into Phase 2 layout blocks."""
    import json
    try:
        from src.schemas.core import DocumentExtractionResult
        from src.schemas.layout import DocumentLayout
        from src.extract.mapper import TextToLayoutMapper
        from src.output.layout_serializer import LayoutSerializer

        print(f"Loading Phase 1 extraction from {args.extraction}...")
        with open(args.extraction) as f:
            digital_doc = DocumentExtractionResult.model_validate(json.load(f))

        print(f"Loading Phase 2 layout from {args.layout}...")
        with open(args.layout) as f:
            document_layout = DocumentLayout.model_validate(json.load(f))

        print("Running Phase 3 text-to-layout mapper...")
        mapper = TextToLayoutMapper()
        mapped_doc = mapper.map(digital_doc, document_layout)

        total_orphans = sum(len(p.orphan_spans) for p in mapped_doc.pages)
        flagged_pages = sum(1 for p in mapped_doc.pages if p.page_needs_review)
        print(f"  Mapped {mapped_doc.total_pages} pages.")
        if total_orphans:
            print(f"  ⚠  {total_orphans} orphan span(s) detected across document.")
        if flagged_pages:
            print(f"  ⚠  {flagged_pages} page(s) flagged for review.")

        print(f"Saving mapped document to {args.output}...")
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(mapped_doc.model_dump_json(indent=2))

        print("Done! Run scripts/verify_mapping.py to inspect centroid assignments visually.")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def cmd_reconcile(args: argparse.Namespace) -> int:
    """Phase 4: Selective OCR fallback and reconciliation."""
    import json
    try:
        from src.schemas.mapping import MappedDocument
        from src.extract.ocr_fallback import OcrFallbackReconciler
        from src.ingest.renderer import PageRenderer

        print(f"Loading Phase 3 mapped document from {args.mapped}...")
        with open(args.mapped) as f:
            mapped_doc = MappedDocument.model_validate(json.load(f))

        print("Initializing OCR reconciler (requires Tesseract 5)...")
        reconciler = OcrFallbackReconciler()

        renderer = PageRenderer(dpi=args.dpi)
        page_image_cache: dict = {}

        def image_provider(page_num: int):
            if page_num not in page_image_cache:
                try:
                    page_image_cache[page_num] = renderer.render_page(args.pdf, page_num)
                except Exception as e:
                    print(f"  Warning: could not render page {page_num}: {e}")
                    page_image_cache[page_num] = None
            return page_image_cache[page_num]

        print("Running Phase 4 reconciliation...")
        reconciled = reconciler.reconcile(mapped_doc, image_provider)

        pages_with_ocr = sum(1 for p in reconciled.pages if p.page_ocr_triggered)
        flagged = sum(1 for p in reconciled.pages if p.page_needs_review)
        print(f"  Reconciled {reconciled.total_pages} pages.")
        if pages_with_ocr:
            print(f"  ⚠  OCR triggered on {pages_with_ocr} page(s).")
        else:
            print("  ✓  No OCR triggered — clean born-digital document.")
        if flagged:
            print(f"  ⚠  {flagged} page(s) flagged for review.")

        print(f"Saving reconciled document to {args.output}...")
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(reconciled.model_dump_json(indent=2))

        print("Done! Run scripts/verify_ocr.py to inspect OCR decisions visually.")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def cmd_order(args: argparse.Namespace) -> int:
    """Phase 5: Deterministic reading-order reconstruction."""
    import json
    try:
        from src.schemas.reconciliation import ReconciledDocument
        from src.order.sequencer import XYCutSequencer

        print(f"Loading Phase 4 reconciled document from {args.reconciled}...")
        with open(args.reconciled) as f:
            reconciled = ReconciledDocument.model_validate(json.load(f))

        print("Running Phase 5 XY-cut sequencer...")
        ordered = XYCutSequencer().sequence(reconciled)

        ambiguous_pages = sum(1 for p in ordered.pages if p.reading_order_ambiguous)
        print(f"  Sequenced {ordered.total_pages} pages.")
        if ambiguous_pages:
            print(f"  ! {ambiguous_pages} page(s) marked reading-order ambiguous.")
        else:
            print("  OK all pages sequenced without ambiguity.")

        print(f"Saving ordered document to {args.output}...")
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(ordered.model_dump_json(indent=2))

        print("Done! Run scripts/verify_order.py to inspect column flow visually.")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def cmd_tables(args: argparse.Namespace) -> int:
    """Phase 6: Table structure reconstruction."""
    import json
    try:
        from src.schemas.ordering import OrderedDocument
        from src.extract.tables import TableStructureReconstructor

        print(f"Loading Phase 5 ordered document from {args.ordered}...")
        with open(args.ordered) as f:
            ordered_doc = OrderedDocument.model_validate(json.load(f))

        print("Running Phase 6 table reconstructor...")
        table_doc = TableStructureReconstructor().reconstruct(ordered_doc)

        total_tables = 0
        downgraded = 0
        for page in table_doc.pages:
            for block in page.blocks:
                if block.block_type.value == "Table":
                    total_tables += 1
                    if block.downgraded_to_text:
                        downgraded += 1

        print(f"  Processed {table_doc.total_pages} pages.")
        print(f"  Table blocks: {total_tables}")
        print(f"  Downgraded-to-text tables: {downgraded}")

        print(f"Saving table document to {args.output}...")
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(table_doc.model_dump_json(indent=2))

        print("Done! Run scripts/verify_tables.py to inspect reconstructed cells visually.")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def cmd_links(args: argparse.Namespace) -> int:
    """Phase 7: Figure/Caption linking."""
    import json
    try:
        from src.schemas.tables import TableDocument
        from src.extract.linker import FigureCaptionLinker

        print(f"Loading Phase 6 table document from {args.tables}...")
        with open(args.tables) as f:
            table_doc = TableDocument.model_validate(json.load(f))

        print("Running Phase 7 figure/caption linker...")
        linked_doc = FigureCaptionLinker().link(table_doc)

        total_figures = 0
        linked_figures = 0
        decorative = 0
        for page in linked_doc.pages:
            for block in page.blocks:
                if block.block_type.value == "Figure":
                    total_figures += 1
                    if block.is_decorative:
                        decorative += 1
                    if block.linked_caption_id is not None:
                        linked_figures += 1

        print(f"  Processed {linked_doc.total_pages} pages.")
        print(f"  Figure blocks: {total_figures}")
        print(f"  Linked figures: {linked_figures}")
        print(f"  Decorative figures: {decorative}")

        print(f"Saving linked document to {args.output}...")
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(linked_doc.model_dump_json(indent=2))

        print("Done! Run scripts/verify_links.py to inspect figure/caption links visually.")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def cmd_assemble(args: argparse.Namespace) -> int:
    """Phase 10: Final document assembly from reviewed output."""
    import json
    try:
        from src.assemble.assembler import DocumentAssembler, IncompleteAssemblyError, export_markdown
        from src.schemas.review import ReviewedDocument

        print(f"Loading Phase 9 reviewed document from {args.reviewed}...")
        with open(args.reviewed) as f:
            reviewed = ReviewedDocument.model_validate(json.load(f))

        print("Running Phase 10 final assembly...")
        final = DocumentAssembler().assemble(
            reviewed,
            source_reviewed_filename=args.reviewed,
        )

        print(f"  Included blocks: {final.metadata.included_block_count}")
        print(f"  Excluded blocks: {final.metadata.excluded_block_count}")
        if final.metadata.excluded_block_ids:
            print(f"  Excluded block IDs: {', '.join(final.metadata.excluded_block_ids)}")

        print(f"Saving final document to {args.output}...")
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(final.model_dump_json(indent=2))

        if args.markdown:
            md_path = args.markdown
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(export_markdown(final))
            print(f"Saved markdown export to {md_path}")

        print("Done! Final document assembled.")
        return 0
    except IncompleteAssemblyError as e:
        print(f"Assembly blocked: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def cmd_review(args: argparse.Namespace) -> int:
    """Phase 9: Initialize human review layer from verified output."""
    import json
    try:
        from src.schemas.verification import VerifiedDocument
        from src.review.enforcer import IncompleteReviewError, ReviewEnforcer

        print(f"Loading Phase 8 verified document from {args.verified}...")
        with open(args.verified) as f:
            verified = VerifiedDocument.model_validate(json.load(f))

        reviewed = ReviewEnforcer.load_from_verified(
            verified,
            source_verified_filename=args.verified,
            auto_approve_safe=not args.no_auto_approve,
            reviewer_id=args.reviewer_id,
        )

        if args.finalize:
            reviewed = ReviewEnforcer.finalize_document(reviewed)

        pending_pages = sum(
            1 for p in reviewed.pages if p.page_review_decision.value == "PENDING"
        )
        unsafe_pending = sum(len(ReviewEnforcer.unsafe_blocks_pending(p)) for p in reviewed.pages)
        print(f"  Review pages: {reviewed.total_pages}")
        print(f"  Pages still pending approval: {pending_pages}")
        print(f"  Unsafe blocks awaiting decision: {unsafe_pending}")

        print(f"Saving reviewed document to {args.output}...")
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(reviewed.model_dump_json(indent=2))

        if args.finalize:
            print("Done! Review document finalized for downstream assembly.")
            return 0

        if pending_pages or unsafe_pending:
            print("Done! Review layer initialized; human decisions still required.")
            return 1
        print("Done! All pages are review-complete.")
        return 0
    except IncompleteReviewError as e:
        print(f"Review incomplete: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def cmd_verify(args: argparse.Namespace) -> int:
    """Phase 8: Verification & consensus."""
    import json
    try:
        from src.schemas.linking import LinkedDocument
        from src.verify.consensus import ConsensusVerifier

        print(f"Loading Phase 7 linked document from {args.linked}...")
        with open(args.linked) as f:
            linked_doc = LinkedDocument.model_validate(json.load(f))

        print("Running Phase 8 verification...")
        verified = ConsensusVerifier().verify(linked_doc)

        pages_needing_review = sum(1 for p in verified.pages if p.needs_review)
        unsafe_blocks = sum(1 for p in verified.pages for b in p.blocks if not b.is_safe)
        print(f"  Verified {verified.total_pages} pages.")
        print(f"  Pages needing review: {pages_needing_review}")
        print(f"  Unsafe blocks: {unsafe_blocks}")

        print(f"Saving verified document to {args.output}...")
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(verified.model_dump_json(indent=2))

        if pages_needing_review:
            print("Done! Verification flagged unsafe content; review is required.")
            return 1
        print("Done! Verification passed with no page-level review requirement.")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="pdf_vision",
        description="PDF Vision — Semantic Document Intelligence System",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── Phase 1: extract ──────────────────────────────────────────────────────
    p_extract = subparsers.add_parser("extract", help="Phase 1: Digital text extraction.")
    p_extract.add_argument("pdf_path", help="Path to the PDF file.")
    p_extract.add_argument("--output", default="extraction.json", help="Output JSON path.")

    # ── Phase 2: layout ───────────────────────────────────────────────────────
    p_layout = subparsers.add_parser("layout", help="Phase 2: Layout detection.")
    p_layout.add_argument("pdf_path", help="Path to the PDF file.")
    p_layout.add_argument("--output", default="layout.json", help="Output JSON path.")
    p_layout.add_argument("--dpi", type=int, default=150, help="Render DPI (default: 150).")

    # ── Phase 3: map ───────────────────────────────────────────────────────
    p_map = subparsers.add_parser("map", help="Phase 3: Text-to-layout mapping.")
    p_map.add_argument("--extraction", required=True, help="Phase 1 extraction JSON path.")
    p_map.add_argument("--layout",     required=True, help="Phase 2 layout JSON path.")
    p_map.add_argument("--output",     default="mapped.json", help="Output JSON path.")

    # ── Phase 4: reconcile ───────────────────────────────────────────────────
    p_rec = subparsers.add_parser("reconcile", help="Phase 4: Selective OCR fallback.")
    p_rec.add_argument("--mapped", required=True, help="Phase 3 mapped JSON path.")
    p_rec.add_argument("--pdf",    required=True, help="PDF file path (for page rendering).")
    p_rec.add_argument("--output", default="reconciled.json", help="Output JSON path.")
    p_rec.add_argument("--dpi",    type=int, default=150, help="Render DPI (must match Phase 2).")

    # ── Phase 5: order ───────────────────────────────────────────────────────
    p_ord = subparsers.add_parser("order", help="Phase 5: Reading-order reconstruction.")
    p_ord.add_argument("--reconciled", required=True, help="Phase 4 reconciled JSON path.")
    p_ord.add_argument("--output", default="ordered.json", help="Output JSON path.")
    p_tbl = subparsers.add_parser("tables", help="Phase 6: Table structure reconstruction.")
    p_tbl.add_argument("--ordered", required=True, help="Phase 5 ordered JSON path.")
    p_tbl.add_argument("--output", default="tables.json", help="Output JSON path.")
    p_lnk = subparsers.add_parser("links", help="Phase 7: Figure/Caption linking.")
    p_lnk.add_argument("--tables", required=True, help="Phase 6 tables JSON path.")
    p_lnk.add_argument("--output", default="linked.json", help="Output JSON path.")
    p_vrf = subparsers.add_parser("verify", help="Phase 8: Verification & consensus.")
    p_vrf.add_argument("--linked", required=True, help="Phase 7 linked JSON path.")
    p_vrf.add_argument("--output", default="verified.json", help="Output JSON path.")
    p_rev = subparsers.add_parser("review", help="Phase 9: Human review layer.")
    p_rev.add_argument("--verified", required=True, help="Phase 8 verified JSON path.")
    p_rev.add_argument("--output", default="reviewed.json", help="Output JSON path.")
    p_rev.add_argument("--reviewer-id", default="cli-reviewer", help="Reviewer identifier.")
    p_rev.add_argument(
        "--no-auto-approve",
        action="store_true",
        help="Do not auto-approve pages with needs_review == False.",
    )
    p_rev.add_argument(
        "--finalize",
        action="store_true",
        help="Reject export unless every page review is complete.",
    )
    p_asm = subparsers.add_parser("assemble", help="Phase 10: Final document assembly.")
    p_asm.add_argument("--reviewed", required=True, help="Phase 9 reviewed JSON path.")
    p_asm.add_argument("--output", default="final.json", help="Output final JSON path.")
    p_asm.add_argument(
        "--markdown",
        default="",
        help="Optional markdown export path (e.g. final.md).",
    )

    args = parser.parse_args()

    dispatch = {
        "extract":   cmd_extract,
        "layout":    cmd_layout,
        "map":       cmd_map,
        "reconcile": cmd_reconcile,
        "order":     cmd_order,
        "tables":    cmd_tables,
        "links":     cmd_links,
        "verify":    cmd_verify,
        "review":    cmd_review,
        "assemble":  cmd_assemble,
    }
    sys.exit(dispatch[args.command](args))


if __name__ == "__main__":
    main()
