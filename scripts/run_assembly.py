"""
scripts/run_assembly.py

Phase 10 final assembly runner.
Loads Phase 9 reviewed output and writes the final export artifact.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10 final document assembly.")
    parser.add_argument("--reviewed", required=True, help="Phase 9 reviewed JSON path.")
    parser.add_argument("--output", default="final.json", help="Output final JSON path.")
    parser.add_argument(
        "--markdown",
        default="",
        help="Optional markdown export path (e.g. final.md).",
    )
    args = parser.parse_args()

    reviewed_path = Path(args.reviewed)
    if not reviewed_path.exists():
        print(f"Error: file not found: {reviewed_path}", file=sys.stderr)
        return 2

    try:
        from src.assemble.assembler import DocumentAssembler, IncompleteAssemblyError, export_markdown
        from src.schemas.review import ReviewedDocument
    except ImportError as exc:
        print(f"Import error: {exc}", file=sys.stderr)
        return 2

    with reviewed_path.open("r", encoding="utf-8") as f:
        reviewed = ReviewedDocument.model_validate(json.load(f))

    assembler = DocumentAssembler()
    try:
        final = assembler.assemble(
            reviewed,
            source_reviewed_filename=str(reviewed_path),
        )
    except IncompleteAssemblyError as exc:
        print(f"Assembly blocked: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(final.model_dump_json(indent=2))

    print(f"Saved final document: {out_path}")
    print(f"  Included blocks: {final.metadata.included_block_count}")
    print(f"  Excluded blocks: {final.metadata.excluded_block_count}")
    if final.metadata.excluded_block_ids:
        print(f"  Excluded IDs: {', '.join(final.metadata.excluded_block_ids)}")

    if args.markdown:
        md_path = Path(args.markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(export_markdown(final), encoding="utf-8")
        print(f"Saved markdown export: {md_path}")

    print("Result: ASSEMBLY COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
