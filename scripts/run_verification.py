"""
scripts/run_verification.py

Phase 8 verification runner.
Loads Phase 7 linked output, runs deterministic consensus checks,
and prints explicit safety state for each page and block.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 8 verification & consensus runner.")
    parser.add_argument("--linked", required=True, help="Phase 7 linked JSON path.")
    parser.add_argument("--output", default="", help="Optional output path for verified JSON.")
    args = parser.parse_args()

    linked_path = Path(args.linked)
    if not linked_path.exists():
        print(f"Error: file not found: {linked_path}", file=sys.stderr)
        return 2

    try:
        from src.schemas.linking import LinkedDocument
        from src.verify.consensus import ConsensusVerifier
    except ImportError as exc:
        print(f"Import error: {exc}", file=sys.stderr)
        return 2

    with linked_path.open("r", encoding="utf-8") as f:
        linked_doc = LinkedDocument.model_validate(json.load(f))

    verified = ConsensusVerifier().verify(linked_doc)
    any_unsafe = False

    print(f"Document: {verified.filename}")
    print(f"Pages: {verified.total_pages}")
    for page in verified.pages:
        print(
            f"\nPage {page.page_number}: confidence={page.page_confidence:.2f}, "
            f"needs_review={page.needs_review}"
        )
        if page.page_contradictions:
            print("  Page contradictions:")
            for c in page.page_contradictions:
                ids = ",".join(c.affected_block_ids) if c.affected_block_ids else "-"
                print(f"    - [{c.severity}] {c.code} (blocks={ids}) :: {c.message}")
        else:
            print("  Page contradictions: none")

        unsafe_blocks = [b for b in page.blocks if not b.is_safe]
        if unsafe_blocks:
            any_unsafe = True
            print("  Unsafe blocks:")
            for b in unsafe_blocks:
                print(
                    f"    - {b.block_id} ({b.block_type.value}) "
                    f"confidence={b.block_confidence:.2f}"
                )
                for c in b.contradictions:
                    ids = ",".join(c.affected_block_ids) if c.affected_block_ids else "-"
                    print(f"      * [{c.severity}] {c.code} (blocks={ids}) :: {c.message}")
        else:
            print("  Unsafe blocks: none")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            f.write(verified.model_dump_json(indent=2))
        print(f"\nSaved verified output: {out_path}")

    if any(p.needs_review for p in verified.pages):
        print("\nResult: UNSAFE - one or more pages need review.")
        return 1

    print("\nResult: SAFE - no page requires review.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
