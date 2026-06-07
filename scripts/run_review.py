"""
scripts/run_review.py

Phase 9 review runner.
Loads Phase 8 verified output and initializes or finalizes the review overlay layer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 9 human review layer runner.")
    parser.add_argument("--verified", required=True, help="Phase 8 verified JSON path.")
    parser.add_argument("--output", default="reviewed.json", help="Output reviewed JSON path.")
    parser.add_argument("--reviewer-id", default="script-reviewer", help="Reviewer identifier.")
    parser.add_argument(
        "--no-auto-approve",
        action="store_true",
        help="Do not auto-approve pages with needs_review == False.",
    )
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="Fail unless all pages have completed review decisions.",
    )
    args = parser.parse_args()

    verified_path = Path(args.verified)
    if not verified_path.exists():
        print(f"Error: file not found: {verified_path}", file=sys.stderr)
        return 2

    try:
        from src.review.enforcer import IncompleteReviewError, ReviewEnforcer
        from src.schemas.verification import VerifiedDocument
    except ImportError as exc:
        print(f"Import error: {exc}", file=sys.stderr)
        return 2

    with verified_path.open("r", encoding="utf-8") as f:
        verified = VerifiedDocument.model_validate(json.load(f))

    reviewed = ReviewEnforcer.load_from_verified(
        verified,
        source_verified_filename=str(verified_path),
        auto_approve_safe=not args.no_auto_approve,
        reviewer_id=args.reviewer_id,
    )

    if args.finalize:
        try:
            reviewed = ReviewEnforcer.finalize_document(reviewed)
        except IncompleteReviewError as exc:
            print(f"Finalize blocked: {exc}", file=sys.stderr)
            return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(reviewed.model_dump_json(indent=2))

    pending = sum(1 for p in reviewed.pages if p.page_review_decision.value == "PENDING")
    unsafe = sum(len(ReviewEnforcer.unsafe_blocks_pending(p)) for p in reviewed.pages)
    print(f"Saved reviewed output: {out_path}")
    print(f"Pages pending approval: {pending}")
    print(f"Unsafe blocks awaiting decision: {unsafe}")

    if args.finalize:
        print("Result: REVIEW COMPLETE")
        return 0
    if pending or unsafe:
        print("Result: REVIEW INCOMPLETE")
        return 1
    print("Result: REVIEW COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
