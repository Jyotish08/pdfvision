from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field

from src.schemas.layout import BlockType
from src.schemas.verification import VerifiedBlock, VerifiedDocument, VerifiedPage


class ReviewDecision(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    CORRECTED = "CORRECTED"
    PENDING = "PENDING"


class BlockReview(BaseModel):
    """Human review overlay for a single block. Never mutates machine evidence."""

    decision: ReviewDecision
    reviewer_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    corrected_text: Optional[str] = None
    corrected_block_type: Optional[BlockType] = None
    reviewer_note: Optional[str] = None


class ReviewedBlock(VerifiedBlock):
    review: Optional[BlockReview] = None


class ReviewedPage(VerifiedPage):
    blocks: List[ReviewedBlock] = Field(default_factory=list)
    page_review_decision: ReviewDecision = ReviewDecision.PENDING
    page_reviewer_id: Optional[str] = None

    @classmethod
    def from_verified_page(cls, page: VerifiedPage) -> "ReviewedPage":
        payload = page.model_dump()
        payload["blocks"] = [ReviewedBlock(**b.model_dump()) for b in page.blocks]
        payload["page_review_decision"] = ReviewDecision.PENDING
        payload["page_reviewer_id"] = None
        return cls(**payload)


class ReviewedDocument(BaseModel):
    filename: str
    total_pages: int
    render_dpi: int
    pages: List[ReviewedPage] = Field(default_factory=list)
    source_verified_filename: Optional[str] = None

    @classmethod
    def from_verified_document(
        cls,
        verified: VerifiedDocument,
        *,
        source_verified_filename: Optional[str] = None,
    ) -> "ReviewedDocument":
        return cls(
            filename=verified.filename,
            total_pages=verified.total_pages,
            render_dpi=verified.render_dpi,
            pages=[ReviewedPage.from_verified_page(p) for p in verified.pages],
            source_verified_filename=source_verified_filename,
        )
