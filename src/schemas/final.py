from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field

from src.schemas.layout import BlockType
from src.schemas.review import BlockReview, ReviewDecision, ReviewedBlock, ReviewedDocument, ReviewedPage


class TextResolution(str, Enum):
    """How export_text was resolved for an included block."""

    MACHINE_FINAL = "machine_final"
    REVIEW_CORRECTION = "review_correction"
    EXCLUDED = "excluded"


class AssemblyWarning(BaseModel):
    code: str
    message: str
    page_number: Optional[int] = None
    block_id: Optional[str] = None


class AssemblyMetadata(BaseModel):
    assembled_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    assembler_version: str = "1.0.0"
    source_reviewed_filename: Optional[str] = None
    source_verified_filename: Optional[str] = None
    warnings: List[AssemblyWarning] = Field(default_factory=list)
    excluded_block_ids: List[str] = Field(default_factory=list)
    included_block_count: int = 0
    excluded_block_count: int = 0


class FinalBlock(BaseModel):
    """
    One block in the final export artifact.

    `source` preserves the full Phase 9 reviewed block (machine evidence + review overlay).
    `export_text` / `export_block_type` are resolved values for downstream use only.
    """

    block_id: str
    page_number: int
    reading_order_index: int
    included_in_export: bool
    export_text: Optional[str] = None
    export_block_type: BlockType
    text_resolution: TextResolution
    source: ReviewedBlock
    review: Optional[BlockReview] = None


class FinalPage(BaseModel):
    """Finalized page with ordered blocks and preserved page-level provenance."""

    page_number: int
    page_review_decision: ReviewDecision
    page_reviewer_id: Optional[str] = None
    blocks: List[FinalBlock] = Field(default_factory=list)
    source: ReviewedPage


class FinalDocument(BaseModel):
    """Terminal export artifact produced from a completed Phase 9 review."""

    filename: str
    total_pages: int
    render_dpi: int
    metadata: AssemblyMetadata
    pages: List[FinalPage] = Field(default_factory=list)
    source: ReviewedDocument
