from __future__ import annotations

from enum import Enum
from typing import List

from pydantic import BaseModel, Field

from src.schemas.linking import LinkedBlock, LinkedPage


class Severity(str, Enum):
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class Contradiction(BaseModel):
    code: str
    message: str
    severity: Severity
    affected_block_ids: List[str] = Field(default_factory=list)


class VerifiedBlock(LinkedBlock):
    block_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    contradictions: List[Contradiction] = Field(default_factory=list)
    is_safe: bool = True

    @classmethod
    def from_linked_block(cls, block: LinkedBlock) -> "VerifiedBlock":
        payload = block.model_dump()
        return cls(**payload)


class VerifiedPage(LinkedPage):
    page_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    page_contradictions: List[Contradiction] = Field(default_factory=list)
    needs_review: bool = False


class VerifiedDocument(BaseModel):
    filename: str
    total_pages: int
    render_dpi: int
    pages: List[VerifiedPage] = Field(default_factory=list)
