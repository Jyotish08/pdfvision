from __future__ import annotations

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field

from src.schemas.core import BoundingBox


class BlockType(str, Enum):
    """
    Semantic type of a detected layout region.
    These map directly to Surya's label vocabulary, with UNKNOWN as a safe fallback
    for any label that cannot be deterministically mapped.
    """
    TEXT = "Text"
    TITLE = "Title"
    HEADER = "Header"
    FOOTER = "Footer"
    TABLE = "Table"
    FIGURE = "Figure"
    CAPTION = "Caption"
    SIDEBAR = "Sidebar"
    BACKGROUND = "Background"
    # Assigned when Surya returns a label not in this enum
    UNKNOWN = "Unknown"


class DetectionSource(str, Enum):
    """
    Tracks the origin of each detected block. Critical for Phase 8 contradiction analysis.
    """
    SURYA = "surya"           # Primary: produced by Surya layout model
    HEURISTIC = "heuristic"   # Supplementary: rule-based from pdfplumber rects
    FALLBACK = "fallback"     # Whole-page fallback when no blocks are detected


class SemanticBlock(BaseModel):
    """
    A single detected semantic region on a page.
    Bounding box is in pixel coordinates of the rendered image (150 DPI by default).
    This coordinate space is the canonical reference for all downstream phases.
    """
    block_id: str = Field(
        ...,
        description="Deterministic ID: 'p{page_number}_b{index:04d}'"
    )
    block_type: BlockType
    bbox: BoundingBox
    page_number: int = Field(..., ge=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    detection_source: DetectionSource = DetectionSource.SURYA

    # Set True when confidence < threshold or label could not be mapped
    needs_review: bool = False

    # Human-readable explanation of why needs_review was set
    review_reason: Optional[str] = None

    # Raw label from the detector, preserved for auditability
    raw_label: Optional[str] = None


class PageLayout(BaseModel):
    """
    All detected semantic blocks for a single rendered page.
    Preserves render metadata for coordinate consistency with Phase 1.
    """
    page_number: int = Field(..., ge=1)
    blocks: List[SemanticBlock] = Field(default_factory=list)

    # Rendered image dimensions — canonical pixel space for this page
    render_width_px: int = Field(..., gt=0)
    render_height_px: int = Field(..., gt=0)
    render_dpi: int = Field(..., gt=0)

    # True if the page itself needs attention (e.g., 0 blocks detected, or all unknown)
    page_needs_review: bool = False
    page_review_reason: Optional[str] = None


class DocumentLayout(BaseModel):
    """
    Layout detection results for the entire document.
    The authoritative Phase 2 output, consumed by Phase 3 (text-to-layout mapping).
    """
    filename: str
    total_pages: int
    render_dpi: int
    pages: List[PageLayout] = Field(default_factory=list)
