"""
Phase 1 core schemas.
Phase 2 layout schemas.
Phase 3 mapping schemas.
Phase 4 reconciliation schemas.
"""
from src.schemas.core import BoundingBox, TextSpan, DigitalExtractionResult, DocumentExtractionResult
from src.schemas.layout import BlockType, DetectionSource, SemanticBlock, PageLayout, DocumentLayout
from src.schemas.mapping import MappedBlock, MappedPage, MappedDocument
from src.schemas.reconciliation import OcrSpan, ReconciledBlock, ReconciledPage, ReconciledDocument
from src.schemas.ordering import OrderedBlock, OrderedPage, OrderedDocument
from src.schemas.tables import TableCell, TableStructure, TableBlock, TablePage, TableDocument
from src.schemas.linking import LinkedBlock, LinkedPage, LinkedDocument
from src.schemas.verification import Severity, Contradiction, VerifiedBlock, VerifiedPage, VerifiedDocument
from src.schemas.review import (
    ReviewDecision,
    BlockReview,
    ReviewedBlock,
    ReviewedPage,
    ReviewedDocument,
)
from src.schemas.final import (
    TextResolution,
    AssemblyWarning,
    AssemblyMetadata,
    FinalBlock,
    FinalPage,
    FinalDocument,
)

__all__ = [
    # Phase 1
    "BoundingBox",
    "TextSpan",
    "DigitalExtractionResult",
    "DocumentExtractionResult",
    # Phase 2
    "BlockType",
    "DetectionSource",
    "SemanticBlock",
    "PageLayout",
    "DocumentLayout",
    # Phase 3
    "MappedBlock",
    "MappedPage",
    "MappedDocument",
    # Phase 4
    "OcrSpan",
    "ReconciledBlock",
    "ReconciledPage",
    "ReconciledDocument",
    # Phase 5
    "OrderedBlock",
    "OrderedPage",
    "OrderedDocument",
    # Phase 6
    "TableCell",
    "TableStructure",
    "TableBlock",
    "TablePage",
    "TableDocument",
    # Phase 7
    "LinkedBlock",
    "LinkedPage",
    "LinkedDocument",
    # Phase 8
    "Severity",
    "Contradiction",
    "VerifiedBlock",
    "VerifiedPage",
    "VerifiedDocument",
    # Phase 9
    "ReviewDecision",
    "BlockReview",
    "ReviewedBlock",
    "ReviewedPage",
    "ReviewedDocument",
    # Phase 10
    "TextResolution",
    "AssemblyWarning",
    "AssemblyMetadata",
    "FinalBlock",
    "FinalPage",
    "FinalDocument",
]
