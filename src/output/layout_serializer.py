from __future__ import annotations

import json
import logging
from pathlib import Path

from src.schemas.layout import DocumentLayout

logger = logging.getLogger(__name__)


class LayoutSerializer:
    """
    Serializes DocumentLayout to JSON.
    Uses Pydantic's model_dump_json for strict, schema-consistent output.
    """

    @staticmethod
    def save(layout: DocumentLayout, output_path: str) -> None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        with out.open("w", encoding="utf-8") as f:
            f.write(layout.model_dump_json(indent=2))

        logger.info("Layout saved to '%s'.", output_path)

    @staticmethod
    def load(input_path: str) -> DocumentLayout:
        """Load a previously serialized DocumentLayout from JSON."""
        p = Path(input_path)
        if not p.exists():
            raise FileNotFoundError(f"Layout file not found: {input_path}")

        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)

        return DocumentLayout.model_validate(data)
