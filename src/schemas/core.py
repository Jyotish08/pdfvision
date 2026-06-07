from pydantic import BaseModel, Field, model_validator
from typing import List, Optional

class BoundingBox(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode='after')
    def validate_coords(self):
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"Invalid bounding box coordinates: ({self.x0}, {self.y0}, {self.x1}, {self.y1})")
        return self

class TextSpan(BaseModel):
    text: str
    bbox: BoundingBox
    page_number: int

class DigitalExtractionResult(BaseModel):
    page_number: int
    spans: List[TextSpan]
    page_width: float
    page_height: float

class DocumentExtractionResult(BaseModel):
    filename: str
    pages: List[DigitalExtractionResult]
    total_pages: int
