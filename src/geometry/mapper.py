from src.schemas.core import BoundingBox

class CoordinateMapper:
    """
    Normalizes coordinates from PDF space to a target pixel space (e.g., rendered image).
    """
    def __init__(self, source_width: float, source_height: float, target_width: float, target_height: float):
        if source_width <= 0 or source_height <= 0 or target_width <= 0 or target_height <= 0:
            raise ValueError("Width and height must be strictly positive.")
            
        self.sx = target_width / source_width
        self.sy = target_height / source_height
        
    def map_bbox(self, bbox: BoundingBox) -> BoundingBox:
        return BoundingBox(
            x0=bbox.x0 * self.sx,
            y0=bbox.y0 * self.sy,
            x1=bbox.x1 * self.sx,
            y1=bbox.y1 * self.sy
        )
