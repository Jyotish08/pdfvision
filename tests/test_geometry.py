import pytest
from src.geometry.mapper import CoordinateMapper
from src.schemas.core import BoundingBox

def test_coordinate_mapping():
    mapper = CoordinateMapper(source_width=100, source_height=200, target_width=200, target_height=400)
    bbox = BoundingBox(x0=10, y0=20, x1=50, y1=100)
    
    mapped = mapper.map_bbox(bbox)
    assert mapped.x0 == 20
    assert mapped.y0 == 40
    assert mapped.x1 == 100
    assert mapped.y1 == 200

def test_invalid_mapper():
    with pytest.raises(ValueError):
        CoordinateMapper(0, 100, 100, 100)
