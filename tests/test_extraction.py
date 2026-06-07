import pytest
from src.extract.digital import DigitalExtractor

def test_extraction_on_missing_file():
    extractor = DigitalExtractor()
    with pytest.raises(Exception):
        extractor.extract("non_existent.pdf")
