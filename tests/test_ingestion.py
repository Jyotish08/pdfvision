import pytest
import os
from src.ingest.validator import PDFValidator

def test_missing_file():
    with pytest.raises(FileNotFoundError):
        PDFValidator.validate("non_existent_file.pdf")

def test_invalid_extension():
    with pytest.raises(ValueError):
        PDFValidator.validate("test.txt")
