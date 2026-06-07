import pdfplumber
from src.schemas.core import BoundingBox, TextSpan, DigitalExtractionResult, DocumentExtractionResult

class DigitalExtractor:
    """Extracts digital text spans with bounding boxes using pdfplumber."""
    
    def extract(self, pdf_path: str) -> DocumentExtractionResult:
        pages_results = []
        
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                spans = []
                words = page.extract_words()
                
                for w in words:
                    # pdfplumber coordinate system: (x0, top, x1, bottom)
                    bbox = BoundingBox(
                        x0=w['x0'],
                        y0=w['top'],
                        x1=w['x1'],
                        y1=w['bottom']
                    )
                    spans.append(TextSpan(
                        text=w['text'],
                        bbox=bbox,
                        page_number=i + 1
                    ))
                    
                pages_results.append(DigitalExtractionResult(
                    page_number=i + 1,
                    spans=spans,
                    page_width=float(page.width),
                    page_height=float(page.height)
                ))
                
        return DocumentExtractionResult(
            filename=pdf_path,
            pages=pages_results,
            total_pages=len(pages_results)
        )
