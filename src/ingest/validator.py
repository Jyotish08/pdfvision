import os
import PyPDF2

class PDFValidator:
    """Validates that a file exists and is a valid, uncorrupted PDF."""
    
    @staticmethod
    def validate(file_path: str) -> bool:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        if not file_path.lower().endswith('.pdf'):
            raise ValueError(f"File is not a PDF: {file_path}")
            
        try:
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                if len(reader.pages) == 0:
                    raise ValueError("PDF has 0 pages.")
        except Exception as e:
            raise ValueError(f"PDF is corrupted or unreadable: {str(e)}")
            
        return True
