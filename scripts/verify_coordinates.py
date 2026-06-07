import argparse
from src.extract.digital import DigitalExtractor

def main():
    parser = argparse.ArgumentParser(description="Verify coordinate mapping visually")
    parser.add_argument("pdf_path")
    args = parser.parse_args()
    
    print(f"Extracting {args.pdf_path}...")
    extractor = DigitalExtractor()
    try:
        result = extractor.extract(args.pdf_path)
        
        print("Verification Details:")
        for page in result.pages[:1]: # just first page
            print(f"Page {page.page_number} ({page.page_width}x{page.page_height})")
            print(f"Spans found: {len(page.spans)}")
            if page.spans:
                s = page.spans[0]
                print(f"First span: '{s.text}' at ({s.bbox.x0:.2f}, {s.bbox.y0:.2f}, {s.bbox.x1:.2f}, {s.bbox.y1:.2f})")
    except Exception as e:
        print(f"Failed: {e}")
            
if __name__ == "__main__":
    main()
