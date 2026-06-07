from src.schemas.core import DocumentExtractionResult

class JSONSerializer:
    @staticmethod
    def serialize(result: DocumentExtractionResult, output_path: str):
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(result.model_dump_json(indent=2))
