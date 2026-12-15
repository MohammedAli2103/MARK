"""File & Document Management package."""
from backend.files.manager import FileManager, file_manager
from backend.files.doc_generator import DocumentGenerator, document_generator

__all__ = ["FileManager", "file_manager", "DocumentGenerator", "document_generator"]
