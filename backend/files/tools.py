"""Registers Module F (File & Document Management) tools into OperatorToolRegistry."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend.files.doc_generator import document_generator
from backend.files.manager import file_manager
from backend.operator_core.permissions import PermissionScope
from backend.operator_core.tool_registry import ToolDefinition, operator_tool_registry


class SearchFilesArgs(BaseModel):
    query: str = ""
    directory: Optional[str] = None
    extension: str = ""
    sort_by: str = "mtime"
    limit: int = Field(default=15, ge=1, le=100)


class ReadDocArgs(BaseModel):
    path: str = Field(..., min_length=1)
    max_chars: int = Field(default=12000, ge=500, le=50000)


class OrganizeFolderArgs(BaseModel):
    folder: str = "downloads"
    dry_run: bool = False


class FindDuplicatesArgs(BaseModel):
    folder: str = "downloads"
    recursive: bool = True


class CreateFolderArgs(BaseModel):
    folder: str = Field(..., min_length=1)


class MoveFileArgs(BaseModel):
    src_path: str = Field(..., min_length=1)
    dest_path: str = Field(..., min_length=1)


class RenameFileArgs(BaseModel):
    path: str = Field(..., min_length=1)
    new_name: str = Field(..., min_length=1)


class ReportArgs(BaseModel):
    title: str = "Mark 2.0 — Pending Responsibilities & Deadlines Report"
    output_path: Optional[str] = None
    include_tasks: bool = True
    query: str = ""
    sections: Optional[List[Dict[str, str]]] = None


def register_file_tools() -> None:
    operator_tool_registry.register(ToolDefinition(
        name="files.search",
        category="files",
        description="Search local files by name, extension, or folder sorted by modification time/size/name.",
        scope=PermissionScope.ROUTINE_FILE_READ.value,
        args_schema=SearchFilesArgs,
        handler=lambda a: file_manager.search_files(a.query, a.directory, a.extension, a.sort_by, a.limit),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="files.read_document",
        category="files",
        description="Read and extract text from a local PDF, DOCX, XLSX, or text document.",
        scope=PermissionScope.ROUTINE_FILE_READ.value,
        args_schema=ReadDocArgs,
        handler=lambda a: file_manager.read_document(a.path, a.max_chars),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="files.organize_folder",
        category="files",
        description="Organize a folder (e.g. Downloads) into categorized subfolders and verify every move.",
        scope=PermissionScope.ROUTINE_FILE_ORGANIZE.value,
        args_schema=OrganizeFolderArgs,
        handler=lambda a: file_manager.organize_folder(a.folder, a.dry_run),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="files.find_duplicates",
        category="files",
        description="Find duplicate files in a folder using size + SHA-256 content hashing.",
        scope=PermissionScope.ROUTINE_FILE_READ.value,
        args_schema=FindDuplicatesArgs,
        handler=lambda a: file_manager.find_duplicates(a.folder, a.recursive),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="files.create_folder",
        category="files",
        description="Create a folder on disk.",
        scope=PermissionScope.ROUTINE_FILE_ORGANIZE.value,
        args_schema=CreateFolderArgs,
        handler=lambda a: file_manager.create_folder(a.folder),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="files.move_file",
        category="files",
        description="Move a file to a destination folder or path.",
        scope=PermissionScope.ROUTINE_FILE_ORGANIZE.value,
        args_schema=MoveFileArgs,
        handler=lambda a: file_manager.move_file(a.src_path, a.dest_path),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="files.rename_file",
        category="files",
        description="Rename a local file or folder.",
        scope=PermissionScope.ROUTINE_FILE_ORGANIZE.value,
        args_schema=RenameFileArgs,
        handler=lambda a: file_manager.rename_file(a.path, a.new_name),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="files.generate_pdf_report",
        category="files",
        description="Generate a verified professional PDF report (including upcoming deadlines & pending tasks).",
        scope=PermissionScope.ROUTINE_REPORT_GEN.value,
        args_schema=ReportArgs,
        handler=lambda a: document_generator.generate_pdf_report(a.title, a.output_path, a.include_tasks, a.sections),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="files.generate_docx_report",
        category="files",
        description="Generate a verified Word (.docx) report from tasks or custom sections.",
        scope=PermissionScope.ROUTINE_REPORT_GEN.value,
        args_schema=ReportArgs,
        handler=lambda a: document_generator.generate_docx_report(a.title, a.output_path, a.include_tasks, a.sections),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="files.generate_xlsx_report",
        category="files",
        description="Generate a verified Excel (.xlsx) workbook from tasks and deadlines.",
        scope=PermissionScope.ROUTINE_REPORT_GEN.value,
        args_schema=ReportArgs,
        handler=lambda a: document_generator.generate_xlsx_report(a.title, a.output_path, a.include_tasks),
    ))
