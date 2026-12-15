"""Registers Module D (Browser Automation) tools into OperatorToolRegistry."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend.browser.controller import browser_controller
from backend.operator_core.permissions import PermissionScope
from backend.operator_core.tool_registry import ToolDefinition, operator_tool_registry


class NavigateArgs(BaseModel):
    url: str = Field(..., min_length=3)
    new_tab: bool = False
    headless: Optional[bool] = None


class ExtractArgs(BaseModel):
    url: Optional[str] = None
    selector: str = "body"
    max_chars: int = Field(default=8000, ge=200, le=30000)
    headless: Optional[bool] = None


class BrowserSearchArgs(BaseModel):
    query: str = Field(..., min_length=1)
    headless: Optional[bool] = None


class BrowserClickArgs(BaseModel):
    selector: str = Field(..., min_length=1)


class FillFormArgs(BaseModel):
    fields: Dict[str, str]
    submit_selector: Optional[str] = None


class UploadArgs(BaseModel):
    selector: str = Field(..., min_length=1)
    file_path: str = Field(..., min_length=1)


class DownloadArgs(BaseModel):
    click_selector: Optional[str] = None
    url: Optional[str] = None
    dest_dir: Optional[str] = None


class BrowserWorkflowArgs(BaseModel):
    steps: List[Dict[str, Any]] = Field(..., min_length=1)
    headless: Optional[bool] = None


def register_browser_tools() -> None:
    operator_tool_registry.register(ToolDefinition(
        name="browser.navigate",
        category="browser",
        description="Navigate to a URL in Playwright-controlled Chrome/Chromium (optionally in a new tab).",
        scope=PermissionScope.ROUTINE_BROWSER_READ.value,
        args_schema=NavigateArgs,
        handler=lambda a: browser_controller.navigate(a.url, a.new_tab, a.headless),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="browser.extract",
        category="browser",
        description="Extract visible text and links from the current browser page or a target URL.",
        scope=PermissionScope.ROUTINE_BROWSER_READ.value,
        args_schema=ExtractArgs,
        handler=lambda a: browser_controller.extract(a.url, a.selector, a.max_chars, a.headless),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="browser.search",
        category="browser",
        description="Perform a web search through the browser controller and extract results.",
        scope=PermissionScope.ROUTINE_BROWSER_READ.value,
        args_schema=BrowserSearchArgs,
        handler=lambda a: browser_controller.web_search(a.query, a.headless),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="browser.click",
        category="browser",
        description="Click a web element matching a Playwright selector.",
        scope=PermissionScope.ROUTINE_BROWSER_READ.value,
        args_schema=BrowserClickArgs,
        handler=lambda a: browser_controller.click(a.selector),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="browser.fill_form",
        category="browser",
        description="Fill form fields on a web page and optionally submit (requires confirmation if submitting).",
        scope=PermissionScope.SENSITIVE_FORM_SUBMIT.value,
        args_schema=FillFormArgs,
        handler=lambda a: browser_controller.fill_form(a.fields, a.submit_selector),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="browser.upload_file",
        category="browser",
        description="Upload a local file to a web form file input.",
        scope=PermissionScope.SENSITIVE_FORM_SUBMIT.value,
        args_schema=UploadArgs,
        handler=lambda a: browser_controller.upload_file(a.selector, a.file_path),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="browser.download",
        category="browser",
        description="Download a file from a web link or button and verify it on disk.",
        scope=PermissionScope.ROUTINE_BROWSER_READ.value,
        args_schema=DownloadArgs,
        handler=lambda a: browser_controller.download(a.click_selector, a.url, a.dest_dir),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="browser.run_workflow",
        category="browser",
        description="Execute a multi-step browser workflow with verification and step-level failure reporting.",
        scope=PermissionScope.ROUTINE_BROWSER_READ.value,
        args_schema=BrowserWorkflowArgs,
        handler=lambda a: browser_controller.run_workflow(a.steps, a.headless),
    ))
