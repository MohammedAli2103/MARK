"""Registers Windows Desktop Operator tools into OperatorToolRegistry."""

from typing import List, Optional
from pydantic import BaseModel, Field

from backend.desktop.operator import desktop_operator
from backend.operator_core.permissions import PermissionScope
from backend.operator_core.tool_registry import ToolDefinition, operator_tool_registry


class OpenAppArgs(BaseModel):
    app_name: str = Field(..., min_length=1)
    args: List[str] = Field(default_factory=list)


class OpenChromeTabsArgs(BaseModel):
    urls: List[str] = Field(..., min_length=1)
    prompt_note: str = ""


class OpenFolderArgs(BaseModel):
    folder: str = Field(..., min_length=1)


class FocusWindowArgs(BaseModel):
    title_query: str = Field(..., min_length=1)


class WindowActionArgs(BaseModel):
    title_query: str = Field(..., min_length=1)
    action: str = Field(..., pattern="^(minimize|maximize|restore|close)$")


class ListWindowsArgs(BaseModel):
    title_filter: str = ""


class InspectScreenArgs(BaseModel):
    max_elements: int = Field(default=35, ge=5, le=100)


class ClickElementArgs(BaseModel):
    name_query: str = ""
    control_type: str = ""
    fallback_x: Optional[int] = None
    fallback_y: Optional[int] = None


class TypeTextArgs(BaseModel):
    text: str = Field(..., min_length=1)
    press_enter: bool = False


class ScrollArgs(BaseModel):
    clicks: int = -300


class HotkeyArgs(BaseModel):
    keys: List[str] = Field(..., min_length=1)


class ScreenshotArgs(BaseModel):
    filename: Optional[str] = None


def register_desktop_tools() -> None:
    operator_tool_registry.register(ToolDefinition(
        name="desktop.open_app",
        category="desktop",
        description="Launch an installed Windows application (Chrome, VS Code, Explorer, Settings, etc.) and verify it is running.",
        scope=PermissionScope.ROUTINE_APP_LAUNCH.value,
        args_schema=OpenAppArgs,
        requires_active_session=True,
        handler=lambda a: desktop_operator.open_app(a.app_name, a.args),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="desktop.open_chrome_tabs",
        category="desktop",
        description="Open Chrome with one or more URLs in separate tabs and verify the browser window.",
        scope=PermissionScope.ROUTINE_APP_LAUNCH.value,
        args_schema=OpenChromeTabsArgs,
        requires_active_session=True,
        handler=lambda a: desktop_operator.open_chrome_tabs(a.urls, a.prompt_note),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="desktop.open_folder",
        category="desktop",
        description="Open a local folder (e.g. downloads, desktop, documents, or path) in Windows Explorer.",
        scope=PermissionScope.ROUTINE_APP_LAUNCH.value,
        args_schema=OpenFolderArgs,
        requires_active_session=True,
        handler=lambda a: desktop_operator.open_folder(a.folder),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="desktop.list_windows",
        category="desktop",
        description="List currently open visible desktop windows and their process names.",
        scope=PermissionScope.ROUTINE_WINDOW_MGMT.value,
        args_schema=ListWindowsArgs,
        requires_active_session=True,
        handler=lambda a: {
            "success": True,
            "verified": True,
            "windows": [w.to_dict() for w in desktop_operator.list_windows(a.title_filter)],
            "summary": f"Found {len(desktop_operator.list_windows(a.title_filter))} visible window(s).",
        },
    ))
    operator_tool_registry.register(ToolDefinition(
        name="desktop.focus_window",
        category="desktop",
        description="Switch to and focus an open window matching title_query.",
        scope=PermissionScope.ROUTINE_WINDOW_MGMT.value,
        args_schema=FocusWindowArgs,
        requires_active_session=True,
        handler=lambda a: desktop_operator.focus_window(a.title_query),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="desktop.window_action",
        category="desktop",
        description="Minimize, maximize, restore, or close an open window.",
        scope=PermissionScope.ROUTINE_WINDOW_MGMT.value,
        args_schema=WindowActionArgs,
        requires_active_session=True,
        handler=lambda a: desktop_operator.window_action(a.title_query, a.action),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="desktop.inspect_screen",
        category="desktop",
        description="Inspect the active foreground window and visible UI Automation elements.",
        scope=PermissionScope.ROUTINE_DESKTOP_INTERACT.value,
        args_schema=InspectScreenArgs,
        requires_active_session=True,
        handler=lambda a: desktop_operator.inspect_screen(a.max_elements),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="desktop.click",
        category="desktop",
        description="Click or invoke a UI element by UIA name (preferred) or coordinate fallback.",
        scope=PermissionScope.ROUTINE_DESKTOP_INTERACT.value,
        args_schema=ClickElementArgs,
        requires_active_session=True,
        handler=lambda a: desktop_operator.click_ui_element(a.name_query, a.control_type, a.fallback_x, a.fallback_y),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="desktop.type_text",
        category="desktop",
        description="Type text into the currently focused desktop control.",
        scope=PermissionScope.ROUTINE_DESKTOP_INTERACT.value,
        args_schema=TypeTextArgs,
        requires_active_session=True,
        handler=lambda a: desktop_operator.type_text(a.text, a.press_enter),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="desktop.scroll",
        category="desktop",
        description="Scroll vertically in the active desktop window.",
        scope=PermissionScope.ROUTINE_DESKTOP_INTERACT.value,
        args_schema=ScrollArgs,
        requires_active_session=True,
        handler=lambda a: desktop_operator.scroll(a.clicks),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="desktop.hotkey",
        category="desktop",
        description="Press a keyboard shortcut such as ['ctrl', 't'] or ['alt', 'tab'].",
        scope=PermissionScope.ROUTINE_DESKTOP_INTERACT.value,
        args_schema=HotkeyArgs,
        requires_active_session=True,
        handler=lambda a: desktop_operator.press_hotkey(a.keys),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="desktop.screenshot",
        category="desktop",
        description="Capture a desktop screenshot for visual verification.",
        scope=PermissionScope.ROUTINE_DESKTOP_INTERACT.value,
        args_schema=ScreenshotArgs,
        requires_active_session=True,
        handler=lambda a: desktop_operator.capture_screenshot(a.filename),
    ))
