"""
Mark Agentic Workspace Subsystem.
Uses lazy module exports to avoid circular imports with backend.controller.tools
and backend.orchestrator.
"""

from importlib import import_module

_EXPORT_MAP = {
    "WorkspaceSecurityError": ("backend.workspace.security", "WorkspaceSecurityError"),
    "resolve_workspace_path": ("backend.workspace.security", "resolve_workspace_path"),
    "analyze_command_safety": ("backend.workspace.security", "analyze_command_safety"),
    "is_restricted_system_root": ("backend.workspace.security", "is_restricted_system_root"),
    "WorkspaceRegistry": ("backend.workspace.registry", "WorkspaceRegistry"),
    "workspace_registry": ("backend.workspace.registry", "workspace_registry"),
    "ProjectScanner": ("backend.workspace.scanner", "ProjectScanner"),
    "WorkspaceMemoryManager": ("backend.workspace.scanner", "WorkspaceMemoryManager"),
    "project_scanner": ("backend.workspace.scanner", "project_scanner"),
    "workspace_memory_mgr": ("backend.workspace.scanner", "workspace_memory_mgr"),
    "WorkspaceProcessManager": ("backend.workspace.terminal", "WorkspaceProcessManager"),
    "workspace_process_manager": ("backend.workspace.terminal", "workspace_process_manager"),
    "detect_available_tools": ("backend.workspace.terminal", "detect_available_tools"),
    "probe_preview_url": ("backend.workspace.terminal", "probe_preview_url"),
    "WorkspaceGitManager": ("backend.workspace.git_ops", "WorkspaceGitManager"),
    "workspace_git_manager": ("backend.workspace.git_ops", "workspace_git_manager"),
    "WorkspaceAgentRunner": ("backend.workspace.agent_runner", "WorkspaceAgentRunner"),
    "workspace_agent_runner": ("backend.workspace.agent_runner", "workspace_agent_runner"),
    "handle_workspace_api": ("backend.workspace.api_router", "handle_workspace_api"),
}

__all__ = list(_EXPORT_MAP.keys())


def __getattr__(name: str):
    target = _EXPORT_MAP.get(name)
    if not target:
        raise AttributeError(f"module 'backend.workspace' has no attribute {name!r}")
    mod_name, attr_name = target
    mod = import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
