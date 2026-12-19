"""
Registers built-in Task Management and Persistent Memory tools into OperatorToolRegistry.
"""

from typing import List, Optional
from pydantic import BaseModel, Field

from backend.memory.personal_memory import personal_memory
from backend.operator_core.permissions import PermissionScope
from backend.operator_core.task_manager import personal_task_manager
from backend.operator_core.tool_registry import ToolDefinition, operator_tool_registry


class CreateTaskArgs(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    description: str = ""
    deadline: Optional[str] = None
    priority: str = "medium"
    tags: List[str] = Field(default_factory=list)


class UpdateTaskArgs(BaseModel):
    task_id_or_query: str = Field(..., min_length=1)
    deadline: Optional[str] = None
    priority: Optional[str] = None
    status: Optional[str] = None
    progress: Optional[int] = None


class CompleteTaskArgs(BaseModel):
    task_id_or_query: str = Field(..., min_length=1)
    completion_info: str = ""


class ListTasksArgs(BaseModel):
    include_completed: bool = False
    status: Optional[str] = None


class RememberFactArgs(BaseModel):
    content: str = Field(..., min_length=2, max_length=500)
    category: str = "fact"
    key_text: str = ""


class SearchMemoryArgs(BaseModel):
    query: str = ""


def register_core_operator_tools() -> None:
    operator_tool_registry.register(ToolDefinition(
        name="task.create",
        category="tasks",
        description="Create a persistent personal task/responsibility with optional deadline and priority.",
        scope=PermissionScope.ROUTINE_TASK_MGMT.value,
        args_schema=CreateTaskArgs,
        handler=lambda a: _handle_create_task(a),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="task.update",
        category="tasks",
        description="Update a task's deadline, priority, status, or progress.",
        scope=PermissionScope.ROUTINE_TASK_MGMT.value,
        args_schema=UpdateTaskArgs,
        handler=lambda a: _handle_update_task(a),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="task.complete",
        category="tasks",
        description="Mark a task as completed and adjust remaining priorities.",
        scope=PermissionScope.ROUTINE_TASK_MGMT.value,
        args_schema=CompleteTaskArgs,
        handler=lambda a: _handle_complete_task(a),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="task.list",
        category="tasks",
        description="List active or all personal tasks, overdue items, conflicts, and recommended schedule.",
        scope=PermissionScope.ROUTINE_TASK_MGMT.value,
        args_schema=ListTasksArgs,
        handler=lambda a: _handle_list_tasks(a),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="memory.remember",
        category="memory",
        description="Save a persistent user fact, preference, rule, or commitment across restarts.",
        scope=PermissionScope.ROUTINE_MEMORY.value,
        args_schema=RememberFactArgs,
        handler=lambda a: _handle_remember(a),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="memory.search",
        category="memory",
        description="Search persistent personal memories and user preferences.",
        scope=PermissionScope.ROUTINE_MEMORY.value,
        args_schema=SearchMemoryArgs,
        handler=lambda a: _handle_search_memory(a),
    ))


def _handle_create_task(args: CreateTaskArgs) -> dict:
    task = personal_task_manager.create_task(
        title=args.title,
        description=args.description,
        deadline=args.deadline,
        priority=args.priority,
        tags=args.tags,
    )
    persisted = personal_task_manager.get_task(task.task_id) is not None
    return {
        "success": persisted,
        "verified": persisted,
        "task": task.to_dict(),
        "summary": f"Saved task '{task.title}' (priority={task.priority}, deadline={task.deadline_iso or 'none'}).",
    }


def _handle_update_task(args: UpdateTaskArgs) -> dict:
    matched = personal_task_manager.get_task(args.task_id_or_query) or personal_task_manager.find_best_match(args.task_id_or_query, include_completed=True)
    if not matched:
        return {"success": False, "verified": False, "error": f"No matching task found for '{args.task_id_or_query}'."}
    updated = personal_task_manager.update_task(
        matched.task_id,
        deadline=args.deadline,
        priority=args.priority,
        status=args.status,
        progress=args.progress,
    )
    return {
        "success": updated is not None,
        "verified": updated is not None,
        "task": updated.to_dict() if updated else None,
        "summary": f"Updated task '{matched.title}'.",
    }


def _handle_complete_task(args: CompleteTaskArgs) -> dict:
    completed, remaining = personal_task_manager.complete_task(args.task_id_or_query, args.completion_info)
    if not completed:
        return {"success": False, "verified": False, "error": f"No active task found matching '{args.task_id_or_query}'."}
    return {
        "success": True,
        "verified": completed.status == "completed",
        "completed_task": completed.to_dict(),
        "remaining_count": len(remaining),
        "remaining_tasks": [t.to_dict() for t in remaining[:10]],
        "summary": f"Marked '{completed.title}' as completed. {len(remaining)} active task(s) remain.",
    }


def _handle_list_tasks(args: ListTasksArgs) -> dict:
    tasks = personal_task_manager.list_tasks(status=args.status, include_completed=args.include_completed)
    analysis = personal_task_manager.analyze_responsibilities()
    return {
        "success": True,
        "verified": True,
        "tasks": [t.to_dict() for t in tasks],
        "analysis": analysis,
        "summary": f"Found {len(tasks)} task(s); {len(analysis['overdue'])} overdue, {len(analysis['upcoming'])} upcoming.",
    }


def _handle_remember(args: RememberFactArgs) -> dict:
    item = personal_memory.remember(args.content, category=args.category, key_text=args.key_text)
    return {
        "success": True,
        "verified": True,
        "memory": item.to_dict(),
        "summary": f"Saved to persistent memory [{item.category}]: {item.content}",
    }


def _handle_search_memory(args: SearchMemoryArgs) -> dict:
    items = personal_memory.search_memories(args.query)
    return {
        "success": True,
        "verified": True,
        "memories": [m.to_dict() for m in items],
        "summary": f"Retrieved {len(items)} matching memory item(s).",
    }
