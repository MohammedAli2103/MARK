"""
Controlled Operator Tool Registry for Mark 2.0.
Every action the assistant can perform must be declared here with:
- Explicit Pydantic input schema
- Permission scope classification
- Verification metadata
- Full audit logging
"""

from dataclasses import dataclass, field
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Type
from pydantic import BaseModel, ValidationError

from backend.operator_core.permissions import PermissionManager, permission_manager

logger = logging.getLogger("Mark.Operator.ToolRegistry")


@dataclass
class ToolDefinition:
    name: str
    description: str
    scope: str
    args_schema: Type[BaseModel]
    handler: Callable[[BaseModel], Dict[str, Any]]
    requires_active_session: bool = False
    category: str = "general"


@dataclass
class ToolExecutionOutcome:
    tool_name: str
    success: bool
    verified: bool
    data: Dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    error: str = ""
    requires_approval: bool = False
    approval_id: str = ""
    duration_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "success": self.success,
            "verified": self.verified,
            "data": self.data,
            "summary": self.summary,
            "error": self.error,
            "requires_approval": self.requires_approval,
            "approval_id": self.approval_id,
            "duration_sec": round(self.duration_sec, 4),
        }


class OperatorToolRegistry:
    """Central schema-validated, permission-guarded registry for all Mark 2.0 operator tools."""

    def __init__(self, permissions: Optional[PermissionManager] = None):
        self._tools: Dict[str, ToolDefinition] = {}
        self._permissions = permissions or permission_manager

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for name in sorted(self._tools.keys()):
            t = self._tools[name]
            if t.args_schema is BaseModel:
                schema_props = {"type": "object", "properties": {}}
            else:
                schema_props = t.args_schema.model_json_schema()
            out.append({
                "name": t.name,
                "category": t.category,
                "description": t.description,
                "scope": t.scope,
                "policy": self._permissions.get_policy(t.scope),
                "requires_active_session": t.requires_active_session,
                "parameters": schema_props,
            })
        return out

    def describe_for_prompt(self, categories: Optional[List[str]] = None) -> str:
        lines = []
        for name in sorted(self._tools.keys()):
            t = self._tools[name]
            if categories and t.category not in categories:
                continue
            fields = list(t.args_schema.model_fields.keys())
            lines.append(f"- `{t.name}` ({t.category}, args: {', '.join(fields) or 'none'}): {t.description}")
        return "\n".join(lines)

    def execute(
        self,
        name: str,
        raw_args: Optional[Dict[str, Any]] = None,
        run_id: str = "",
        approved: bool = False,
    ) -> ToolExecutionOutcome:
        t0 = time.perf_counter()
        raw_args = raw_args or {}
        tool = self._tools.get(name)
        if not tool:
            err = f"Unknown tool '{name}'. Only registered tools may be executed."
            self._permissions.record_audit(
                tool_name=name,
                scope="unknown",
                args=raw_args,
                decision="rejected",
                status="failed",
                error=err,
                run_id=run_id,
            )
            return ToolExecutionOutcome(tool_name=name, success=False, verified=False, error=err)

        # 1. Validate arguments against Pydantic schema
        try:
            validated_args = tool.args_schema(**raw_args)
        except ValidationError as exc:
            err = f"Invalid tool arguments for '{name}': {exc}"
            self._permissions.record_audit(
                tool_name=name,
                scope=tool.scope,
                args=raw_args,
                decision="rejected_validation",
                status="failed",
                error=err,
                run_id=run_id,
            )
            return ToolExecutionOutcome(tool_name=name, success=False, verified=False, error=err)

        # 2. Enforce permission scope, global pause, and emergency stop
        perm = self._permissions.check(tool.scope, approved=approved)
        if not perm.allowed:
            if perm.requires_approval:
                apr = self._permissions.request_approval(
                    tool_name=name,
                    scope=tool.scope,
                    description=f"Execute {name}: {tool.description}",
                    args=raw_args,
                    run_id=run_id,
                )
                self._permissions.record_audit(
                    tool_name=name,
                    scope=tool.scope,
                    args=raw_args,
                    decision="approval_required",
                    status="waiting_approval",
                    result_summary=f"Approval requested: {apr['approval_id']}",
                    run_id=run_id,
                )
                return ToolExecutionOutcome(
                    tool_name=name,
                    success=False,
                    verified=False,
                    requires_approval=True,
                    approval_id=apr["approval_id"],
                    error=perm.blocked_reason,
                    duration_sec=time.perf_counter() - t0,
                )

            self._permissions.record_audit(
                tool_name=name,
                scope=tool.scope,
                args=raw_args,
                decision=f"blocked:{perm.policy}",
                status="blocked",
                error=perm.blocked_reason,
                run_id=run_id,
            )
            return ToolExecutionOutcome(
                tool_name=name,
                success=False,
                verified=False,
                error=perm.blocked_reason,
                duration_sec=time.perf_counter() - t0,
            )

        # 3. Execute handler
        try:
            res = tool.handler(validated_args)
            if not isinstance(res, dict):
                res = {"result": res}
            success = bool(res.get("success", True))
            verified = bool(res.get("verified", success))
            summary = str(res.get("summary", "")) or f"Executed {name}"
            error = str(res.get("error", "")) if not success else ""
            self._permissions.record_audit(
                tool_name=name,
                scope=tool.scope,
                args=raw_args,
                decision="approved" if approved else perm.policy,
                status="completed" if success else "failed",
                result_summary=summary,
                error=error,
                verified=verified,
                run_id=run_id,
            )
            return ToolExecutionOutcome(
                tool_name=name,
                success=success,
                verified=verified,
                data=res,
                summary=summary,
                error=error,
                duration_sec=time.perf_counter() - t0,
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            logger.exception("[ToolRegistry] Tool '%s' raised an exception", name)
            self._permissions.record_audit(
                tool_name=name,
                scope=tool.scope,
                args=raw_args,
                decision="approved" if approved else perm.policy,
                status="failed",
                error=err,
                verified=False,
                run_id=run_id,
            )
            return ToolExecutionOutcome(
                tool_name=name,
                success=False,
                verified=False,
                error=err,
                duration_sec=time.perf_counter() - t0,
            )


operator_tool_registry = OperatorToolRegistry()
