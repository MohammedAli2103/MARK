"""
Module J — Notification Manager (In-Chat Persistent Feed + Windows Toast Notifications).
"""

import json
import logging
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from backend.desktop.operator import desktop_operator
from backend.persistence.database import MarkDatabase, mark_db

logger = logging.getLogger("Mark.Notifications")


class NotificationManager:
    """Manages persistent in-chat notifications and Windows desktop toast alerts."""

    def __init__(self, db: Optional[MarkDatabase] = None):
        self._db = db or mark_db
        self._lock = threading.RLock()

    def notify(
        self,
        title: str,
        message: str,
        category: str = "info",
        severity: str = "normal",
        send_desktop_toast: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        nid = f"notif_{uuid.uuid4().hex[:10]}"
        now = time.time()
        desktop_sent = False
        if send_desktop_toast:
            desktop_sent = self.send_windows_toast(title, message)

        with self._lock:
            with self._db.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO notifications
                    (notification_id, category, title, message, severity, read, dismissed, desktop_sent, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?, 0, 0, ?, ?, ?)
                    """,
                    (nid, category, title[:180], message[:1200], severity, 1 if desktop_sent else 0, json.dumps(metadata or {}), now),
                )
        return {
            "notification_id": nid,
            "category": category,
            "title": title,
            "message": message,
            "severity": severity,
            "desktop_sent": desktop_sent,
            "created_at": now,
        }

    def send_windows_toast(self, title: str, message: str) -> bool:
        """Triggers a native Windows Toast notification if an interactive desktop session is active."""
        if sys.platform != "win32":
            return False
        active, _ = desktop_operator.is_session_active()
        if not active:
            return False
        safe_title = (title or "Mark 2.0").replace("'", "''").replace('"', "")[:100]
        safe_msg = (message or "").replace("'", "''").replace('"', "").replace("\n", " ")[:240]
        ps_script = (
            "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
            "$template = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
            "$textNodes = $template.GetElementsByTagName('text');"
            f"$textNodes.Item(0).AppendChild($template.CreateTextNode('{safe_title}')) > $null;"
            f"$textNodes.Item(1).AppendChild($template.CreateTextNode('{safe_msg}')) > $null;"
            "$toast = [Windows.UI.Notifications.ToastNotification]::new($template);"
            "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('Mark.Assistant').Show($toast);"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=4.0,
            )
            return proc.returncode == 0
        except Exception:
            return False

    def list_notifications(self, unread_only: bool = False, limit: int = 40) -> List[Dict[str, Any]]:
        with self._db.connection() as conn:
            if unread_only:
                rows = conn.execute(
                    "SELECT * FROM notifications WHERE dismissed = 0 AND read = 0 ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM notifications WHERE dismissed = 0 ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["read"] = bool(d["read"])
            d["dismissed"] = bool(d["dismissed"])
            d["desktop_sent"] = bool(d["desktop_sent"])
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            out.append(d)
        return out

    def mark_read(self, notification_id: str) -> bool:
        with self._db.connection() as conn:
            cur = conn.execute("UPDATE notifications SET read = 1 WHERE notification_id = ?", (notification_id,))
            return cur.rowcount > 0

    def mark_all_read(self) -> int:
        with self._db.connection() as conn:
            cur = conn.execute("UPDATE notifications SET read = 1 WHERE read = 0")
            return cur.rowcount


notification_manager = NotificationManager()
