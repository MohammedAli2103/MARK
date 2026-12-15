"""
Module I — Official OAuth2 Gmail & Google Calendar Intelligence for Mark 2.0.
Uses official Google API Python client & OAuth2 credentials (`config/google_credentials.json`
and `data/google_token.json`). Never stores plain-text passwords and never fabricates
email/calendar data when unconfigured.
"""

import base64
from datetime import datetime, timedelta, timezone
from email.mime.text import MIMEText
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from google.auth.transport.requests import Request as GoogleRequest
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
except ImportError:
    GoogleRequest = Credentials = InstalledAppFlow = build = None

from backend.operator_core.task_manager import parse_deadline

logger = logging.getLogger("Mark.Integrations.Google")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CREDENTIALS_PATH = PROJECT_ROOT / "config" / "google_credentials.json"
DEFAULT_TOKEN_PATH = PROJECT_ROOT / "data" / "google_token.json"

GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/calendar",
]


class GoogleWorkspaceClient:
    """Official OAuth2 client for Gmail and Google Calendar."""

    def __init__(
        self,
        credentials_path: Optional[Path] = None,
        token_path: Optional[Path] = None,
    ):
        env_cred = os.environ.get("GOOGLE_CREDENTIALS_PATH", "").strip()
        env_tok = os.environ.get("GOOGLE_TOKEN_PATH", "").strip()
        self.credentials_path = Path(env_cred) if env_cred else (credentials_path or DEFAULT_CREDENTIALS_PATH)
        self.token_path = Path(env_tok) if env_tok else (token_path or DEFAULT_TOKEN_PATH)

    def is_sdk_available(self) -> bool:
        return all(x is not None for x in (GoogleRequest, Credentials, InstalledAppFlow, build))

    def is_configured(self) -> bool:
        return self.is_sdk_available() and (self.token_path.is_file() or self.credentials_path.is_file())

    def setup_instructions(self) -> str:
        return (
            "Google Workspace (Gmail & Calendar) requires an OAuth2 Desktop client file at "
            f"`{self.credentials_path}`. Download OAuth 2.0 Client ID JSON from Google Cloud Console "
            "and place it there, then authorize once via `POST /api/operator/run` (`google.authorize`)."
        )

    def _get_credentials(self, interactive: bool = False) -> Optional[Any]:
        if not self.is_sdk_available():
            return None
        creds = None
        if self.token_path.is_file():
            try:
                creds = Credentials.from_authorized_user_file(str(self.token_path), GOOGLE_SCOPES)
            except Exception:
                creds = None
        if creds and creds.valid:
            return creds
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(GoogleRequest())
                self.token_path.parent.mkdir(parents=True, exist_ok=True)
                self.token_path.write_text(creds.to_json(), encoding="utf-8")
                return creds
            except Exception:
                creds = None
        if interactive and self.credentials_path.is_file():
            flow = InstalledAppFlow.from_client_secrets_file(str(self.credentials_path), GOOGLE_SCOPES)
            creds = flow.run_local_server(port=0)
            self.token_path.parent.mkdir(parents=True, exist_ok=True)
            self.token_path.write_text(creds.to_json(), encoding="utf-8")
            return creds
        return None

    def authorize_interactive(self) -> Dict[str, Any]:
        if not self.is_sdk_available():
            return {"success": False, "verified": False, "error": "Google API packages not installed."}
        if not self.credentials_path.is_file():
            return {"success": False, "verified": False, "error": self.setup_instructions()}
        try:
            creds = self._get_credentials(interactive=True)
            ok = bool(creds and creds.valid)
            return {
                "success": ok,
                "verified": ok,
                "token_path": str(self.token_path),
                "summary": "Authorized Gmail & Google Calendar via OAuth2." if ok else "OAuth2 authorization did not complete.",
            }
        except Exception as exc:
            return {"success": False, "verified": False, "error": f"OAuth2 authorization error: {exc}"}

    def list_and_summarize_emails(self, query: str = "", max_results: int = 10) -> Dict[str, Any]:
        creds = self._get_credentials(interactive=False)
        if not creds:
            return {
                "success": False,
                "verified": False,
                "configured": False,
                "error": self.setup_instructions(),
            }
        try:
            service = build("gmail", "v1", credentials=creds, cache_discovery=False)
            res = service.users().messages().list(userId="me", q=query, maxResults=int(max_results)).execute()
            msg_refs = res.get("messages", [])
            emails: List[Dict[str, Any]] = []
            for ref in msg_refs:
                msg = service.users().messages().get(userId="me", id=ref["id"], format="metadata", metadataHeaders=["From", "Subject", "Date"]).execute()
                headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}
                snippet = msg.get("snippet", "")
                dl_ts, dl_iso = parse_deadline(f"{headers.get('subject', '')} {snippet}")
                parts = msg.get("payload", {}).get("parts", []) or []
                attachments = [p.get("filename") for p in parts if p.get("filename")]
                labels = msg.get("labelIds", [])
                important = ("IMPORTANT" in labels) or any(w in (headers.get("subject", "") + " " + snippet).lower() for w in ("urgent", "deadline", "due", "exam", "submission", "interview"))
                emails.append({
                    "id": ref["id"],
                    "thread_id": msg.get("threadId", ""),
                    "from": headers.get("from", ""),
                    "subject": headers.get("subject", "(No Subject)"),
                    "date": headers.get("date", ""),
                    "snippet": snippet,
                    "important": important,
                    "extracted_deadline": dl_iso,
                    "attachments": attachments,
                })
            return {
                "success": True,
                "verified": True,
                "count": len(emails),
                "emails": emails,
                "summary": f"Retrieved {len(emails)} email(s) matching '{query or 'inbox'}'.",
            }
        except Exception as exc:
            return {"success": False, "verified": False, "error": f"Gmail API error: {exc}"}

    def draft_reply(self, to: str, subject: str, body: str, thread_id: str = "") -> Dict[str, Any]:
        creds = self._get_credentials(interactive=False)
        if not creds:
            return {"success": False, "verified": False, "configured": False, "error": self.setup_instructions()}
        try:
            service = build("gmail", "v1", credentials=creds, cache_discovery=False)
            mime = MIMEText(body)
            mime["to"] = to
            mime["subject"] = subject
            raw = base64.urlsafe_b64encode(mime.as_bytes()).decode("utf-8")
            draft_body: Dict[str, Any] = {"message": {"raw": raw}}
            if thread_id:
                draft_body["message"]["threadId"] = thread_id
            draft = service.users().drafts().create(userId="me", body=draft_body).execute()
            return {
                "success": True,
                "verified": bool(draft.get("id")),
                "draft_id": draft.get("id", ""),
                "summary": f"Created Gmail draft to `{to}` with subject '{subject}'.",
            }
        except Exception as exc:
            return {"success": False, "verified": False, "error": f"Gmail draft error: {exc}"}

    def send_email(self, to: str, subject: str, body: str) -> Dict[str, Any]:
        creds = self._get_credentials(interactive=False)
        if not creds:
            return {"success": False, "verified": False, "configured": False, "error": self.setup_instructions()}
        try:
            service = build("gmail", "v1", credentials=creds, cache_discovery=False)
            mime = MIMEText(body)
            mime["to"] = to
            mime["subject"] = subject
            raw = base64.urlsafe_b64encode(mime.as_bytes()).decode("utf-8")
            sent = service.users().messages().send(userId="me", body={"raw": raw}).execute()
            return {
                "success": True,
                "verified": bool(sent.get("id")),
                "message_id": sent.get("id", ""),
                "summary": f"Sent email to `{to}` (ID: `{sent.get('id', '')}`).",
            }
        except Exception as exc:
            return {"success": False, "verified": False, "error": f"Gmail send error: {exc}"}

    def list_calendar_events(self, days_ahead: int = 7) -> Dict[str, Any]:
        creds = self._get_credentials(interactive=False)
        if not creds:
            return {"success": False, "verified": False, "configured": False, "error": self.setup_instructions()}
        try:
            service = build("calendar", "v3", credentials=creds, cache_discovery=False)
            now_dt = datetime.now(timezone.utc)
            end_dt = now_dt + timedelta(days=int(days_ahead))
            res = service.events().list(
                calendarId="primary",
                timeMin=now_dt.isoformat(),
                timeMax=end_dt.isoformat(),
                singleEvents=True,
                orderBy="startTime",
                maxResults=30,
            ).execute()
            items = res.get("items", [])
            events: List[Dict[str, Any]] = []
            for ev in items:
                events.append({
                    "id": ev.get("id", ""),
                    "summary": ev.get("summary", "(Untitled)"),
                    "start": ev.get("start", {}).get("dateTime") or ev.get("start", {}).get("date", ""),
                    "end": ev.get("end", {}).get("dateTime") or ev.get("end", {}).get("date", ""),
                    "location": ev.get("location", ""),
                })
            conflicts = self._detect_event_conflicts(events)
            return {
                "success": True,
                "verified": True,
                "events": events,
                "conflicts": conflicts,
                "summary": f"Found {len(events)} calendar event(s) over next {days_ahead} day(s); {len(conflicts)} conflict(s).",
            }
        except Exception as exc:
            return {"success": False, "verified": False, "error": f"Google Calendar API error: {exc}"}

    @staticmethod
    def _detect_event_conflicts(events: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        conflicts: List[Dict[str, str]] = []
        parsed: List[tuple[datetime, datetime, str]] = []
        for ev in events:
            try:
                s = datetime.fromisoformat(ev["start"].replace("Z", "+00:00"))
                e = datetime.fromisoformat(ev["end"].replace("Z", "+00:00"))
                parsed.append((s, e, ev["summary"]))
            except Exception:
                continue
        for i in range(len(parsed)):
            for j in range(i + 1, len(parsed)):
                s1, e1, n1 = parsed[i]
                s2, e2, n2 = parsed[j]
                if s1 < e2 and s2 < e1:
                    conflicts.append({"event_a": n1, "event_b": n2, "time": s1.isoformat()})
        return conflicts

    def create_calendar_event(self, summary: str, start_iso: str, end_iso: str, description: str = "") -> Dict[str, Any]:
        creds = self._get_credentials(interactive=False)
        if not creds:
            return {"success": False, "verified": False, "configured": False, "error": self.setup_instructions()}
        try:
            service = build("calendar", "v3", credentials=creds, cache_discovery=False)
            body = {
                "summary": summary,
                "description": description,
                "start": {"dateTime": start_iso},
                "end": {"dateTime": end_iso},
            }
            created = service.events().insert(calendarId="primary", body=body).execute()
            return {
                "success": bool(created.get("id")),
                "verified": bool(created.get("id")),
                "event_id": created.get("id", ""),
                "html_link": created.get("htmlLink", ""),
                "summary": f"Created Google Calendar event '{summary}' ({start_iso}).",
            }
        except Exception as exc:
            return {"success": False, "verified": False, "error": f"Create event error: {exc}"}


google_workspace_client = GoogleWorkspaceClient()
