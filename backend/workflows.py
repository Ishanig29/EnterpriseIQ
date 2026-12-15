"""Workflow requests with a mandatory human-approval gate.

Lifecycle:  pending_approval --(human approves)--> approved --> dispatched / dispatch_failed
                             \\-(human rejects)---> rejected

Nothing leaves EnterpriseIQ (n8n, Power Automate, Dataverse) until a named human approves.
The LLM agent and the MCP server can only *create* pending requests.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import requests
from pydantic import BaseModel, Field, field_validator

from . import config

REQUEST_TYPES = [
    "HR policy clarification",
    "Leave exception",
    "IT access request",
    "Expense clarification",
    "Shipment exception",
    "General support",
]


class WorkflowCreate(BaseModel):
    request_type: str = Field(min_length=2, max_length=120)
    requester: str = Field(min_length=2, max_length=120)
    details: str = Field(min_length=5, max_length=4000)
    priority: Literal["low", "normal", "high"] = "normal"
    source_citations: list[str] = Field(default_factory=list, max_length=20)
    created_by: Literal["user", "agent", "mcp"] = "user"

    @field_validator("request_type")
    @classmethod
    def known_type(cls, v: str) -> str:
        if v not in REQUEST_TYPES:
            raise ValueError(f"request_type must be one of: {', '.join(REQUEST_TYPES)}")
        return v

    @field_validator("requester", "details")
    @classmethod
    def strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v


class WorkflowDecision(BaseModel):
    approver: str = Field(min_length=2, max_length=120)
    decision: Literal["approve", "reject"]
    comment: str = Field(default="", max_length=1000)


class WorkflowError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class WorkflowStore:
    def __init__(self, path: str | None = None):
        self.path = path or config.WORKFLOW_DB_PATH
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS workflow_requests (
                request_id TEXT PRIMARY KEY,
                request_type TEXT NOT NULL,
                requester TEXT NOT NULL,
                details TEXT NOT NULL,
                priority TEXT NOT NULL,
                source_citations TEXT NOT NULL,
                created_by TEXT NOT NULL,
                status TEXT NOT NULL,
                approver TEXT,
                decision_comment TEXT,
                dispatch_result TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )"""
        )
        self._conn.commit()

    def create(self, req: WorkflowCreate) -> dict[str, Any]:
        rid = str(uuid4())
        now = _now()
        with self._lock:
            self._conn.execute(
                "INSERT INTO workflow_requests VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    rid, req.request_type, req.requester, req.details, req.priority,
                    json.dumps(req.source_citations), req.created_by, "pending_approval",
                    None, None, None, now, now,
                ),
            )
            self._conn.commit()
        return self.get(rid)

    def get(self, request_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM workflow_requests WHERE request_id = ?", (request_id,)
        ).fetchone()
        if row is None:
            raise WorkflowError(f"Workflow request {request_id} not found.", 404)
        return _row(row)

    def list(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM workflow_requests", []
        if status:
            sql += " WHERE status = ?"
            args.append(status)
        sql += " ORDER BY created_at DESC LIMIT ?"
        args.append(limit)
        return [_row(r) for r in self._conn.execute(sql, args).fetchall()]

    def decide(self, request_id: str, decision: WorkflowDecision, dispatcher=None) -> dict[str, Any]:
        current = self.get(request_id)
        if current["status"] != "pending_approval":
            raise WorkflowError(f"Request is already '{current['status']}'.", 409)
        if decision.approver.strip().lower() == current["requester"].strip().lower():
            raise WorkflowError("Requesters cannot approve their own requests.", 403)

        status = "approved" if decision.decision == "approve" else "rejected"
        self._update(request_id, status=status, approver=decision.approver, decision_comment=decision.comment)
        if status == "approved":
            dispatch = (dispatcher or dispatch_approved)(self.get(request_id))
            ok = all(r.get("status") in {"sent", "created", "not_configured"} for r in dispatch.values())
            self._update(
                request_id,
                status="dispatched" if ok else "dispatch_failed",
                dispatch_result=json.dumps(dispatch),
            )
        return self.get(request_id)

    def _update(self, request_id: str, **fields) -> None:
        fields["updated_at"] = _now()
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._lock:
            self._conn.execute(
                f"UPDATE workflow_requests SET {cols} WHERE request_id = ?", (*fields.values(), request_id)
            )
            self._conn.commit()


def _row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["source_citations"] = json.loads(d["source_citations"] or "[]")
    d["dispatch_result"] = json.loads(d["dispatch_result"]) if d["dispatch_result"] else None
    return d


# ----------------------------------------------------------------- integrations
def _safe_post(name: str, url: str, payload: dict, headers: dict | None = None) -> dict[str, Any]:
    try:
        r = requests.post(url, json=payload, headers=headers, timeout=20)
        result: dict[str, Any] = {"status": "sent" if r.ok else "error", "http_status": r.status_code}
        if name == "n8n":
            try:
                result["response"] = r.json()
            except ValueError:
                pass
        return result
    except requests.RequestException as exc:
        return {"status": "error", "message": f"{type(exc).__name__}: {exc}"}


def dispatch_approved(request: dict[str, Any]) -> dict[str, Any]:
    """Send an approved request to every configured integration."""
    payload = {
        "request_id": request["request_id"],
        "request_type": request["request_type"],
        "requester": request["requester"],
        "details": request["details"],
        "priority": request["priority"],
        "source_citations": request["source_citations"],
        "approval": {"status": "approved", "approver": request["approver"], "comment": request["decision_comment"]},
        "source": "EnterpriseIQ",
    }
    results: dict[str, Any] = {}
    results["n8n"] = (
        _safe_post("n8n", config.N8N_WEBHOOK_URL, payload)
        if config.N8N_WEBHOOK_URL
        else {"status": "not_configured"}
    )
    results["power_automate"] = (
        _safe_post("power_automate", config.POWER_AUTOMATE_WEBHOOK_URL, payload)
        if config.POWER_AUTOMATE_WEBHOOK_URL
        else {"status": "not_configured"}
    )
    if all([config.DATAVERSE_URL, config.DATAVERSE_ACCESS_TOKEN, config.DATAVERSE_ENTITY_SET]):
        r = _safe_post(
            "dataverse",
            f"{config.DATAVERSE_URL}/api/data/v9.2/{config.DATAVERSE_ENTITY_SET}",
            {
                "cr_name": request["request_type"][:100],
                "cr_requester": request["requester"],
                "cr_details": request["details"],
                "cr_externalrequestid": request["request_id"],
            },
            headers={
                "Authorization": f"Bearer {config.DATAVERSE_ACCESS_TOKEN}",
                "Accept": "application/json",
                "OData-Version": "4.0",
                "OData-MaxVersion": "4.0",
            },
        )
        results["dataverse"] = {**r, "status": "created"} if r["status"] == "sent" else r
    else:
        results["dataverse"] = {"status": "not_configured"}
    return results


_store: WorkflowStore | None = None


def get_workflow_store() -> WorkflowStore:
    global _store
    if _store is None:
        _store = WorkflowStore()
    return _store
