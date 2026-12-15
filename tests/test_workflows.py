import pytest
from pydantic import ValidationError

from backend import workflows
from backend.workflows import WorkflowCreate, WorkflowDecision, WorkflowError


def _req(**kw):
    base = dict(request_type="IT access request", requester="arun.k", details="Need SAP read access for audit.")
    base.update(kw)
    return WorkflowCreate(**base)


def test_validation_rejects_unknown_type_and_blank_fields():
    with pytest.raises(ValidationError):
        _req(request_type="Transfer funds")
    with pytest.raises(ValidationError):
        _req(details="    ")
    with pytest.raises(ValidationError):
        _req(priority="urgent")


def test_new_request_is_pending_and_not_dispatched(store, monkeypatch):
    called = []
    monkeypatch.setattr(workflows, "dispatch_approved", lambda r: called.append(r) or {})
    rec = store.create(_req())
    assert rec["status"] == "pending_approval"
    assert called == []


def test_self_approval_blocked(store):
    rec = store.create(_req())
    with pytest.raises(WorkflowError) as e:
        store.decide(rec["request_id"], WorkflowDecision(approver="Arun.K", decision="approve"))
    assert e.value.status_code == 403


def test_reject_does_not_dispatch(store):
    rec = store.create(_req())
    sent = []
    out = store.decide(rec["request_id"], WorkflowDecision(approver="manager.m", decision="reject"),
                       dispatcher=lambda r: sent.append(r) or {})
    assert out["status"] == "rejected" and sent == []


def test_approve_dispatches_once(store):
    rec = store.create(_req())
    sent = []
    out = store.decide(rec["request_id"], WorkflowDecision(approver="manager.m", decision="approve", comment="ok"),
                       dispatcher=lambda r: sent.append(r) or {"n8n": {"status": "sent"}})
    assert out["status"] == "dispatched"
    assert out["approver"] == "manager.m"
    assert len(sent) == 1 and sent[0]["status"] == "approved"
    with pytest.raises(WorkflowError) as e:
        store.decide(rec["request_id"], WorkflowDecision(approver="manager.m", decision="approve"))
    assert e.value.status_code == 409


def test_failed_dispatch_is_recorded(store):
    rec = store.create(_req())
    out = store.decide(rec["request_id"], WorkflowDecision(approver="manager.m", decision="approve"),
                       dispatcher=lambda r: {"n8n": {"status": "error", "message": "timeout"}})
    assert out["status"] == "dispatch_failed"
    assert out["dispatch_result"]["n8n"]["status"] == "error"


def test_dispatch_payload_to_n8n(monkeypatch, store):
    captured = {}

    class Resp:
        ok, status_code = True, 200

        def json(self):
            return {"status": "recorded"}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["url"], captured["json"] = url, json
        return Resp()

    monkeypatch.setattr(workflows.config, "N8N_WEBHOOK_URL", "http://n8n.local/webhook/enterpriseiq")
    monkeypatch.setattr(workflows.requests, "post", fake_post)
    rec = store.create(_req())
    out = store.decide(rec["request_id"], WorkflowDecision(approver="manager.m", decision="approve"))
    assert out["status"] == "dispatched"
    assert captured["json"]["approval"]["status"] == "approved"
    assert captured["json"]["request_id"] == rec["request_id"]
    assert out["dispatch_result"]["n8n"]["response"] == {"status": "recorded"}
    assert out["dispatch_result"]["power_automate"]["status"] == "not_configured"
