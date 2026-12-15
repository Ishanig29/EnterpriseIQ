"""Streamlit startup test: renders the dashboard headlessly with streamlit.testing."""
import os

from streamlit.testing.v1 import AppTest


def test_dashboard_renders_without_api(monkeypatch):
    monkeypatch.setenv("ENTERPRISEIQ_API_URL", "http://127.0.0.1:9")  # nothing listens here
    at = AppTest.from_file(os.path.join(os.path.dirname(__file__), "..", "frontend", "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert any("API unreachable" in e.value for e in at.error)
    assert [t.label for t in at.tabs][:2] == ["💬 Ask (RAG)", "🛠️ Agent (tool calling)"]
