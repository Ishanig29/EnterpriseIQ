"""Test configuration: offline embeddings, temp storage, no LLM, no external integrations."""
import os
import tempfile

_TMP = tempfile.mkdtemp(prefix="enterpriseiq-tests-")
os.environ.update(
    {
        "EMBEDDING_PROVIDER": "hash",
        "LLM_PROVIDER": "none",
        "CHROMA_PATH": os.path.join(_TMP, "chroma"),
        "WORKFLOW_DB_PATH": os.path.join(_TMP, "workflows.db"),
        "N8N_WEBHOOK_URL": "",
        "POWER_AUTOMATE_WEBHOOK_URL": "",
        "DATAVERSE_URL": "",
        "DATAVERSE_ACCESS_TOKEN": "",
    }
)

import uuid  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable  # noqa: E402

import pytest  # noqa: E402
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, BaseMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402

from backend.knowledge_base import KnowledgeBase  # noqa: E402
from backend.providers import HashingEmbeddings  # noqa: E402
from backend.workflows import WorkflowStore  # noqa: E402

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "sample_docs"


class ScriptedChatModel(BaseChatModel):
    """Mock chat model. `script(messages) -> AIMessage` decides each turn, so tests can
    emit real tool_calls and check that tool results come back to the model."""

    script: Callable[[list[BaseMessage]], AIMessage]
    calls: list = []
    bound_tools: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted-test-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.calls.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.script(list(messages)))])

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = [getattr(t, "name", t) for t in tools]
        return self


@pytest.fixture
def kb(tmp_path):
    return KnowledgeBase(
        persist_directory=str(tmp_path / "chroma"),
        collection_name=f"test_{uuid.uuid4().hex[:8]}",
        embeddings=HashingEmbeddings(),
    )


@pytest.fixture
def loaded_kb(kb):
    for path in sorted(SAMPLE_DOCS.iterdir()):
        kb.ingest(path.name, path.read_bytes())
    return kb


@pytest.fixture
def store(tmp_path):
    return WorkflowStore(str(tmp_path / "wf.db"))


@pytest.fixture
def scripted_model():
    def make(script):
        return ScriptedChatModel(script=script, calls=[], bound_tools=[])

    return make
