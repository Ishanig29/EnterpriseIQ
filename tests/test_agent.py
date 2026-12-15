"""Tool calling with a scripted (mocked) chat model.

The model emits real LangChain tool_calls; the agent validates and runs the tools and
feeds ToolMessages back. No external LLM is contacted.
"""
from langchain_core.messages import AIMessage, ToolMessage

from backend.agent import run_agent


def _tool_msgs(msgs):
    return [m for m in msgs if isinstance(m, ToolMessage)]


def test_model_selects_search_tool_and_gets_results(loaded_kb, store, scripted_model):
    def script(msgs):
        if not _tool_msgs(msgs):
            return AIMessage(
                content="",
                tool_calls=[{"name": "search_knowledge_base", "args": {"query": "annual leave carry forward days"}, "id": "c1"}],
            )
        tool_output = _tool_msgs(msgs)[-1].content
        assert "[S1]" in tool_output and "carry forward" in tool_output
        return AIMessage(content="You can carry forward up to 5 days [S1].")

    model = scripted_model(script)
    result = run_agent("How many leave days can I carry forward?", loaded_kb, store, llm=model)
    assert set(model.bound_tools) == {"search_knowledge_base", "retrieve_document_sources", "create_workflow_request"}
    assert result["mode"] == "tool_calling"
    assert [c["tool"] for c in result["tool_calls"]] == ["search_knowledge_base"]
    assert result["tool_calls"][0]["status"] == "success"
    assert result["cited_sources"] == ["S1"]
    assert result["sources"][0]["filename"] == "leave_policy.txt"
    assert len(model.calls) == 2


def test_workflow_tool_creates_pending_request_with_caller_identity(loaded_kb, store, scripted_model):
    def script(msgs):
        if not _tool_msgs(msgs):
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "search_knowledge_base", "args": {"query": "carry forward leave"}, "id": "a"},
                    {
                        "name": "create_workflow_request",
                        "args": {
                            "request_type": "Leave exception",
                            "details": "Requesting to carry forward 8 days because of a project freeze.",
                            "priority": "normal",
                            "source_citations": ["S1", "S99"],
                        },
                        "id": "b",
                    },
                ],
            )
        return AIMessage(content="Your request is pending approval.")

    result = run_agent("Raise a leave exception to carry forward 8 days", loaded_kb, store,
                       requester="priya.sharma", llm=scripted_model(script))
    assert len(result["workflow_requests"]) == 1
    wf = result["workflow_requests"][0]
    assert wf["status"] == "pending_approval"
    assert wf["requester"] == "priya.sharma"
    assert wf["created_by"] == "agent"
    assert wf["source_citations"] == ["S1"]  # unknown citation dropped
    assert store.get(wf["request_id"])["status"] == "pending_approval"


def test_invalid_tool_arguments_are_rejected_and_returned_to_model(loaded_kb, store, scripted_model):
    def script(msgs):
        if not _tool_msgs(msgs):
            return AIMessage(
                content="",
                tool_calls=[{"name": "create_workflow_request",
                             "args": {"request_type": "Wire money", "details": "short"}, "id": "x"}],
            )
        return AIMessage(content="I could not create that request.")

    model = scripted_model(script)
    result = run_agent("Send money", loaded_kb, store, llm=model)
    assert result["tool_calls"][0]["status"] == "error"
    assert store.list() == []
    returned = _tool_msgs(model.calls[1])[0]
    assert returned.tool_call_id == "x"


def test_unknown_tool_is_blocked(loaded_kb, store, scripted_model):
    def script(msgs):
        if not _tool_msgs(msgs):
            return AIMessage(content="", tool_calls=[{"name": "run_shell", "args": {"cmd": "rm -rf /"}, "id": "z"}])
        return AIMessage(content="That tool is not available.")

    model = scripted_model(script)
    result = run_agent("delete everything", loaded_kb, store, llm=model)
    assert result["tool_calls"][0]["status"] == "error"
    assert "not allowed" in _tool_msgs(model.calls[1])[0].content


def test_iteration_limit(loaded_kb, store, scripted_model):
    model = scripted_model(lambda msgs: AIMessage(
        content="", tool_calls=[{"name": "search_knowledge_base", "args": {"query": "leave policy"}, "id": f"id{len(msgs)}"}]))
    result = run_agent("loop", loaded_kb, store, llm=model, max_iterations=3)
    assert len(result["tool_calls"]) == 3
    assert "tool-call limit" in result["answer"]


def test_no_llm_gives_honest_fallback(loaded_kb, store):
    result = run_agent("How many days of annual leave do full-time employees get?", loaded_kb, store)
    assert result["mode"] == "tool_calling_unavailable"
    assert result["tool_calls"] == []
    assert "No LLM provider" in result["notice"]
