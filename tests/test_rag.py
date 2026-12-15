from langchain_core.messages import AIMessage

from backend.rag import INSUFFICIENT_EVIDENCE, answer_question, extract_citations


def test_empty_knowledge_base(kb):
    result = answer_question("What is the leave policy?", kb)
    assert result["provider"] == "no_documents"
    assert result["sources"] == []


def test_extractive_fallback_cites_sources(loaded_kb):
    result = answer_question("How many days of annual leave do full-time employees get?", loaded_kb)
    assert result["provider"] == "extractive_fallback"
    assert "20 working days" in result["answer"]
    assert "S1" in result["cited_sources"]
    assert result["sources"][0]["filename"] == "leave_policy.txt"
    assert "Extractive mode" in result["answer"]


def test_unsupported_question_reports_insufficient_evidence(loaded_kb):
    for q in ["What is the parental leave policy for adoption?", "What is the share price?"]:
        result = answer_question(q, loaded_kb)
        assert result["provider"] == "insufficient_evidence", q
        assert result["answer"] == INSUFFICIENT_EVIDENCE


def test_llm_chain_receives_retrieved_context_and_citations_are_parsed(loaded_kb, scripted_model):
    model = scripted_model(lambda msgs: AIMessage(content="Employees can carry forward up to 5 days [S1][S9]."))
    result = answer_question("How many leave days can be carried forward?", loaded_kb, llm=model)
    prompt_text = "\n".join(m.content for m in model.calls[0])
    assert "Answer ONLY from the numbered context" in prompt_text
    assert "[S1] (source: leave_policy.txt" in prompt_text
    assert "carry forward up to 5 unused" in prompt_text
    assert result["cited_sources"] == ["S1"]
    assert result["invalid_citations"] == ["S9"]
    assert result["grounded"] is True


def test_llm_saying_insufficient_is_not_grounded(loaded_kb, scripted_model):
    model = scripted_model(lambda msgs: AIMessage(content=INSUFFICIENT_EVIDENCE))
    result = answer_question("How many leave days can be carried forward?", loaded_kb, llm=model)
    assert result["grounded"] is False


def test_extract_citations_dedupes():
    assert extract_citations("a [S2] b [S2] c [S1]", 2) == (["S2", "S1"], [])
