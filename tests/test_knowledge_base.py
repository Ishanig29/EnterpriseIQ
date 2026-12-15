from backend.knowledge_base import make_splitter


def test_splitter_is_configurable_and_records_start_index():
    splitter = make_splitter(chunk_size=120, chunk_overlap=20)
    from langchain_core.documents import Document

    chunks = splitter.split_documents([Document(page_content="word " * 200, metadata={"source": "a.txt"})])
    assert len(chunks) > 3
    assert all(len(c.page_content) <= 120 for c in chunks)
    assert all("start_index" in c.metadata and c.metadata["source"] == "a.txt" for c in chunks)


def test_empty_collection_retrieves_nothing(kb):
    assert kb.count() == 0
    assert kb.retrieve("anything at all") == []


def test_ingest_preserves_metadata(kb):
    result = kb.ingest("leave_policy.txt", b"Full-time employees receive 20 working days of paid annual leave.")
    assert result["status"] == "indexed"
    data = kb.store.get(include=["metadatas"])
    meta = data["metadatas"][0]
    for key in ("source", "document_id", "content_hash", "chunk_index", "file_type", "ingested_at", "start_index"):
        assert key in meta
    assert meta["source"] == "leave_policy.txt"


def test_duplicate_upload_is_skipped(kb):
    raw = b"Expense claims must be submitted within 30 days."
    first = kb.ingest("expenses.txt", raw)
    count = kb.count()
    second = kb.ingest("expenses_copy.txt", raw)
    assert second["status"] == "duplicate"
    assert second["document_id"] == first["document_id"]
    assert kb.count() == count


def test_reupload_same_filename_replaces_old_chunks(kb):
    kb.ingest("policy.txt", b"Old rule: claims within 60 days.")
    result = kb.ingest("policy.txt", b"New rule: claims within 30 days.")
    assert result["status"] == "replaced"
    docs = kb.list_documents()
    assert len(docs) == 1
    hits = kb.retrieve("claims within days rule", min_relevance=0)
    assert all("60" not in h.text for h in hits)


def test_retrieval_ranks_correct_document_first(loaded_kb):
    cases = {
        "How many days of annual leave do full-time employees get?": "leave_policy.txt",
        "What is the meal allowance for domestic travel?": "expense_policy.txt",
        "When must the customer be contacted for a customs hold?": "shipment_exception_sop.md",
        "Is multi-factor authentication required for VPN?": "it_access_policy.md",
    }
    for question, expected in cases.items():
        hits = loaded_kb.retrieve(question, top_k=3)
        assert hits, question
        assert hits[0].source == expected, (question, [h.source for h in hits])


def test_source_filter_and_delete(loaded_kb):
    hits = loaded_kb.retrieve("approval", top_k=5, min_relevance=0, source="it_access_policy.md")
    assert hits and all(h.source == "it_access_policy.md" for h in hits)
    doc_id = hits[0].document_id
    assert loaded_kb.delete_document(doc_id) > 0
    assert all(d["filename"] != "it_access_policy.md" for d in loaded_kb.list_documents())


def test_list_documents(loaded_kb):
    names = {d["filename"] for d in loaded_kb.list_documents()}
    assert names == {"leave_policy.txt", "expense_policy.txt", "it_access_policy.md", "shipment_exception_sop.md"}
