"""EnterpriseIQ Streamlit dashboard (talks to the FastAPI backend over HTTP)."""
import os

import requests
import streamlit as st

st.set_page_config(page_title="EnterpriseIQ", page_icon="🧠", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem;}
      .eiq-header {display:flex; align-items:baseline; gap:.75rem; margin-bottom:.2rem;}
      .eiq-header h1 {margin:0; font-size:2rem;}
      .eiq-sub {color:#6b7280; margin-bottom:1rem;}
      .pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem; font-weight:600;}
      .pill-ok {background:#dcfce7; color:#166534;}
      .pill-warn {background:#fef3c7; color:#92400e;}
      .pill-info {background:#dbeafe; color:#1e40af;}
      .pill-err {background:#fee2e2; color:#991b1b;}
      .src {border-left:3px solid #FFCC00; padding:.4rem .8rem; background:#fafafa; margin:.3rem 0; border-radius:4px;}
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_API = os.getenv("ENTERPRISEIQ_API_URL", "http://localhost:8000")
API = st.sidebar.text_input("API base URL", DEFAULT_API).rstrip("/")

STATUS_PILL = {
    "pending_approval": "pill-warn",
    "approved": "pill-info",
    "dispatched": "pill-ok",
    "rejected": "pill-err",
    "dispatch_failed": "pill-err",
}
MODE_LABEL = {
    "azure_openai": ("Azure OpenAI · generated", "pill-ok"),
    "ollama": ("Ollama · generated", "pill-ok"),
    "extractive_fallback": ("Extractive fallback · no LLM", "pill-warn"),
    "insufficient_evidence": ("Insufficient evidence", "pill-err"),
    "no_documents": ("No documents indexed", "pill-err"),
    "tool_calling": ("LLM tool calling", "pill-info"),
    "tool_calling_unavailable": ("Tool calling unavailable · no LLM", "pill-warn"),
}


def api(method: str, path: str, **kwargs):
    try:
        r = requests.request(method, f"{API}{path}", timeout=kwargs.pop("timeout", 60), **kwargs)
    except requests.RequestException as exc:
        return None, f"API unreachable at {API}: {exc}"
    if r.ok:
        return r.json(), None
    try:
        detail = r.json().get("detail")
    except ValueError:
        detail = r.text
    return None, f"{r.status_code}: {detail}"


def pill(text: str, css: str) -> str:
    return f'<span class="pill {css}">{text}</span>'


def show_sources(sources, cited):
    if not sources:
        st.caption("No passages retrieved.")
        return
    for s in sources:
        used = "✅ cited" if s["citation"] in cited else "retrieved"
        page = f" · page {s['page']}" if s.get("page") else ""
        with st.expander(f"[{s['citation']}] {s['filename']} · chunk {s['chunk_index']}{page} · relevance {s['relevance']} · {used}"):
            st.markdown(f'<div class="src">{s.get("text") or s["excerpt"]}</div>', unsafe_allow_html=True)
            st.caption(f"document_id {s['document_id']}")


status, status_err = api("GET", "/api/status", timeout=10)

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("System status")
    if status_err:
        st.error(status_err)
    else:
        llm_ok = status["llm_configured"]
        st.markdown(
            pill(f"LLM: {status['llm_provider']}" + (f" ({status['llm_model']})" if status["llm_model"] else ""),
                 "pill-ok" if llm_ok else "pill-warn"),
            unsafe_allow_html=True,
        )
        st.markdown(pill(f"Embeddings: {status['embedding_provider']}", "pill-info"), unsafe_allow_html=True)
        st.markdown(
            pill("Tool calling: on" if status["tool_calling_available"] else "Tool calling: needs an LLM",
                 "pill-ok" if status["tool_calling_available"] else "pill-warn"),
            unsafe_allow_html=True,
        )
        if not llm_ok:
            st.caption("Set LLM_PROVIDER=ollama or azure in .env for generated answers and tool calling.")
    st.divider()
    st.subheader("Index a document")
    upload = st.file_uploader("PDF, DOCX, TXT or MD", type=["pdf", "docx", "txt", "md"])
    if st.button("Index document", disabled=upload is None, width="stretch", type="primary"):
        with st.spinner(f"Loading, splitting and embedding {upload.name}..."):
            data, err = api(
                "POST", "/api/ingest", timeout=300,
                files={"file": (upload.name, upload.getvalue(), upload.type or "application/octet-stream")},
            )
        if err:
            st.error(f"Indexing failed: {err}")
        elif data["status"] == "duplicate":
            st.info(f"{upload.name}: identical content already indexed, skipped.")
        else:
            verb = "Re-indexed" if data["status"] == "replaced" else "Indexed"
            st.success(f"{verb} {data['chunks_indexed']} chunks from {data['filename']}")

# -------------------------------------------------------------------- header
st.markdown('<div class="eiq-header"><h1>🧠 EnterpriseIQ</h1></div>', unsafe_allow_html=True)
st.markdown(
    '<div class="eiq-sub">Grounded enterprise knowledge assistant · LangChain RAG · LLM tool calling · '
    "MCP · approval-gated workflows</div>",
    unsafe_allow_html=True,
)

if status:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Indexed documents", status["indexed_documents"])
    c2.metric("Indexed chunks", status["indexed_chunks"])
    c3.metric("Pending approvals", status["pending_workflows"])
    c4.metric("Top-k / min relevance", f"{status['top_k']} / {status['min_relevance']}")

tab_ask, tab_agent, tab_docs, tab_wf, tab_about = st.tabs(
    ["💬 Ask (RAG)", "🛠️ Agent (tool calling)", "📚 Documents", "✅ Workflows", "ℹ️ About"]
)

# ------------------------------------------------------------------ RAG chat
with tab_ask:
    st.caption("Retrieval-augmented answers that cite the indexed passages they use.")
    col1, col2 = st.columns(2)
    top_k = col1.slider("Passages to retrieve (top-k)", 1, 10, status["top_k"] if status else 4)
    min_rel = col2.slider("Minimum relevance", 0.0, 1.0, float(status["min_relevance"]) if status else 0.2, 0.01)
    st.session_state.setdefault("rag_history", [])
    for turn in st.session_state.rag_history:
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            label, css = MODE_LABEL.get(turn["r"]["provider"], (turn["r"]["provider"], "pill-info"))
            st.markdown(pill(label, css), unsafe_allow_html=True)
            st.markdown(turn["r"]["answer"])
            show_sources(turn["r"]["sources"], turn["r"].get("cited_sources", []))
    question = st.chat_input("Ask about your policies, e.g. How many leave days can I carry forward?")
    if question:
        with st.spinner("Retrieving evidence and generating a grounded answer..."):
            data, err = api("POST", "/api/ask", timeout=300,
                            json={"question": question, "top_k": top_k, "min_relevance": min_rel})
        if err:
            st.error(f"Question failed: {err}")
        else:
            st.session_state.rag_history.append({"q": question, "r": data})
            st.rerun()
    if st.session_state.rag_history and st.button("Clear conversation"):
        st.session_state.rag_history = []
        st.rerun()

# ---------------------------------------------------------------- tool agent
with tab_agent:
    st.markdown(pill("AI tool-calling mode", "pill-info"), unsafe_allow_html=True)
    st.caption(
        "The LLM chooses between search_knowledge_base, retrieve_document_sources and create_workflow_request. "
        "Workflow requests it creates wait for human approval."
    )
    if status and not status["tool_calling_available"]:
        st.warning("No LLM is configured, so the model cannot select tools. You'll get the plain retrieval result.")
    requester = st.text_input("Acting as (requester)", "demo.user", key="agent_requester")
    examples = [
        "How many annual leave days can I carry forward, and by when must I use them?",
        "Which document says how fast customs holds must be handled?",
        "Please raise a leave exception: I need to carry forward 8 days because of the Q1 project freeze.",
    ]
    picked = st.selectbox("Example prompts", ["(write your own)"] + examples)
    agent_q = st.text_area("Instruction", "" if picked == "(write your own)" else picked)
    if st.button("Run agent", type="primary", disabled=len(agent_q.strip()) < 3):
        with st.spinner("Model is selecting and calling tools..."):
            data, err = api("POST", "/api/agent/ask", timeout=300, json={"question": agent_q, "requester": requester})
        if err:
            st.error(f"Agent failed: {err}")
        else:
            label, css = MODE_LABEL.get(data["mode"], (data["mode"], "pill-info"))
            st.markdown(pill(label, css), unsafe_allow_html=True)
            if data.get("notice"):
                st.info(data["notice"])
            st.markdown("#### Answer")
            st.markdown(data["answer"])
            if data["tool_calls"]:
                st.markdown("#### Tool calls")
                for call in data["tool_calls"]:
                    icon = "✅" if call["status"] == "success" else "⚠️"
                    with st.expander(f"{icon} step {call['step']} · {call['tool']}"):
                        st.json(call["args"])
                        st.code(call.get("result_preview", ""), language="text")
            for wf in data.get("workflow_requests", []):
                st.warning(f"Workflow request {wf['request_id'][:8]}… created — status **{wf['status']}**. "
                           "Approve or reject it in the Workflows tab.")
            st.markdown("#### Sources")
            show_sources(data["sources"], data.get("cited_sources", []))

# ----------------------------------------------------------------- documents
with tab_docs:
    docs, err = api("GET", "/api/documents")
    if err:
        st.error(err)
    elif not docs["documents"]:
        st.info("No documents indexed yet. Upload one from the sidebar (try the files in sample_docs/).")
    else:
        st.dataframe(docs["documents"], width="stretch", hide_index=True)
        st.markdown("#### Inspect retrieval")
        q = st.text_input("Search passages without generating an answer", key="doc_search")
        names = ["(all documents)"] + [d["filename"] for d in docs["documents"]]
        only = st.selectbox("Limit to file", names)
        if q:
            data, err = api("POST", "/api/search", json={
                "query": q, "top_k": 5, "filename": None if only == names[0] else only})
            if err:
                st.error(err)
            for i, hit in enumerate((data or {}).get("results", []), start=1):
                with st.expander(f"#{i} {hit['source']} · chunk {hit['chunk_index']} · relevance {hit['relevance']}"):
                    st.write(hit["text"])
        st.markdown("#### Remove a document")
        target = st.selectbox("Document", [f"{d['filename']} ({d['document_id']})" for d in docs["documents"]])
        if st.button("Delete from index"):
            doc_id = target.rsplit("(", 1)[1].rstrip(")")
            _, err = api("DELETE", f"/api/documents/{doc_id}")
            st.error(err) if err else st.rerun()

# ----------------------------------------------------------------- workflows
with tab_wf:
    types, _ = api("GET", "/api/workflows/types")
    left, right = st.columns([1, 1.4])
    with left:
        st.markdown("#### New request")
        with st.form("wf_form", clear_on_submit=True):
            wf_requester = st.text_input("Requester", "demo.user")
            wf_type = st.selectbox("Request type", (types or {}).get("request_types", []))
            wf_priority = st.selectbox("Priority", ["normal", "low", "high"])
            wf_details = st.text_area("Details", placeholder="Describe the action or clarification needed.")
            if st.form_submit_button("Submit for approval", type="primary"):
                data, err = api("POST", "/api/workflows/submit", json={
                    "requester": wf_requester, "request_type": wf_type,
                    "priority": wf_priority, "details": wf_details})
                if err:
                    st.error(err)
                else:
                    st.success(f"Created {data['request_id'][:8]}… — pending approval")
    with right:
        st.markdown("#### Requests")
        filt = st.selectbox("Status", ["all", "pending_approval", "dispatched", "rejected", "dispatch_failed"])
        listing, err = api("GET", "/api/workflows", params=None if filt == "all" else {"status": filt})
        if err:
            st.error(err)
        for wf in (listing or {}).get("workflows", []):
            title = f"{wf['request_type']} · {wf['requester']} · {wf['priority']} · {wf['created_by']}"
            with st.expander(title, expanded=wf["status"] == "pending_approval"):
                st.markdown(pill(wf["status"], STATUS_PILL.get(wf["status"], "pill-info")), unsafe_allow_html=True)
                st.write(wf["details"])
                st.caption(f"id {wf['request_id']} · created {wf['created_at']}"
                           + (f" · citations {', '.join(wf['source_citations'])}" if wf["source_citations"] else ""))
                if wf["status"] == "pending_approval":
                    approver = st.text_input("Approver", key=f"ap_{wf['request_id']}")
                    comment = st.text_input("Comment", key=f"cm_{wf['request_id']}")
                    a, r = st.columns(2)
                    for col, decision in ((a, "approve"), (r, "reject")):
                        if col.button(decision.title(), key=f"{decision}_{wf['request_id']}", width="stretch"):
                            _, err = api("POST", f"/api/workflows/{wf['request_id']}/decision",
                                         json={"approver": approver, "decision": decision, "comment": comment})
                            st.error(err) if err else st.rerun()
                else:
                    st.caption(f"Decided by {wf['approver']}: {wf['decision_comment'] or '—'}")
                    if wf["dispatch_result"]:
                        st.json(wf["dispatch_result"])

# --------------------------------------------------------------------- about
with tab_about:
    st.markdown(
        """
**EnterpriseIQ** is a portfolio project demonstrating:

- **LangChain RAG** — custom LangChain document loaders, `RecursiveCharacterTextSplitter`,
  `langchain-chroma` persistent vector store, LCEL prompt → model → parser chain, `[S#]` citations
  and an explicit insufficient-evidence path.
- **LLM tool calling** — `bind_tools` with three allowlisted, Pydantic-validated tools.
- **MCP server** — the same capabilities exposed to MCP clients (`python -m mcp_server.server`).
- **Approval-gated workflows** — nothing reaches n8n / Power Automate / Dataverse until a named
  human (not the requester) approves it.

This is a development build: there is no authentication, so it must not be exposed to real users as-is.
        """
    )
