import requests
import streamlit as st

st.set_page_config(page_title="EnterpriseIQ", page_icon="🧠", layout="wide")
API = st.sidebar.text_input("API base URL", "http://localhost:8000").rstrip("/")

st.title("🧠 EnterpriseIQ")
st.caption("Enterprise knowledge assistant · RAG · AI workflows")
st.markdown("Upload trusted knowledge documents, ask grounded questions, and route follow-up requests.")

with st.sidebar:
    st.subheader("Knowledge base")
    upload = st.file_uploader("Upload PDF, DOCX, TXT or MD", type=["pdf", "docx", "txt", "md"])
    if st.button("Index document", disabled=upload is None, use_container_width=True):
        try:
            response = requests.post(
                f"{API}/api/ingest",
                files={"file": (upload.name, upload.getvalue(), upload.type or "application/octet-stream")},
                timeout=120,
            )
            response.raise_for_status()
            st.success(f"Indexed {response.json()['chunks_indexed']} chunks from {upload.name}")
        except Exception as e:
            st.error(f"Indexing failed: {e}")
    if st.button("Check API", use_container_width=True):
        try:
            data = requests.get(f"{API}/api/health", timeout=10).json()
            st.success(f"API online · {data['indexed_chunks']} chunks indexed")
        except Exception as e:
            st.error(f"API unavailable: {e}")

tab_ask, tab_workflow, tab_about = st.tabs(["Ask knowledge base", "Create workflow request", "About"])

with tab_ask:
    question = st.text_area("Ask a question about your indexed documents", placeholder="What is the annual leave entitlement?")
    top_k = st.slider("Number of retrieved passages", 1, 8, 4)
    if st.button("Ask EnterpriseIQ", type="primary"):
        if len(question.strip()) < 3:
            st.warning("Enter a question first.")
        else:
            try:
                with st.spinner("Retrieving evidence and generating response..."):
                    response = requests.post(
                        f"{API}/api/ask",
                        json={"question": question, "top_k": top_k},
                        timeout=180,
                    )
                    response.raise_for_status()
                    data = response.json()
                st.markdown("### Answer")
                st.write(data["answer"])
                st.caption(f"Answer mode: {data['provider']}")
                st.markdown("### Retrieved sources")
                if not data["sources"]:
                    st.info("No sources retrieved. Upload a document first.")
                for source in data["sources"]:
                    with st.expander(f"[{source['citation']}] {source['filename']} · chunk {source['chunk_index']}"):
                        st.write(source["excerpt"])
                        st.caption(f"Vector distance: {source['relevance_distance']} (lower is closer)")
            except Exception as e:
                st.error(f"Question failed: {e}")

with tab_workflow:
    st.markdown("Submit a follow-up request to the configured workflow integrations.")
    requester = st.text_input("Requester", "demo.user")
    request_type = st.selectbox("Request type", ["HR policy clarification", "IT access request", "Expense clarification", "General support"])
    details = st.text_area("Request details", placeholder="Describe the action or clarification needed.")
    if st.button("Submit request"):
        try:
            response = requests.post(
                f"{API}/api/workflows/submit",
                json={"requester": requester, "request_type": request_type, "details": details},
                timeout=30,
            )
            response.raise_for_status()
            st.json(response.json())
        except Exception as e:
            st.error(f"Request failed: {e}")

with tab_about:
    st.markdown("""
    **EnterpriseIQ** demonstrates:
    - Retrieval-Augmented Generation with ChromaDB
    - Document chunking, embeddings, retrieval and source references
    - Azure OpenAI / Ollama model adapters
    - FastAPI endpoints for Copilot Studio custom connectors
    - Optional Power Automate and Dataverse integrations

    This portfolio build is a development starter. Secure authentication, authorization,
    tenant configuration and production monitoring are required before real enterprise use.
    """)
