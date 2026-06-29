"""
Streamlit Demo App — RAG Document Q&A
Run: streamlit run app/streamlit_app.py
"""

import streamlit as st
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.rag_pipeline import (
    load_documents, chunk_documents, build_vectorstore,
    load_vectorstore, build_rag_chain, query, CHROMA_DB_DIR
)
from pathlib import Path

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 RAG Document Q&A System")
st.caption("Upload documents → Ask questions → Get grounded answers with source citations")

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    top_k = st.slider("Top-K Retrieval", 2, 8, 4)
    st.divider()
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDFs or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files and st.button("🔨 Build Vector Store", type="primary"):
        save_dir = "data/sample_docs"
        os.makedirs(save_dir, exist_ok=True)

        for f in uploaded_files:
            with open(f"{save_dir}/{f.name}", "wb") as out:
                out.write(f.read())

        with st.spinner("Chunking and embedding documents..."):
            docs   = load_documents(save_dir)
            chunks = chunk_documents(docs)
            build_vectorstore(chunks)
        st.success(f"✅ Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s)")

    st.divider()
    st.markdown("**Stack:** LangChain · ChromaDB · OpenAI · Streamlit")
    st.markdown("**By:** [Tharun Byreddy](https://github.com/TharunByreddy)")

# ─── Main Q&A Interface ────────────────────────────────────────────────────────
if not Path(CHROMA_DB_DIR).exists():
    st.info("👈 Upload documents and build the vector store to get started.")
    st.stop()

# Load chain (cached)
@st.cache_resource
def get_chain(k):
    vs = load_vectorstore()
    return build_rag_chain(vs, k=k)

chain = get_chain(top_k)

# Question input
question = st.text_input(
    "💬 Ask a question about your documents:",
    placeholder="e.g. What are the key findings? What methodology was used?"
)

if question:
    with st.spinner("Searching and generating answer..."):
        result = query(chain, question)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📝 Answer")
        st.write(result["answer"])

    with col2:
        st.subheader("📌 Sources")
        for src in result["sources"]:
            st.code(src, language=None)

# ─── Example Questions ─────────────────────────────────────────────────────────
st.divider()
st.subheader("💡 Example Questions")
examples = [
    "What are the main conclusions?",
    "What data or methodology was used?",
    "Summarize the key findings.",
    "What limitations are mentioned?",
]
cols = st.columns(2)
for i, ex in enumerate(examples):
    if cols[i % 2].button(ex, key=ex):
        st.rerun()
