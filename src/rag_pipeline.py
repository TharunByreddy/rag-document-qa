"""
RAG (Retrieval-Augmented Generation) Pipeline
Author: Tharun Byreddy
GitHub: https://github.com/TharunByreddy
"""

import os
from pathlib import Path
from typing import List, Dict, Any

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import chromadb


# ─── Config ────────────────────────────────────────────────────────────────────
CHROMA_DB_DIR = "data/chroma_db"
DOCS_DIR      = "data/sample_docs"
EMBED_MODEL   = "text-embedding-3-small"
LLM_MODEL     = "gpt-4o-mini"
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 100


# ─── Prompt Template ───────────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a precise Q&A assistant. Use ONLY the provided context to answer.
If the answer is not in the context, say "I don't have enough information."

Context:
{context}

Question: {question}

Answer:"""
)


# ─── Document Loader ───────────────────────────────────────────────────────────
def load_documents(docs_dir: str = DOCS_DIR) -> List:
    """Load PDFs and text files from directory."""
    docs = []

    # PDF files
    pdf_loader = DirectoryLoader(docs_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
    docs.extend(pdf_loader.load())

    # Text files
    txt_loader = DirectoryLoader(docs_dir, glob="**/*.txt", loader_cls=TextLoader)
    docs.extend(txt_loader.load())

    print(f"[✓] Loaded {len(docs)} document pages")
    return docs


# ─── Chunking ──────────────────────────────────────────────────────────────────
def chunk_documents(docs: List) -> List:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(docs)
    print(f"[✓] Created {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


# ─── Vector Store ──────────────────────────────────────────────────────────────
def build_vectorstore(chunks: List, persist_dir: str = CHROMA_DB_DIR) -> Chroma:
    """Embed chunks and store in ChromaDB."""
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    print(f"[✓] Vector store built → {persist_dir}")
    return vectorstore


def load_vectorstore(persist_dir: str = CHROMA_DB_DIR) -> Chroma:
    """Load existing ChromaDB vector store."""
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)


# ─── RAG Chain ─────────────────────────────────────────────────────────────────
def build_rag_chain(vectorstore: Chroma, k: int = 4) -> RetrievalQA:
    """Build RetrievalQA chain with custom prompt."""
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT}
    )
    print(f"[✓] RAG chain ready (top-{k} retrieval, model={LLM_MODEL})")
    return chain


# ─── Query ─────────────────────────────────────────────────────────────────────
def query(chain: RetrievalQA, question: str) -> Dict[str, Any]:
    """Run a question through the RAG chain."""
    result = chain.invoke({"query": question})
    sources = list({doc.metadata.get("source", "unknown") for doc in result["source_documents"]})
    return {
        "question": question,
        "answer": result["result"],
        "sources": sources
    }


# ─── Main (CLI) ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG Q&A Pipeline")
    parser.add_argument("--build", action="store_true", help="Build vector store from docs")
    parser.add_argument("--query", type=str, help="Ask a question")
    args = parser.parse_args()

    if args.build:
        docs   = load_documents()
        chunks = chunk_documents(docs)
        vs     = build_vectorstore(chunks)

    if args.query:
        vs    = load_vectorstore()
        chain = build_rag_chain(vs)
        out   = query(chain, args.query)
        print(f"\nQ: {out['question']}")
        print(f"A: {out['answer']}")
        print(f"Sources: {out['sources']}")
