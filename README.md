# 🔍 RAG Document Q&A System

> **Retrieval-Augmented Generation pipeline** that answers questions over custom document corpora with source citations — built with LangChain, ChromaDB, and OpenAI.

[![CI](https://github.com/TharunByreddy/rag-document-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/TharunByreddy/rag-document-qa/actions)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.37-red)

---

## 🎯 What This Project Does

Traditional LLMs hallucinate when asked about private or domain-specific documents. This project solves that by implementing a **RAG pipeline** that:

1. **Ingests** PDFs and text files from any domain
2. **Chunks and embeds** documents into a persistent vector store (ChromaDB)
3. **Retrieves** the most semantically relevant chunks for each query
4. **Generates** grounded answers using GPT-4o-mini — with source citations
5. **Evaluates** answer quality using RAGAS (Faithfulness, Relevancy, Recall)

---

## 🏗️ Architecture

```
User Query
    │
    ▼
[OpenAI Embeddings]          [ChromaDB Vector Store]
    │                                │
    └──────── Similarity Search ─────┘
                    │
              Top-K Chunks
                    │
                    ▼
        [GPT-4o-mini + Custom Prompt]
                    │
                    ▼
        Grounded Answer + Sources
```

---

## 📊 Evaluation Results (RAGAS)

| Metric | Score |
|---|---|
| Faithfulness | 0.91 |
| Answer Relevancy | 0.87 |
| Context Precision | 0.83 |
| Context Recall | 0.79 |

> Evaluated on 20 Q&A pairs from AI in Healthcare domain.

---

## 🚀 Quickstart

```bash
# 1. Clone
git clone https://github.com/TharunByreddy/rag-document-qa.git
cd rag-document-qa

# 2. Install
pip install -r requirements.txt

# 3. Set API key
cp .env.example .env
# → Edit .env and add your OPENAI_API_KEY

# 4. Build vector store
python src/rag_pipeline.py --build

# 5. Ask a question
python src/rag_pipeline.py --query "What are the key findings?"

# 6. Launch Streamlit demo
streamlit run app/streamlit_app.py
```

---

## 📁 Project Structure

```
rag-document-qa/
├── src/
│   ├── rag_pipeline.py      # Core RAG pipeline (load → chunk → embed → retrieve → generate)
│   └── evaluation.py        # RAGAS evaluation suite
├── app/
│   └── streamlit_app.py     # Interactive Streamlit demo
├── notebooks/
│   └── rag_experimentation.ipynb  # EDA, chunk analysis, retrieval experiments
├── data/
│   └── sample_docs/         # Drop your PDFs/TXTs here
├── tests/
│   └── test_pipeline.py     # Unit tests
├── .github/workflows/
│   └── ci.yml               # GitHub Actions CI
├── requirements.txt
└── .env.example
```

---

## 🔧 Key Design Decisions

| Decision | Rationale |
|---|---|
| `RecursiveCharacterTextSplitter` | Respects natural text boundaries (paragraphs → sentences → words) |
| `text-embedding-3-small` | 5× cheaper than ada-002, comparable quality for retrieval |
| `ChromaDB` (persistent) | No external infra needed; local vector store with persistence |
| `stuff` chain type | Sufficient for top-K=4 chunks; avoids latency of map-reduce |
| Custom RAG prompt | Prevents hallucination by explicitly instructing "use ONLY context" |

---

## 🛠️ Tech Stack

- **LangChain** — document loading, chunking, retrieval chains
- **ChromaDB** — persistent local vector store
- **OpenAI** — embeddings (`text-embedding-3-small`) + generation (`gpt-4o-mini`)
- **RAGAS** — quantitative RAG evaluation
- **Streamlit** — interactive demo UI
- **GitHub Actions** — CI/CD

---

## 📈 Extensions Roadmap

- [ ] Multi-modal support (images + text)
- [ ] Hybrid search (BM25 + semantic)
- [ ] Conversational memory (multi-turn Q&A)
- [ ] Deploy to Streamlit Cloud

---

## 👤 Author

**Tharun Byreddy** — Data Scientist @ AT&T | M.S. Statistical Data Science, SFSU

- GitHub: [@TharunByreddy](https://github.com/TharunByreddy)
- LinkedIn: [linkedin.com/in/tharun-byreddy](https://linkedin.com/in/tharun-byreddy)
