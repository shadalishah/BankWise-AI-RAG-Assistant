# 🏦 BankWise — AI RAG Assistant for Banking Support

> A Retrieval-Augmented Generation (RAG) assistant that answers banking questions accurately by grounding responses in a curated knowledge base — built with **LangChain**, **FAISS**, and **Google Gemini**.

## 📌 Overview

BankWise tackles a real business problem: generic chatbots hallucinate when asked domain-specific banking questions. This project designs and implements a full RAG pipeline that retrieves the most relevant banking Q&A content before generating an answer, so responses stay factually grounded instead of guessed.

The project covers the complete lifecycle — data quality auditing, chunking/embedding strategy, vector search, LLM integration, and packaging into a deployable Streamlit app.

## 🎯 Key Features

- **Grounded Q&A**: Retrieves relevant context from a 1,000-entry banking knowledge base before generating any answer, reducing hallucination risk.
- **Semantic Search**: Uses `sentence-transformers/all-MiniLM-L6-v2` embeddings with a local **FAISS** vector index for fast, relevant retrieval.
- **LLM Generation**: Integrates **Google Gemini** (via LangChain) with a custom system prompt engineered for concise, professional banking responses.
- **Production-Minded Design**: Includes a documented chunking strategy (500-char chunks, 50-char overlap), a diagnostic test suite for retrieval + generation, and deployment artifacts (`app.py`, `requirements.txt`) for a Streamlit front end.

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Orchestration | LangChain (LCEL) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector Store | FAISS |
| LLM | Google Gemini (2.0/2.5 Flash) |
| Data | Pandas |
| Deployment | Streamlit |
| Environment | Google Colab |

## 📂 Dataset

`banking_knowledge_base_1000.csv` — 1,000 curated Q&A pairs spanning core banking topics (accounts, deposits, loans, cards, digital banking, etc.), organized by `Section`.

## 🔄 Pipeline

1. **Data Quality Audit** — checked for nulls, duplicates, and text-length distribution to confirm RAG readiness (100% quality score, zero missing values).
2. **Chunking** — `RecursiveCharacterTextSplitter` (500 chars / 50 overlap) to preserve context across Q&A pairs.
3. **Embedding & Indexing** — chunks embedded with MiniLM and stored in a local FAISS index.
4. **Retrieval + Generation** — top-k similarity search feeds a Gemini-powered LCEL chain with a custom banking-assistant prompt.
5. **Diagnostics** — isolated tests to verify FAISS retrieval and Gemini connectivity independently, plus exponential backoff for API rate limits.
6. **Deployment Packaging** — exported `app.py` (Streamlit) and `requirements.txt` for hand-off to a live app.

## 📁 Project Structure

```
BankWise-AI-RAG-Assistant/
├── BankWise-AI-RAG-Assistant.ipynb   # Full pipeline: EDA → RAG design → build → deploy artifacts
├── banking_knowledge_base_1000.csv   # Source knowledge base (1,000 Q&A pairs)
└── README.md
```

## 🚀 Getting Started

1. Open `BankWise-AI-RAG-Assistant.ipynb` in Google Colab (or Jupyter).
2. Add your `GOOGLE_API_KEY` (Gemini) to Colab Secrets or your environment.
3. Run the notebook top to bottom — it installs dependencies, builds the FAISS index, and launches the RAG chain.
4. For a standalone app, use the generated `app.py` + `requirements.txt` with `streamlit run app.py`.

## 💡 Skills Demonstrated

`RAG architecture design` · `LangChain (LCEL)` · `vector databases (FAISS)` · `prompt engineering` · `LLM API integration` · `data quality auditing` · `debugging production API errors (404/429 handling)` · `deployment packaging`

## 🔮 Future Improvements

- Add automated retrieval-quality evaluation (e.g., RAGAS)
- Support multi-turn conversational memory
- Add hybrid search (keyword + semantic)
- Containerize with Docker for production deployment

## 👤 Author

**Shad Ali Shah**
📧 shadalishah45@gmail.com
🔗 [linkedin.com/in/shadalishah](https://www.linkedin.com/in/shadalishah/)
