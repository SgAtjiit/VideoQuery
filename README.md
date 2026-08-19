# 🎬 YouTube RAG AI Assistant & Automated Fact Checker

An enterprise-grade, microservice-decoupled Conversational AI platform that processes YouTube video transcripts, indexes them into a high-performance vector database using **Qdrant**, performs low-latency Conversational RAG with **Groq LLM** (`llama-3.3-70b-versatile`), and automatically extracts and verifies factual claims against live web evidence.

---

## 🛠️ Technology Stack & Badges

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-Llama_3.3_70B-f55036?style=for-the-badge)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-dc2626?style=for-the-badge)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?style=for-the-badge)

![uv](https://img.shields.io/badge/uv-Dependency_Manager-DE5B43?style=for-the-badge)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-e92063?style=for-the-badge)

---

## 💡 System Concept & Key Features

```
               ┌────────────────────────┐
               │   YouTube Video URL    │
               └───────────┬────────────┘
                           │
             1. Transcript Extraction & AI Polish
                           ▼
               ┌────────────────────────┐
               │  Groq LLM Transcript   │
               │   Refinement & Chunk   │
               └───────────┬────────────┘
                           │
             2. Vector Embedding & Indexing
                           ▼
               ┌────────────────────────┐
               │ Qdrant Vector Database │
               └─────┬────────────┬─────┘
                     │            │
  3. Conversational  │            │ 4. Factual Claim
     RAG Retrieval   │            │    Extraction
                     ▼            ▼
               ┌──────────┐  ┌──────────┐
               │ Groq RAG │  │  Search  │
               │   Q&A    │  │ Evidence │
               └──────────┘  └──────────┘
```

- 📹 **YouTube Transcript Fetching & AI Polishing**: Extracts raw captions via `youtube-transcript-api` and transforms broken speech into context-aware, structured text using **Groq LLM**.
- ⚡ **Qdrant Vector Database Similarity Search**: Generates 384-dimensional embeddings via `sentence-transformers/all-MiniLM-L6-v2` and stores chunks under isolated namespace metadata payloads.
- 💬 **Conversational RAG Q&A**: Employs modern LangChain Expression Language (LCEL) chains with conversation history and exact transcript segment citations.
- 🔍 **Automated Multi-Source Fact Checker**: Identifies verifiable factual claims (metrics, statistics, scientific data) and cross-checks them against credible web evidence (**SerpAPI**, **Google Custom Search**, or free **Wikipedia** fallback).
- 📡 **Decoupled FastAPI REST Microservice**: Fully documented OpenAPI Swagger endpoints (`http://localhost:8000/docs`) with structured request logging.

---

## 🏗️ Architecture Directory Structure

```
YouTube-RAG-QA-Bot/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── v1/
│   │   │       ├── endpoints/
│   │   │       │   ├── health.py        # System health & service status monitoring
│   │   │       │   ├── process.py       # Transcript fetch, polish & Qdrant vector indexing
│   │   │       │   ├── qa.py            # RAG Conversational Retrieval Q&A
│   │   │       │   └── claims.py        # Factual claim extraction & web evidence verification
│   │   │       └── router.py            # API v1 Router
│   │   ├── core/
│   │   │   ├── config.py                # Environment configuration settings (pydantic-settings)
│   │   │   └── logging.py               # Structured request & performance logger
│   │   ├── models/
│   │   │   └── schemas.py               # Pydantic request/response schema definitions
│   │   ├── services/
│   │   │   ├── youtube_service.py       # YouTube transcript & metadata extraction
│   │   │   ├── rag_service.py           # Polishing, chunking, Qdrant indexing & LCEL RAG Q&A
│   │   │   ├── claim_service.py         # Groq-powered factual claim extraction
│   │   │   └── search_service.py        # Web evidence retrieval (SerpAPI/Google/Wikipedia)
│   │   └── main.py                      # FastAPI entrypoint with CORS & request logger middleware
├── frontend/
│   └── streamlit_app.py                 # Interactive Streamlit frontend UI
├── .env.example                         # Environment configuration template
├── .gitignore                           # Git ignore rules for secrets & build cache
├── pyproject.toml                       # Native uv project dependencies manifest
├── requirements.txt                     # Combined dependencies reference
└── README.md                            # Comprehensive project documentation
```

---

## ⚙️ REST API Endpoints Summary

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/api/v1/health` | `GET` | Health check monitoring status for Groq LLM, Qdrant, and Search APIs |
| `/api/v1/process` | `POST` | Fetches YouTube transcript, polishes with Groq, and indexes chunks into Qdrant |
| `/api/v1/qa` | `POST` | Performs conversational RAG query retrieval with transcript citations |
| `/api/v1/claims/extract` | `POST` | Extracts verifiable factual statements from video chunks |
| `/api/v1/claims/search` | `POST` | Searches web evidence and computes credibility fact-check verdict |

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.9+
- [uv](https://github.com/astral-sh/uv) (Fast Python package manager)
- Groq API Key ([Groq Console](https://console.groq.com/))
- (Optional) Local Qdrant Server running on `http://localhost:6333` (Automatic in-memory fallback included)

---

### 2. Installation using `uv`

Initialize the environment and sync dependencies using `uv`:

```bash
# Create virtual environment
uv venv .venv

# Install dependencies from pyproject.toml
uv pip install -r pyproject.toml
```

---

### 3. Environment Setup

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```

2. Configure your environment variables in `.env`:
   ```env
   GROQ_API_KEY=gsk_your_groq_api_key_here
   GROQ_MODEL=llama-3.3-70b-versatile
   QDRANT_URL=http://localhost:6333
   ```

#### 📋 Environment Variables Reference

| Variable | Required | Default Value | Description |
| :--- | :---: | :--- | :--- |
| `GROQ_API_KEY` | **Yes** | — | Groq Cloud API key for ultra-fast LLM inference |
| `GROQ_MODEL` | No | `llama-3.3-70b-versatile` | Groq LLM model name |
| `QDRANT_URL` | No | `http://localhost:6333` | Qdrant vector DB endpoint (in-memory fallback active if offline) |
| `QDRANT_COLLECTION_NAME` | No | `youtube-qa-bot` | Qdrant collection name for vector indexes |
| `SERPAPI_KEY` | No | — | SerpAPI key for Google Search fact checking |
| `GOOGLE_SEARCH_API_KEY` | No | — | Google Custom Search API key |
| `GOOGLE_SEARCH_ENGINE_ID` | No | — | Google Custom Search Engine ID (CX) |
| `LANGCHAIN_API_KEY` | No | — | LangSmith API key for LLM observability & tracing |
| `LANGCHAIN_PROJECT` | No | `youtube-qa-bot` | LangSmith project workspace name |
| `LANGCHAIN_TRACING_V2` | No | `false` | Enable/disable LangSmith tracing |
| `BACKEND_HOST` | No | `0.0.0.0` | FastAPI server host bind address |
| `BACKEND_PORT` | No | `8000` | FastAPI server port number |
| `FASTAPI_API_PREFIX` | No | `/api/v1` | Base API route prefix |
| `API_BASE_URL` | No | `http://localhost:8000/api/v1` | Streamlit backend connection URL |

---

### 4. Running the Application

#### Step 1: Start FastAPI Backend Server
```bash
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000
```
- Interactive OpenAPI Swagger Docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/api/v1/health`

#### Step 2: Start Streamlit Frontend
In a second terminal, launch the user interface:
```bash
.venv\Scripts\streamlit.exe run frontend/streamlit_app.py
```
- Interactive Web App: `http://localhost:8501`

