# Healthcare Hybrid RAG System

A production-ready Hybrid RAG system that combines semantic search over medical research papers with Text-to-SQL queries over bio-bank data, orchestrated by an intelligent routing agent to generate personalized health plans.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         FastAPI Server                          │
└─────────────────────────────────┬───────────────────────────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │      Query Router         │
                    │  (Intent Classification)  │
                    └─────────────┬─────────────┘
                                  │
              ┌───────────────────┼───────────────────┐
              │                   │                   │
    ┌─────────▼─────────┐         │         ┌────────▼────────┐
    │   Paper RAG       │         │         │   Biobank RAG   │
    │ (Hybrid Search)   │         │         │  (Text-to-SQL)  │
    └─────────┬─────────┘         │         └────────┬────────┘
              │                   │                   │
    ┌─────────▼─────────┐         │         ┌────────▼────────┐
    │  ChromaDB         │         │         │    DuckDB       │
    │  (Vector Store)   │         │         │  (SQL Engine)   │
    └───────────────────┘         │         └─────────────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │   Health Plan Synthesizer │
                    │    (with Guardrails)      │
                    └───────────────────────────┘
```

## Features

- **Parent-Document Retrieval**: Small chunks for precise search, full sections for context
- **Hybrid Search**: Combines BM25 (keyword) + Dense (semantic) retrieval
- **Cross-Encoder Reranking**: High-accuracy result ranking
- **Text-to-SQL**: Natural language queries over structured biobank data
- **Citation Enforcement**: Every claim backed by verifiable sources
- **Privacy Filtering**: PII anonymization before LLM processing
- **Confidence Scoring**: Explicit uncertainty when evidence is lacking

## Quick Start

### Prerequisites

- Python 3.10+
- OpenAI API key

### Installation

```bash
# Clone and setup
cd healthplan-rag
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Configure environment
cp env.example .env
# Edit .env with your OpenAI API key
```

### Running the API

```bash
# Development
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# Production (with Docker)
docker-compose up -d
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/ingest/papers` | POST | Ingest PDF papers |
| `/ingest/biobank` | POST | Ingest biobank CSV |
| `/query` | POST | Direct RAG query |
| `/generate-plan` | POST | Generate health plan |

## Usage Example

```python
import httpx

# Generate a health plan
response = httpx.post(
    "http://localhost:8000/generate-plan",
    json={
        "patient_id": "P001",
        "query": "Based on my elevated BP and low Vitamin D, what lifestyle changes should I consider?",
    }
)

plan = response.json()
print(plan["health_plan"])
print(plan["citations"])
```

## Project Structure

```
healthplan-rag/
├── src/
│   ├── config.py           # Settings management
│   ├── ingestion/          # PDF parsing & chunking
│   ├── retrieval/          # RAG pipelines
│   ├── agents/             # Query routing & synthesis
│   ├── database/           # Storage abstractions
│   ├── guardrails/         # Safety mechanisms
│   └── api/                # FastAPI application
├── tests/                  # Test suite
├── data/                   # Data storage
├── scripts/                # Utility scripts
└── docker-compose.yml      # Production setup
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Framework | LlamaIndex |
| LLM | OpenAI GPT-4o |
| Vector DB | ChromaDB |
| SQL DB | DuckDB |
| API | FastAPI |
| Reranker | BGE-Reranker-v2-m3 |

## License

MIT

