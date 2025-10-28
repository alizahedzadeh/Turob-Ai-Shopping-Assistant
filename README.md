# Turob-Ai-Shopping-Assistant

An AI-powered shopping assistant built in Python that helps users search for products, compare options, and get natural‑language recommendations. The project is primarily Python with a Docker setup for easy deployment.

## Features

- Natural-language product search and Q&A
- Context-aware chat that remembers session history
- Product comparison and summarization
- Pluggable connectors for different stores/catalogs (e.g., REST/GraphQL/CSV)
- Optional vector search for semantic retrieval (RAG)
- Dockerized runtime for consistent deployments

## Architecture (at a glance)

- Python application (API server and CLI)
- Optional LLM provider (OpenAI) via an API key
- Optional vector database or embeddings index
- Connectors layer for product data (files, APIs, databases)

```
[Client] ⇄ [API Server (Python)] ⇄ [LLM Provider]
                           ├─ [Connectors: Store APIs/DB/files]
                           └─ [Vector Store / Cache] (optional)
```

## Quickstart

### Prerequisites

- Python 3.10+ recommended
- Docker (optional, for containerized runs)
- An LLM API key if your setup uses one (e.g., OPENAI_API_KEY)

### Clone

```bash
git clone https://github.com/alizahedzadeh/Turob-Ai-Shopping-Assistant.git
cd Turob-Ai-Shopping-Assistant
```

### Local setup (Python)

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows (PowerShell)
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt

# Copy and edit environment variables
cp .env.example .env  # If provided; otherwise create .env

# Run the app (choose the command that matches your entry point)
# Example if using FastAPI/Starlette:
# uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
# Example if using a plain Python entry:
# python -m app
```

### Run with Docker

```bash
# Build
docker build -t turob-ai .

# Run (adjust port and env file as needed)
docker run --env-file .env -p 8000:8000 turob-ai
```
