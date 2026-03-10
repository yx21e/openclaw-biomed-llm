# openclaw-biomed-llm

Production-style baseline for biomedical information extraction using an LLM, FastAPI serving, a Gradio demo UI, and a RAG-ready retrieval structure.

## Project Overview

`openclaw-biomed-llm` extracts structured gene-disease relationships from biomedical text.

Example input:

```text
APOE4 is strongly associated with Alzheimer's disease risk.
```

Example output:

```json
{
  "gene": "APOE4",
  "disease": "Alzheimer's disease",
  "relation": "risk association"
}
```

## Architecture

1. `api/app.py`
   - FastAPI service exposing `POST /extract`
   - Uses a transformer-based extraction module
2. `ui/demo.py`
   - Gradio frontend that calls the same extraction logic
3. `rag/vector_store.py` and `rag/retrieval.py`
   - RAG-ready placeholders for indexing and context retrieval
4. `training/finetune_llama3.py`
   - Minimal fine-tuning scaffold for extending model quality
5. `docker/Dockerfile`
   - Containerized FastAPI deployment

## Tech Stack

- Python 3.10+
- Hugging Face Transformers (Llama/HF-compatible inference)
- FastAPI + Uvicorn
- Gradio
- Docker

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start API:

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

4. (Optional) Start Gradio demo:

```bash
python ui/demo.py
```

The demo defaults to local model inference. If you want the UI to call the API, set:

```bash
set EXTRACT_API_URL=http://127.0.0.1:8000/extract
```

## Example API Call

```bash
curl -X POST "http://127.0.0.1:8000/extract" \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"APOE4 is strongly associated with Alzheimer's disease risk.\"}"
```

## Docker

Build:

```bash
docker build -t openclaw-biomed-llm -f docker/Dockerfile .
```

Run:

```bash
docker run --rm -p 8000:8000 openclaw-biomed-llm
```

## Notes for Portfolio Use

- Clear separation between serving (`api`), UI (`ui`), training scaffold (`training`), and retrieval (`rag`)
- Typed Python code with error-handled fallback extraction
- Easy path to production upgrades: model registry, vector DB integration, observability, CI/CD

