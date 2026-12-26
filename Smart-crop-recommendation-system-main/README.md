# 🌱 AgriAgent: Agentic RAG Crop Advisor

Answers farming questions from your documents with citations, and recommends crops with a Random Forest model.

```
question -> planner -> approval (external tools) -> researcher -> analyst -> reviewer -> answer
                                                                     ^---- one revision ----|
```

## Features
- Ingests PDF, DOCX, TXT and MD; cleaning and overlapping chunks
- Sentence-transformer embeddings, FAISS, BM25, rank fusion and cross-encoder reranking
- LangGraph workflow with planner, researcher, analyst and reviewer roles
- Structured output for tool selection; tools: crop model, Open-Meteo weather, web search
- Human approval before external tools; conversation memory in SQLite
- Llama through Ollama by default (local, no API key); Gemini optional
- FastAPI, Streamlit, Docker Compose, retrieval evaluation

## Run
```bash
docker compose up -d --build
docker compose exec ollama ollama pull llama3.1
# UI http://localhost:8501, API http://localhost:8000/docs
```
Without Docker (Python 3.12): install Ollama from https://ollama.com, then
```bash
ollama pull llama3.1
pip install -r requirements.txt
python -m src.models.train_model
uvicorn src.api.main:app            # terminal 1
streamlit run app/streamlit_app.py  # terminal 2
python -m eval.evaluate             # retrieval hit@3 and MRR
pytest
```
The first run downloads the embedding and reranker models.

To use Gemini instead, set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` (without Docker).

## Limitations
- The starter notes in `knowledge/crops.md` are AI-written and unreviewed. Upload authoritative documents for real use.
- The crop dataset is easy to separate; its accuracy says nothing about field results.
- The reviewer is another LLM call and can be wrong.
- Evaluation covers retrieval only (10 questions), not answer faithfulness.
- No authentication; run locally only.
