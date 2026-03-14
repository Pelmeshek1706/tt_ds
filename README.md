# News Retrieval Agent

Retrieval-first Czech news search system over [`simecek/czech_news`](https://huggingface.co/datasets/simecek/czech_news) built with FastAPI, Haystack, Qdrant, sentence-transformers, LangChain, LangSmith, and a local LM Studio-served `qwen2.5-1.5b-instruct` agent.

The project follows the structure and constraints from `README_DEV.md` and the task PDF:

- retrieval baseline first
- transparent offline evaluation
- agent as a thin orchestration layer over retrieval tools
- LangSmith as observability and evaluation infrastructure

## What Is Implemented

- Dataset ingestion and canonical article normalization
- Article-level corpus and chunk-level corpus generation
- Qdrant indexing with payload indexes for metadata filters and keyword-oriented text matching
- Haystack dense retrieval, optional sparse/hybrid retrieval, and cross-encoder reranking
- LangChain agent with controlled tools only
- LM Studio-compatible local model wiring via `ChatOpenAI(base_url=...)`
- Offline query/qrels generation and retrieval/agent evaluation scripts
- FastAPI endpoints for search and eval
- LangSmith tracing and dataset export hooks

## Why This Design

This implementation follows current best practice for small-to-medium local RAG/search systems:

- Use article retrieval as the primary baseline; add chunks only when evidence granularity matters.
- Keep retrieval logic deterministic and measurable in Haystack/Qdrant.
- Use retrieve-then-rerank instead of letting the agent improvise search.
- Make the agent choose tools, not re-implement retrieval.
- Keep LangSmith outside business logic and use it for traces, datasets, and evaluation workflows.

## Architecture

```mermaid
flowchart LR
    A["Hugging Face dataset"] --> B["Data prep\nload + clean + normalize"]
    B --> C["articles.parquet"]
    B --> D["chunks.parquet"]
    C --> E["Haystack indexing pipeline"]
    D --> E
    E --> F["Qdrant\narticles + chunks"]
    G["Search API"] --> H["Haystack retrieval pipelines"]
    H --> F
    H --> I["Cross-encoder reranker"]
    J["LangChain agent\nQwen via LM Studio"] --> K["Thin retrieval tools"]
    K --> H
    G --> L["LangSmith tracing"]
    J --> L
    M["Offline eval"] --> H
    M --> J
    M --> L
```

## Production Sketch

```mermaid
flowchart TB
    Client["Client / UI"] --> API["FastAPI service"]
    API --> Router["Retrieval router"]
    Router --> Dense["Dense pipeline"]
    Router --> Hybrid["Hybrid pipeline"]
    Router --> Chunk["Chunk pipeline"]
    Dense --> Qdrant["Qdrant cluster"]
    Hybrid --> Qdrant
    Chunk --> Qdrant
    Dense --> Reranker["Cross-encoder reranker"]
    Hybrid --> Reranker
    Chunk --> Reranker
    API --> Agent["LangChain agent"]
    Agent --> LMStudio["LM Studio local server\nqwen2.5-1.5b-instruct"]
    Agent --> Router
    API --> LangSmith["LangSmith"]
    Batch["Batch jobs\nprepare/index/eval"] --> Qdrant
    Batch --> LangSmith
    Batch --> Artifacts["Parquet + JSONL + reports"]
```

## Repository Layout

```text
configs/
data/
src/
  agent/
  api/
  common/
  data/
  eval/
  indexing/
  observability/
  retrieval/
scripts/
tests/
docker-compose.yml
```

## Key Technical Decisions

### Data

- Indexed fields: `headline`, `brief`, `content`, `keywords`, `category`, `category_unclean`, `date`, `url`
- Excluded leakage: `system_prompt`, `user_prompt`
- Derived fields: `doc_id`, `title`, `summary`, `body`, `full_text`, `search_text`

### Retrieval

- Primary baseline: article-level dense retrieval
- Optional extension: chunk retrieval
- Optional extension: sparse/hybrid retrieval if `SPARSE_MODEL` is configured
- Reranking: `SentenceTransformersSimilarityRanker`
- Metadata filtering: category, date, keyword payload indexes in Qdrant

### Agent

- Runtime: LangChain `create_agent`
- LLM: LM Studio OpenAI-compatible endpoint
- Final model: `qwen2.5-1.5b-instruct`
- Tool limits: enforced with middleware and recursion limits
- Tools:
  - `search_keyword`
  - `search_hybrid`
  - `search_with_filters`
  - `search_multi_hop`
  - `rerank_and_answer`

## Quickstart

### 1. Environment

```bash
cp .env.example .env
uv sync --extra dev
```

### 2. Start Qdrant

```bash
docker compose up -d qdrant
```

If you want a zero-infra smoke test, you can also set:

```bash
QDRANT_LOCATION=:memory:
```

### 3. Start LM Studio

Run LM Studio local server with:

- base URL: `http://localhost:1234/v1`
- model: `qwen2.5-1.5b-instruct`

### 4. Prepare Data

```bash
uv run python scripts/prepare_dataset.py
```

Artifacts:

- `data/processed/articles.parquet`
- `data/processed/chunks.parquet`
- `data/eval/queries.jsonl`
- `data/eval/qrels.jsonl`

### 5. Build the Index

```bash
uv run python scripts/index_corpus.py
```

### 6. Run Offline Eval

```bash
uv run python scripts/run_eval.py
uv run python scripts/run_track_benchmark.py
uv run python scripts/run_agent_eval.py
```

### 7. Start the API

```bash
uv run uvicorn src.api.app:app --reload
```

Endpoints:

- `POST /search`
- `POST /search/agent`
- `POST /eval/retrieval`
- `POST /eval/agent`
- `GET /health`

## Example Requests

### Search

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"Citibank OKD Ostrava","mode":"auto"}'
```

### Agent Search

```bash
curl -X POST http://127.0.0.1:8000/search/agent \
  -H "Content-Type: application/json" \
  -d '{"query":"Porovnej zpravy o Skode a Hyundai na ceskem trhu"}'
```

## Evaluation Methodology

The project generates an initial offline evaluation set with four tracks:

1. Keyword queries
2. Semantic/paraphrase queries
3. Metadata-aware queries
4. Multi-hop/agentic queries

Metrics currently computed:

- Recall@10
- MRR@10
- nDCG@10
- Precision@5
- Multi-hit recall@10
- FilterCompliance@10
- ChunkRecall@10
- SupportDocRecall@10
- AllSupportDocsFound@10
- Agent tool-selection accuracy
- Agent success rate
- Agent average tool calls
- Agent latency

## LangSmith

If LangSmith credentials are configured, the project can:

- trace retrieval and agent runs
- export eval datasets
- attach metadata and tags to runs
- support dataset-driven evaluation workflows

Main integration points:

- `src/observability/langsmith_setup.py`
- `src/observability/tracing.py`
- `src/eval/export_langsmith_dataset.py`

Expected environment variables:

- `LANGSMITH_TRACING=true`
- `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`
- `LANGSMITH_API_KEY=...`
- `LANGSMITH_WORKSPACE_ID=...`
- `LANGSMITH_PROJECT=...`
- `LANGSMITH_TAGS=local,haystack,qdrant`

## What Was Verified Locally

- `uv run ruff check .`
- `uv run pytest`
- `uv run python -c "from src.api.app import app"`
- `uv run python scripts/prepare_dataset.py --limit 50 --total-queries 20`

## What Still Requires Your Local Runtime

- Qdrant service for end-to-end indexing and search
- LM Studio local server with `qwen2.5-1.5b-instruct`
- Optional LangSmith credentials for traces and dataset export
- Optional sparse model if you want true hybrid retrieval enabled

## Limitations

- The generated eval set is synthetic and should be extended with manually curated queries before claiming production-level quality.
- Hybrid retrieval is optional because sparse model choice for Czech can vary and should be validated empirically.
- Agent eval is retrieval-centric; judge-based answer scoring in LangSmith is the next step, not hardcoded into the runtime.
- End-to-end retrieval quality depends on the embedding/reranker models you choose locally and their hardware budget.

## Docs Used

Implementation decisions were aligned with the latest official docs and primary sources for:

- [Hugging Face Datasets loading](https://huggingface.co/docs/datasets/en/loading)
- [Haystack embedders and rankers](https://docs.haystack.deepset.ai/docs/sentencetransformerstextembedder)
- [Haystack Qdrant integration](https://docs.haystack.deepset.ai/docs/qdrantdocumentstore)
- [Qdrant payload filters and hybrid search concepts](https://qdrant.tech/documentation/concepts/filtering/)
- [Sentence Transformers retrieve-rerank pattern](https://www.sbert.net/examples/applications/retrieve_rerank/README.html)
- [LangChain `create_agent`](https://docs.langchain.com/oss/python/langchain/agents)
- [LM Studio OpenAI-compatible local server](https://lmstudio.ai/docs/app/api/openai)
- [LangSmith observability docs](https://docs.langchain.com/langsmith/observability-quickstart)
- [LangSmith datasets and evaluation docs](https://docs.langchain.com/langsmith/evaluation)
