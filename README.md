# News Retrieval Agent

Retrieval-first Czech news search system over [`simecek/czech_news`](https://huggingface.co/datasets/simecek/czech_news) built with FastAPI, Haystack, Qdrant, sentence-transformers, LangChain, LangSmith, and a local LM Studio-served `qwen2.5-1.5b-instruct` agent.

Developer-facing architecture notes, pipeline diagrams, and implementation review live in [`README_DEV.md`](README_DEV.md). For a simpler walkthrough of what was implemented, see the solution presentation [`Czech_News_Agent.pdf`](Czech_News_Agent.pdf), which explains the delivered system in plain language. A quick manual smoke test can also be reviewed in the notebook [`output/jupyter-notebook/czech-news-retrieval-pipeline-walkthrough.ipynb`](output/jupyter-notebook/czech-news-retrieval-pipeline-walkthrough.ipynb).

The retrieval stack is now explicitly multi-path:

- in-memory BM25 lexical baseline
- dense retrieval over article and chunk collections in Qdrant
- sparse+dense hybrid retrieval with `opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1`
- document-first multi-hop retrieval with chunk reranking and parent diversification

The project follows the structure and constraints from `README_DEV.md` and the task PDF:

- retrieval baseline first
- transparent offline evaluation
- agent as a thin orchestration layer over retrieval tools
- LangSmith as observability and evaluation infrastructure

## What Is Implemented

- Dataset ingestion and canonical article normalization
- Article-level corpus and chunk-level corpus generation
- Qdrant indexing with payload indexes for metadata filters and keyword-oriented text matching
- BM25 lexical baseline over processed article/chunk corpora
- Haystack dense retrieval, sparse retrieval, hybrid retrieval, and cross-encoder reranking
- Document-first -> chunk-rerank multi-hop retrieval with parent caps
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

- Primary lexical baseline: BM25 over processed Haystack `Document`s
- Primary semantic path: dense Qdrant retrieval over articles
- Default hybrid path: dense + sparse Qdrant retrieval with multilingual sparse encoder
- Evidence path: chunk retrieval plus reranking
- Multi-hop path: article retrieval first, then chunk retrieval only inside selected parents
- Reranking: `SentenceTransformersSimilarityRanker`
- Metadata filtering: category, date, keyword payload indexes in Qdrant
- Parent diversification: chunk hits are capped per parent document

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

## How Retrieval Works

### 1. Corpus preparation

- Raw `simecek/czech_news` rows are normalized into canonical article records.
- Each article becomes:
  - one article document in `articles.parquet`
  - one or more chunk documents in `chunks.parquet`
- Important derived fields:
  - `doc_id`
  - `title`
  - `summary`
  - `body`
  - `full_text`
  - `search_text`
  - `date_ts`

### 2. Indexing

- Article and chunk corpora are indexed into separate Qdrant collections.
- Dense vectors come from `intfloat/multilingual-e5-small`.
- Sparse vectors come from `opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1`.
- Payload indexes are created for:
  - `category`
  - `category_unclean`
  - `keywords`
  - `date_ts`
  - `source_domain`
  - `search_text`

### 3. Retrieval modes

- `bm25`
  - in-memory lexical baseline over processed documents
  - best for short explicit keyword queries
- `dense`
  - dense embedding retrieval in Qdrant
  - reranked with `SentenceTransformersSimilarityRanker`
- `hybrid`
  - `QdrantHybridRetriever`
  - dense + sparse candidate fusion before reranking
- `chunk`
  - chunk-level retrieval with parent diversification
- `multi_hop`
  - retrieve top article candidates first
  - restrict chunk search to those parent docs only
  - rerank chunk evidence
  - cap chunks per parent
  - fuse article rank and chunk rank

### 4. Auto routing

`mode=auto` routes by query type:

- short lexical / quoted / explicit keyword queries -> `bm25`
- semantic queries -> `hybrid`
- metadata-heavy queries -> `hybrid` + filters
- compare / trend / multi-document queries -> `multi_hop`

### 5. Agent layer

- The agent does not retrieve directly.
- It only orchestrates retrieval tools:
  - `search_keyword`
  - `search_hybrid`
  - `search_with_filters`
  - `search_multi_hop`
  - `rerank_and_answer`
- This keeps the agent retrieval-first and observable in LangSmith.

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
QDRANT_RECREATE_COLLECTIONS=true uv run python scripts/index_corpus.py
```

Use `QDRANT_RECREATE_COLLECTIONS=true` on the first sparse/hybrid run and whenever you change the dense or sparse model. After a successful reindex, set it back to `false`.

### 6. Run Offline Eval

```bash
uv run python scripts/run_eval.py
uv run python scripts/run_track_benchmark.py --modes bm25,dense,hybrid,chunk,auto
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

The project generates a balanced offline benchmark with four tracks:

1. Track A: lexical / keyword retrieval
2. Track B: semantic / paraphrase retrieval
3. Track C: metadata-aware retrieval with filters
4. Track D: multi-hop retrieval with chunk-level evidence

Current benchmark size:

### Track Benchmark Summary

- Queries: 96
- Qrels: 434
- Track A queries: 24
- Track B queries: 24
- Track C queries: 24
- Track D queries: 24
- Article-level qrels: 217
- Chunk-level qrels: 217

Metrics computed:

- `Recall@10`
- `MRR`
- `nDCG@10`
- `FilterCompliance@10`
- `ChunkRecall@10`
- `SupportDocRecall@10`
- `AllSupportDocsFound@10`
- `success_rate`
- `tool_selection_accuracy`
- `avg_tool_calls`
- `latency_ms`
- `answer_has_sources`

Current retrieval benchmark snapshot from `data/eval/reports/retrieval_benchmark_20260314_152554.json`:

### Track Benchmark Results

#### bm25

| Track | Metrics |
| --- | --- |
| A | MRR=0.9132, Recall@10=0.5069, nDCG@10=0.6589 |
| B | MRR=0.8056, Recall@10=0.4444, nDCG@10=0.5968 |
| C | FilterCompliance@10=1.0000, MRR=0.9792, Recall@10=1.0000, nDCG@10=0.9783 |
| D | AllSupportDocsFound@10=0.3333, ChunkRecall@10=0.0000, MRR=0.4000, SupportDocRecall@10=0.5208 |
| overall | AllSupportDocsFound@10=0.3333, ChunkRecall@10=0.0000, FilterCompliance@10=1.0000, MRR=0.7745, Recall@10=0.6505, SupportDocRecall@10=0.5208, nDCG@10=0.7447 |

#### dense

| Track | Metrics |
| --- | --- |
| A | MRR=0.8274, Recall@10=0.4236, nDCG@10=0.5964 |
| B | MRR=0.7118, Recall@10=0.3472, nDCG@10=0.5077 |
| C | FilterCompliance@10=0.0000, MRR=0.0000, Recall@10=0.0000, nDCG@10=0.0000 |
| D | AllSupportDocsFound@10=0.0417, ChunkRecall@10=0.0000, MRR=0.1685, SupportDocRecall@10=0.1667 |
| overall | AllSupportDocsFound@10=0.0417, ChunkRecall@10=0.0000, FilterCompliance@10=0.0000, MRR=0.4269, Recall@10=0.2569, SupportDocRecall@10=0.1667, nDCG@10=0.3681 |

#### hybrid

| Track | Metrics |
| --- | --- |
| A | MRR=0.9125, Recall@10=0.4236, nDCG@10=0.6346 |
| B | MRR=0.8201, Recall@10=0.4861, nDCG@10=0.6062 |
| C | FilterCompliance@10=0.0000, MRR=0.0000, Recall@10=0.0000, nDCG@10=0.0000 |
| D | AllSupportDocsFound@10=0.1250, ChunkRecall@10=0.0000, MRR=0.2174, SupportDocRecall@10=0.2917 |
| overall | AllSupportDocsFound@10=0.1250, ChunkRecall@10=0.0000, FilterCompliance@10=0.0000, MRR=0.4875, Recall@10=0.3032, SupportDocRecall@10=0.2917, nDCG@10=0.4136 |

#### chunk

| Track | Metrics |
| --- | --- |
| A | MRR=0.8344, Recall@10=0.4097, nDCG@10=0.5948 |
| B | MRR=0.7049, Recall@10=0.3472, nDCG@10=0.5032 |
| C | FilterCompliance@10=0.0000, MRR=0.0000, Recall@10=0.0000, nDCG@10=0.0000 |
| D | AllSupportDocsFound@10=0.0417, ChunkRecall@10=0.0833, MRR=0.1344, SupportDocRecall@10=0.1458 |
| overall | AllSupportDocsFound@10=0.0417, ChunkRecall@10=0.0833, FilterCompliance@10=0.0000, MRR=0.4184, Recall@10=0.2523, SupportDocRecall@10=0.1458, nDCG@10=0.3660 |

#### auto

| Track | Metrics |
| --- | --- |
| A | MRR=0.9132, Recall@10=0.5069, nDCG@10=0.6589 |
| B | MRR=0.8201, Recall@10=0.4861, nDCG@10=0.6062 |
| C | FilterCompliance@10=0.0000, MRR=0.0000, Recall@10=0.0000, nDCG@10=0.0000 |
| D | AllSupportDocsFound@10=0.0000, ChunkRecall@10=0.0000, MRR=0.0000, SupportDocRecall@10=0.0000 |
| overall | AllSupportDocsFound@10=0.0000, ChunkRecall@10=0.0000, FilterCompliance@10=0.0000, MRR=0.4333, Recall@10=0.3310, SupportDocRecall@10=0.0000, nDCG@10=0.4217 |

Saved JSON report: `data/eval/reports/retrieval_benchmark_20260314_152554.json`  
Saved Markdown report: `data/eval/reports/retrieval_benchmark_20260314_152554.md`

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
- `uv run python scripts/prepare_dataset.py --limit 1000`
- `QDRANT_RECREATE_COLLECTIONS=true uv run python scripts/index_corpus.py`
- benchmark assets regenerated to `96` queries with balanced `24/24/24/24`

## What Still Requires Your Local Runtime

- Qdrant service for end-to-end indexing and search
- LM Studio local server with `qwen2.5-1.5b-instruct`
- Optional LangSmith credentials for traces and dataset export

## Limitations

- The generated eval set is synthetic and should still be extended with manually curated queries before claiming production-level quality.
- `bm25` is currently a strong lexical baseline; `dense/hybrid/auto` still need further work on filtered routing and chunk evidence quality.
- Track C and Track D results show that metadata-heavy and multi-hop retrieval are not solved yet.
- Agent eval is retrieval-centric; judge-based answer scoring in LangSmith is the next step, not hardcoded into the runtime.
- End-to-end retrieval quality still depends on the local hardware budget for sparse indexing and reranking.

## Docs Used

Implementation decisions were aligned with the latest official docs and primary sources for:

- [Hugging Face Datasets loading](https://huggingface.co/docs/datasets/en/loading)
- [Haystack embedders and rankers](https://docs.haystack.deepset.ai/docs/sentencetransformerstextembedder)
- [Haystack sparse embedders](https://docs.haystack.deepset.ai/docs/sentencetransformerssparsedocumentembedder)
- [Haystack Qdrant integration](https://docs.haystack.deepset.ai/docs/qdrantdocumentstore)
- [Qdrant payload filters and hybrid search concepts](https://qdrant.tech/documentation/concepts/filtering/)
- [OpenSearch multilingual sparse encoder model card](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1)
- [Sentence Transformers retrieve-rerank pattern](https://www.sbert.net/examples/applications/retrieve_rerank/README.html)
- [LangChain `create_agent`](https://docs.langchain.com/oss/python/langchain/agents)
- [LM Studio OpenAI-compatible local server](https://lmstudio.ai/docs/app/api/openai)
- [LangSmith observability docs](https://docs.langchain.com/langsmith/observability-quickstart)
- [LangSmith datasets and evaluation docs](https://docs.langchain.com/langsmith/evaluation)
