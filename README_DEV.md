# README_DEV

## Purpose

This document describes the current implementation of the retrieval-first Czech news search system from the perspective of a Technical Lead Machine Learning Engineer.

It answers four questions:

1. What the code does end to end.
2. How data preprocessing, chunking, indexing, and retrieval are implemented.
3. How benchmark tracks `A/B/C/D` are constructed and evaluated.
4. Which problems are already visible in the code and benchmark, and what the highest-ROI improvements are.

## Code Review Snapshot

### What is good

- The repository structure follows the intended split: `data`, `indexing`, `retrieval`, `agent`, `eval`, `observability`, `api`.
- Retrieval logic is kept outside the agent. The agent calls tools; it does not re-implement search.
- Offline evaluation exists and is not an afterthought.
- The project has both article-level and chunk-level corpora and uses separate Qdrant collections for them.
- There is a true lexical baseline (`BM25Index`) instead of only dense retrieval.

### What needed improvement

- The repository had no public function/class docstrings in core modules. The public pipeline entry points are now documented directly in code.
- `README_DEV.md` was missing from the repository, so implementation rationale lived only implicitly in the code and partially in `README.md`.
- The benchmark already shows visible gaps:
  - Track `C` is currently failing for dense/hybrid/chunk/auto in the latest snapshot.
  - Track `D` is still weak and evidence recall is low.
  - `hybrid` does not yet outperform `bm25` in the current setup.

## Current Design vs Original Brief

The implementation is aligned with the original brief, with three explicit changes:

- `LangSmith` is used instead of `Langfuse` because tracing requirements were changed during implementation.
- A lightweight in-memory BM25 baseline was added because the project needed a real lexical baseline before adding a separate lexical backend such as OpenSearch.
- Smaller default dense/rerank models are used to fit local Apple Silicon constraints:
  - dense: `intfloat/multilingual-e5-small`
  - sparse: `opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1`
  - reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`

## Module Map

| Concern | Main files | Responsibility |
| --- | --- | --- |
| Dataset loading | `src/data/load_dataset.py`, `src/data/clean_dataset.py` | Load HF dataset and normalize raw records |
| Chunking / document build | `src/data/build_chunks.py`, `src/data/build_documents.py` | Create chunk rows and Haystack `Document`s |
| Indexing | `src/indexing/embed_documents.py`, `src/indexing/build_qdrant_index.py` | Build dense/sparse indexing pipeline and Qdrant collections |
| Retrieval | `src/retrieval/query_router.py`, `src/retrieval/retrievers.py`, `src/retrieval/haystack_pipelines.py`, `src/retrieval/bm25_index.py` | Route queries, run lexical/dense/hybrid/chunk/multi-hop retrieval |
| Benchmarking | `src/eval/build_qrels.py`, `src/eval/track_benchmark.py`, `src/eval/run_retrieval_eval.py` | Generate tracks and compute ranking metrics |
| Agent | `src/agent/tools.py`, `src/agent/agent_factory.py` | Thin tool-using agent over retrieval |
| API | `src/api/routes_retrieval.py`, `src/api/routes_agent.py` | HTTP access to search and eval |

## Data Preparation and Indexing Pipeline

### Offline preprocessing steps

The data pipeline is deterministic and consists of these steps:

1. Load `simecek/czech_news` with `datasets`.
2. Remove leakage columns:
   - `system_prompt`
   - `user_prompt`
3. Normalize fields:
   - whitespace cleanup
   - keyword/author normalization to lists
   - date parsing to `date_dt`, ISO `date`, and integer `date_ts`
4. Build canonical article fields:
   - `doc_id`
   - `title`
   - `summary`
   - `body`
   - `full_text`
   - `search_text`
   - `source_domain`
5. Deduplicate by `doc_id`.
6. Build chunks with word-based sliding window:
   - `chunk_size_words=380`
   - `chunk_overlap_words=60`
7. Convert rows into Haystack `Document`s.
8. Embed and write both article and chunk collections to Qdrant.

### Key functions

| Stage | Key functions |
| --- | --- |
| Raw load | `load_source_dataset()`, `load_source_dataframe()` |
| Canonical cleanup | `clean_articles_frame()` |
| Chunking | `build_chunks_frame()` |
| Haystack conversion | `build_article_documents()`, `build_chunk_documents()` |
| Store setup | `build_payload_indexes()`, `create_document_store()` |
| Embedding and write | `build_indexing_pipeline()`, `index_documents()` |

### Diagram

Diagram source: [`docs/diagrams/01_data_ingestion_and_indexing.mmd`](docs/diagrams/01_data_ingestion_and_indexing.mmd)

```mermaid
flowchart TB
    A["Hugging Face dataset<br/>simecek/czech_news"] --> B["load_source_dataframe()<br/>src/data/load_dataset.py"]
    B --> C["clean_articles_frame()<br/>drop leakage columns<br/>normalize whitespace<br/>parse date<br/>build doc_id/summary/full_text"]
    C --> D["articles.parquet"]
    C --> E["build_chunks_frame()<br/>word-based sliding window<br/>chunk_size=380<br/>overlap=60"]
    E --> F["chunks.parquet"]

    D --> G["build_article_documents()<br/>Haystack Document(content=full_text, meta=article fields)"]
    F --> H["build_chunk_documents()<br/>Haystack Document(content=full_text, meta=chunk + parent fields)"]

    G --> I["build_indexing_pipeline()<br/>dense embedder (E5-small)"]
    H --> J["build_indexing_pipeline()<br/>dense + sparse embedder"]
    I --> K["DocumentWriter"]
    J --> K
    K --> L["Qdrant article collection<br/>dense vectors + sparse vectors + payload indexes"]
    K --> M["Qdrant chunk collection<br/>dense vectors + sparse vectors + payload indexes"]

    N["Payload indexes"] --> L
    N --> M
    N["doc_id, category, category_unclean,<br/>keywords, date_ts, source_domain, search_text"]
```

## Query-Time Preprocessing

Preprocessing is different per retrieval path.

### Shared preprocessing

- `SearchRequest` validators normalize:
  - `keywords`
  - `parent_doc_ids`
  - date strings into `date` objects
- `route_search_mode()` inspects:
  - explicit `query_type`
  - lexical length
  - quote usage
  - metadata filters
  - multi-hop hints

### BM25-specific preprocessing

- `lexical_normalize()` and `tokenize_for_bm25()` lowercase and tokenize text.
- BM25 scores `title` and `body` separately with different weights.
- Metadata filters are applied before scoring.

### Dense / hybrid preprocessing

- Dense query embeddings use the E5 query prefix: `query: `.
- Document embeddings use the passage prefix: `passage: `.
- Dense vectors are L2-normalized.
- Hybrid adds sparse query embeddings using the multilingual OpenSearch sparse encoder.

### Chunk / multi-hop preprocessing

- Chunk retrieval uses the chunk collection rather than the article collection.
- `limit_hits_per_parent()` and `limit_documents_per_parent()` reduce duplicate evidence from the same article.
- Multi-hop first retrieves parent articles, then searches chunk evidence within those parents only.

## Retrieval Architecture

### Retrieval modes

| Mode | Implementation | Query preprocessing | Ranking path | Best for |
| --- | --- | --- | --- | --- |
| `bm25` | `BM25Index.search()` | lexical tokenize | BM25 title/body weighting | short keyword queries |
| `dense` | `QdrantEmbeddingRetriever` | E5 query prefix | dense retrieve -> rerank | semantic single-hop |
| `hybrid` | `QdrantHybridRetriever` | dense + sparse encoders | hybrid retrieve -> rerank | mixed lexical-semantic |
| `chunk` | chunk collection | same as dense/hybrid | chunk retrieve -> rerank -> parent cap | evidence extraction |
| `multi_hop` | article-first + chunk rerank | query routing + parent restriction | article retrieve -> chunk retrieve -> rerank -> fuse | compare / aggregate queries |

### Routing policy

Current routing is implemented in `route_search_mode()`:

- `query_type=keyword` -> `bm25`
- `query_type=semantic` / `metadata_aware` -> `hybrid` if sparse is enabled, otherwise `dense`
- `query_type=multi_hop` -> `multi_hop`
- short lexical queries without filters -> `bm25`
- metadata-heavy queries -> `hybrid` / `dense`
- compare/summarize style queries -> `multi_hop`

### Search pipeline diagram

Diagram source: [`docs/diagrams/02_retrieval_routing_and_search.mmd`](docs/diagrams/02_retrieval_routing_and_search.mmd)

```mermaid
flowchart TB
    A["SearchRequest"] --> B["Pydantic validators<br/>normalize keywords<br/>normalize parent_doc_ids<br/>parse ISO dates"]
    B --> C["route_search_mode()<br/>query_type + lexical cues + filters + use_chunks"]

    C --> D["BM25"]
    C --> E["Dense"]
    C --> F["Hybrid"]
    C --> G["Chunk"]
    C --> H["Multi-hop"]

    D --> D1["tokenize_for_bm25()<br/>lexical_normalize()"]
    D1 --> D2["BM25Index.search()<br/>title/body weighting + metadata filters"]
    D2 --> Z["SearchResponse"]

    E --> E1["SentenceTransformersTextEmbedder<br/>prefix=query: + normalized vectors"]
    E1 --> E2["QdrantEmbeddingRetriever<br/>filters on category/date/keywords"]
    E2 --> E3["SentenceTransformersSimilarityRanker"]
    E3 --> Z

    F --> F1["Dense query embedding"]
    F --> F2["Sparse query embedding"]
    F1 --> F3["QdrantHybridRetriever"]
    F2 --> F3
    F3 --> F4["Cross-encoder reranker"]
    F4 --> Z

    G --> G1["Chunk collection retrieval"]
    G1 --> G2["Rerank"]
    G2 --> G3["limit_hits_per_parent()"]
    G3 --> Z

    H --> H1["Article stage<br/>bm25 / dense / hybrid"]
    H1 --> H2["Top-N parent docs"]
    H2 --> H3["Chunk stage restricted to parent_doc_ids"]
    H3 --> H4["limit_documents_per_parent()"]
    H4 --> H5["Chunk rerank"]
    H5 --> H6["Reciprocal-style fusion<br/>article rank + chunk rank"]
    H6 --> Z
```

## Agent-Assisted Search Example

The retrieval agent is intentionally thin: it inspects the query, chooses a retrieval tool, and then synthesizes the final answer from retrieved evidence. The screenshot-style trace below shows a live `agent.answer` run for the query `Citibank OKD pohledavky`.

In this run:

- the root run is `agent.answer`,
- the agent selects `search_keyword`,
- the retrieval subrun is `retrieval.search`,
- the final answer is built from cited retrieved documents rather than free-form generation.

Representative trace snapshot:

![Representative LangSmith trace for agent-assisted document search](docs/images/agent-trace.png)

## Track-by-Track Benchmark Design

The benchmark is generated in `build_eval_dataset()` and scored in `track_benchmark.py`.

### Track implementation

| Track | Goal | Query construction | Retrieval level | Expected tool | Main metrics |
| --- | --- | --- | --- | --- | --- |
| `A` | lexical retrieval | anchor terms from the article itself | article | `search_keyword` | `Recall@10`, `MRR`, `nDCG@10` |
| `B` | semantic/paraphrase retrieval | paraphrase-like semantic templates built from article anchors | article | `search_hybrid` | `Recall@10`, `MRR`, `nDCG@10` |
| `C` | metadata-aware retrieval | category + month window + anchor term | article | `search_with_filters` | `Recall@10`, `MRR`, `nDCG@10`, `FilterCompliance@10` |
| `D` | multi-hop evidence retrieval | shared lexical anchor across related articles | chunk when evidence exists | `search_multi_hop` | `SupportDocRecall@10`, `ChunkRecall@10`, `AllSupportDocsFound@10`, `MRR` |

### How each track is implemented

#### Track A

- Source rows are selected with stable lexical anchors.
- Gold documents are other articles found via `_find_related_doc_ids()` around the same lexical anchors.
- This track primarily tests whether the system can recover exact or near-exact lexical matches.

#### Track B

- Track B is intentionally no longer a direct copy of the original summary text.
- `_semantic_query()` builds semantic query templates from title/summary anchors so that BM25 is no longer trivially favored by raw text overlap.
- This track is the best proxy for real semantic retrieval without requiring generated paraphrases from an external LLM.

#### Track C

- Queries combine:
  - category,
  - a month window from `_month_window()`,
  - content anchors.
- Gold sets are constrained to the same category and date interval.
- This track should expose whether retrieval respects filters before or during ranking.

#### Track D

- `_build_track_d_candidates()` groups related articles via shared anchors.
- If chunk evidence exists, `_select_gold_chunks()` builds chunk-level labels.
- This is the hardest track because it tests not only recall, but evidence coverage across multiple supporting documents.

### Diagram

Diagram source: [`docs/diagrams/03_benchmark_tracks.mmd`](docs/diagrams/03_benchmark_tracks.mmd)

```mermaid
flowchart TB
    A["build_eval_dataset()"] --> B["Track A<br/>keyword retrieval"]
    A --> C["Track B<br/>semantic / paraphrase retrieval"]
    A --> D["Track C<br/>metadata-aware retrieval"]
    A --> E["Track D<br/>multi-hop / evidence retrieval"]

    B --> B1["Query source<br/>lexical anchor terms from article"]
    B --> B2["Level<br/>article"]
    B --> B3["Expected tool<br/>search_keyword"]
    B --> B4["Metrics<br/>Recall@10, MRR, nDCG@10"]

    C --> C1["Query source<br/>semantic templates from title/summary anchors"]
    C --> C2["Level<br/>article"]
    C --> C3["Expected tool<br/>search_hybrid"]
    C --> C4["Metrics<br/>Recall@10, MRR, nDCG@10"]

    D --> D1["Query source<br/>category + month window + anchor term"]
    D --> D2["Level<br/>article"]
    D --> D3["Expected tool<br/>search_with_filters"]
    D --> D4["Metrics<br/>Recall@10, MRR, nDCG@10, FilterCompliance@10"]

    E --> E1["Query source<br/>shared anchor across related docs"]
    E --> E2["Level<br/>chunk when gold evidence exists"]
    E --> E3["Expected tool<br/>search_multi_hop"]
    E --> E4["Metrics<br/>SupportDocRecall@10, ChunkRecall@10,<br/>AllSupportDocsFound@10, MRR"]
```

## Current Benchmark Reading

The latest balanced benchmark snapshot is:

- `96` queries total
- `434` qrels total
- `24/24/24/24` queries across tracks `A/B/C/D`
- `217` article-level qrels
- `217` chunk-level qrels

The most important current signals are:

- `bm25` is the strongest baseline overall.
- `dense` and `hybrid` are currently underperforming on this corpus and benchmark.
- `Track C` is currently broken for dense/hybrid/chunk/auto in the latest snapshot.
- `Track D` still has weak evidence recall even when the lexical baseline recovers some support documents.

## Known Problems

### 1. Docstring coverage is still incomplete

The public core pipeline entry points are now documented, but helper utilities and a part of the evaluation/agent layer still rely mostly on naming rather than explicit API docstrings.

**Impact**

- Slower onboarding
- Harder architecture review
- More fragile handoffs between data, retrieval, and agent workstreams

### 2. Track C currently fails outside BM25

Latest benchmark shows `FilterCompliance@10 = 0` and zero ranking metrics for dense/hybrid/chunk/auto on Track `C`.

**Likely causes**

- metadata-aware routing is not strong enough,
- filter application and retrieval candidate generation are too brittle,
- category/date matching may be too strict for the dense/hybrid candidate stage.

**Impact**

- metadata-aware retrieval is not production-ready,
- `auto` mode is not reliable for constrained enterprise-style queries.

### 3. Track D evidence retrieval is still weak

Current chunk-level evidence recall is low. The multi-hop path is architecturally correct, but still under-tuned.

**Likely causes**

- chunk retrieval under parent restrictions is brittle,
- candidate depth is still insufficient for evidence-heavy queries,
- parent filtering and payload indexing need one more pass,
- dense/hybrid chunk retrieval is weaker than lexical retrieval in some cases.

**Impact**

- compare/summarize queries may return partial evidence,
- the agent may have too little evidence for synthesis.

### 4. Hybrid is not yet beating BM25

This is not inherently wrong, but it means the current sparse+dense configuration is not yet tuned enough to justify itself as the default best path.

**Likely causes**

- current dense model is a smaller operational compromise,
- sparse+dense fusion depth is conservative,
- reranker is memory-friendly rather than quality-maximal.

## Improvement Roadmap

### Priority 1 — Fix metadata-aware retrieval

**What to do**

- Build a dedicated metadata-aware retrieval branch instead of treating Track `C` as a generic semantic query.
- Validate filter semantics end to end for:
  - `category`
  - `category_unclean`
  - `date_ts`
- Run filtered candidate retrieval first, then rerank only the filtered candidate pool.

**Expected result**

- High gain on Track `C`
- Better `auto` performance
- Higher `FilterCompliance@10`

### Priority 2 — Stabilize multi-hop chunk retrieval

**What to do**

- Audit chunk parent filtering in the chunk collection.
- Ensure the parent filter field is indexed and consistently referenced.
- Add a fallback lexical chunk stage when filtered dense/hybrid chunk retrieval returns no candidates.
- Increase chunk candidate depth for Track `D`.

**Expected result**

- High gain on `SupportDocRecall@10`
- High gain on `AllSupportDocsFound@10`
- Medium gain on agent evidence quality

### Priority 3 — Improve reranking quality

**What to do**

- On stronger hardware, move back to a higher-quality multilingual reranker such as `BAAI/bge-reranker-v2-m3`.
- Increase rerank depth:
  - articles: `50-100`
  - chunks: `100+`

**Expected result**

- Small-to-medium gain on Track `A`
- Medium gain on Track `B`
- Medium gain on Track `D`

### Priority 4 — Tune hybrid fusion

**What to do**

- Increase candidate depth before reranking.
- Compare the current sparse encoder with stronger multilingual sparse or multi-representation alternatives.
- Only introduce a separate lexical backend if the operational complexity is justified.

**Expected result**

- Medium gain on `B`
- Medium gain on `C`
- Better overall robustness than dense-only

### Priority 5 — Raise code-level maintainability

**What to do**

- Extend docstrings to remaining public helpers.
- Add `mypy` or `pyright` to catch type drift between eval JSONL payloads and Pydantic models.
- Add one architecture smoke test per retrieval mode.

**Expected result**

- Lower maintenance risk
- Easier handoff between retrieval, evaluation, and API work

## Sources and Technical References

- [Hugging Face Datasets documentation](https://huggingface.co/docs/datasets/en/loading)
- [Haystack documentation](https://docs.haystack.deepset.ai/docs/intro)
- [Haystack Qdrant integration docs](https://docs.haystack.deepset.ai/docs/qdrantdocumentstore)
- [Qdrant filtering concepts](https://qdrant.tech/documentation/concepts/filtering/)
- [Qdrant search concepts](https://qdrant.tech/documentation/concepts/search/)
- [Sentence Transformers retrieve-rerank guide](https://www.sbert.net/examples/applications/retrieve_rerank/README.html)
- [LM Studio OpenAI-compatible API](https://lmstudio.ai/docs/app/api/openai)
- [LangSmith observability quickstart](https://docs.langchain.com/langsmith/observability-quickstart)

## Recommended Reading Order

1. `src/data/*`
2. `src/indexing/*`
3. `src/retrieval/query_router.py`
4. `src/retrieval/retrievers.py`
5. `src/eval/build_qrels.py`
6. `src/eval/track_benchmark.py`
7. `src/agent/*`
