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

- Public entry points are now documented, but helper-layer docstring coverage is still incomplete.
- The benchmark is now balanced and materially more informative, but it still exposes a clear gap between article-level retrieval quality and multi-hop evidence retrieval quality.
- `bm25` remains the strongest overall baseline, which means dense/hybrid retrieval is functional but not yet fully tuned for this corpus.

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

The latest balanced benchmark snapshot comes from:

- `data/eval/reports/retrieval_benchmark_20260315_134655.json`
- `data/eval/reports/retrieval_benchmark_20260315_134655.md`

Benchmark summary:

- `96` queries total
- `434` qrels total
- `24/24/24/24` queries across tracks `A/B/C/D`
- `217` article-level qrels
- `217` chunk-level qrels

### Latest results

#### `bm25`

| Track | Metrics |
| --- | --- |
| A | `MRR=0.9132`, `Recall@10=0.5069`, `nDCG@10=0.6589` |
| B | `MRR=0.8056`, `Recall@10=0.4444`, `nDCG@10=0.5968` |
| C | `FilterCompliance@10=1.0000`, `MRR=0.9792`, `Recall@10=1.0000`, `nDCG@10=0.9783` |
| D | `AllSupportDocsFound@10=0.3333`, `ChunkRecall@10=0.0000`, `MRR=0.4000`, `SupportDocRecall@10=0.5208` |
| overall | `AllSupportDocsFound@10=0.3333`, `ChunkRecall@10=0.0000`, `FilterCompliance@10=1.0000`, `MRR=0.7745`, `Recall@10=0.6505`, `SupportDocRecall@10=0.5208`, `nDCG@10=0.7447` |

#### `dense`

| Track | Metrics |
| --- | --- |
| A | `MRR=0.8274`, `Recall@10=0.4236`, `nDCG@10=0.5964` |
| B | `MRR=0.7118`, `Recall@10=0.3472`, `nDCG@10=0.5077` |
| C | `FilterCompliance@10=1.0000`, `MRR=0.9146`, `Recall@10=1.0000`, `nDCG@10=0.9273` |
| D | `AllSupportDocsFound@10=0.0417`, `ChunkRecall@10=0.0000`, `MRR=0.1685`, `SupportDocRecall@10=0.1667` |
| overall | `AllSupportDocsFound@10=0.0417`, `ChunkRecall@10=0.0000`, `FilterCompliance@10=1.0000`, `MRR=0.6556`, `Recall@10=0.5903`, `SupportDocRecall@10=0.1667`, `nDCG@10=0.6772` |

#### `hybrid`

| Track | Metrics |
| --- | --- |
| A | `MRR=0.9125`, `Recall@10=0.4236`, `nDCG@10=0.6346` |
| B | `MRR=0.8201`, `Recall@10=0.4861`, `nDCG@10=0.6062` |
| C | `FilterCompliance@10=1.0000`, `MRR=0.9146`, `Recall@10=1.0000`, `nDCG@10=0.9273` |
| D | `AllSupportDocsFound@10=0.1250`, `ChunkRecall@10=0.0000`, `MRR=0.2174`, `SupportDocRecall@10=0.2917` |
| overall | `AllSupportDocsFound@10=0.1250`, `ChunkRecall@10=0.0000`, `FilterCompliance@10=1.0000`, `MRR=0.7162`, `Recall@10=0.6366`, `SupportDocRecall@10=0.2917`, `nDCG@10=0.7227` |

#### `chunk`

| Track | Metrics |
| --- | --- |
| A | `MRR=0.8344`, `Recall@10=0.4097`, `nDCG@10=0.5948` |
| B | `MRR=0.7049`, `Recall@10=0.3472`, `nDCG@10=0.5032` |
| C | `FilterCompliance@10=1.0000`, `MRR=0.9688`, `Recall@10=0.9792`, `nDCG@10=0.9551` |
| D | `AllSupportDocsFound@10=0.0417`, `ChunkRecall@10=0.0833`, `MRR=0.1344`, `SupportDocRecall@10=0.1458` |
| overall | `AllSupportDocsFound@10=0.0417`, `ChunkRecall@10=0.0833`, `FilterCompliance@10=1.0000`, `MRR=0.6606`, `Recall@10=0.5787`, `SupportDocRecall@10=0.1458`, `nDCG@10=0.6844` |

#### `auto`

| Track | Metrics |
| --- | --- |
| A | `MRR=0.9132`, `Recall@10=0.5069`, `nDCG@10=0.6589` |
| B | `MRR=0.8201`, `Recall@10=0.4861`, `nDCG@10=0.6062` |
| C | `FilterCompliance@10=1.0000`, `MRR=0.9146`, `Recall@10=1.0000`, `nDCG@10=0.9273` |
| D | `AllSupportDocsFound@10=0.2083`, `ChunkRecall@10=0.2708`, `MRR=0.2410`, `SupportDocRecall@10=0.3333` |
| overall | `AllSupportDocsFound@10=0.2083`, `ChunkRecall@10=0.2708`, `FilterCompliance@10=1.0000`, `MRR=0.7222`, `Recall@10=0.6644`, `SupportDocRecall@10=0.3333`, `nDCG@10=0.7308` |

### Interpretation

- `bm25` remains the strongest overall baseline and still dominates lexical, metadata-aware, and article-level retrieval quality.
- `Track C` is no longer broken. The metadata-aware Qdrant path is now functional: all modes achieve `FilterCompliance@10=1.0`, and dense/hybrid now retrieve filtered candidates correctly.
- `hybrid` is now meaningfully useful on `B`: it is the best explicit mode for semantic/paraphrase retrieval and slightly improves the overall score over dense-only retrieval.
- `auto` is now the best practical serving mode because it combines strong `A/B/C` behavior with the best current `D` performance.
- `Track D` remains the primary quality bottleneck. Even after the metadata fix, evidence coverage is still materially below article-level retrieval quality.

## Known Problems

### 1. Track D remains the weakest part of the system

The hardest remaining problem is multi-hop evidence retrieval. `auto` is clearly better than explicit `dense`, `hybrid`, or `chunk`, but evidence coverage is still low compared with article-level retrieval:

- `auto`: `ChunkRecall@10=0.2708`, `SupportDocRecall@10=0.3333`
- `hybrid`: `ChunkRecall@10=0.0000`, `SupportDocRecall@10=0.2917`
- `chunk`: `ChunkRecall@10=0.0833`, `SupportDocRecall@10=0.1458`

**Why this matters**

- multi-document compare/explain questions still receive incomplete evidence,
- the agent has a thinner evidence base than the benchmark suggests at article level,
- document retrieval quality is already decent, but evidence extraction quality is lagging behind.

### 2. BM25 is still the strongest overall retriever

This is not a bug, but it is a signal that dense/sparse fusion and reranking are not yet fully exploiting their theoretical advantage.

**Evidence**

- `bm25 overall MRR=0.7745`
- `hybrid overall MRR=0.7162`
- `auto overall MRR=0.7222`

**Why this matters**

- the lexical baseline is excellent, but the retrieval stack is intended to support harder semantic and multi-hop tasks,
- if hybrid does not consistently beat BM25, the system is leaving recall and ranking gains on the table for semantically phrased queries.

### 3. Hybrid is better than dense, but still not tuned aggressively enough

Hybrid is now clearly useful, especially on Track `B`, but it is still a conservative configuration:

- the dense encoder is a smaller local model,
- sparse+dense fusion depth is still moderate,
- reranking depth is intentionally capped for local hardware,
- the reranker is a memory-friendly compromise rather than a quality-maximal multilingual cross-encoder.

### 4. Docstring coverage is better, but not complete

The public pipeline entry points are documented, but helper utilities and part of the evaluation/agent layer still depend more on naming conventions than on explicit API-level documentation.

## Improvement Roadmap

### Priority 1 — Strengthen Track D with document-first evidence retrieval

**What to do**

- Keep the current article-first stage, but make the chunk stage stricter and richer:
  - retrieve parent articles first,
  - run chunk retrieval only inside those parents,
  - rerank chunks with a larger candidate pool,
  - cap the number of chunks per parent,
  - add a lexical fallback when filtered dense/hybrid chunk retrieval returns too few candidates.

**Expected result**

- High gain on `ChunkRecall@10`
- High gain on `SupportDocRecall@10`
- High gain on `AllSupportDocsFound@10`
- Better agent answer grounding on compare/explain queries

### Priority 2 — Add parent-aware diversification and grouping for chunk retrieval

**What to do**

- Enforce stronger diversity in chunk ranking so one parent article cannot dominate the top evidence list.
- Prefer grouped or capped evidence per `parent_doc_id`.
- Tune candidate depth separately for article and chunk stages instead of sharing one generic rerank depth.

**Expected result**

- Medium-to-high gain on `D`
- More stable evidence sets for the agent
- Less duplication in retrieved chunk lists

### Priority 3 — Increase reranking strength

**What to do**

- On stronger hardware, move to a stronger multilingual reranker such as `BAAI/bge-reranker-v2-m3`.
- Increase rerank depth asymmetrically:
  - articles: `50-100`
  - chunks: `100+`
- Keep the current lightweight reranker as the local-development default if Apple Silicon memory remains the constraint.

**Expected result**

- Small-to-medium gain on Track `A`
- Medium gain on Track `B`
- Medium gain on Track `D`

### Priority 4 — Tune hybrid retrieval and sparse fusion

**What to do**

- Increase candidate depth before reranking.
- Compare the current sparse encoder with stronger multilingual sparse or multi-representation alternatives.
- Test whether the sparse model should remain `opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1` or move to a stronger but heavier alternative.
- Keep the separate lexical backend optional; current BM25 is already a strong baseline.

**Expected result**

- Medium gain on `B`
- Small-to-medium gain on `A`
- Better robustness for semantically phrased queries without losing lexical precision

### Priority 5 — Improve routing policy

**What to do**

- Continue using `auto` as the default serving path, but make routing more explicit:
  - short lexical query -> `bm25`
  - semantic/paraphrase query -> `hybrid`
  - metadata-heavy query -> filtered `hybrid`
  - compare/aggregation query -> `multi_hop`
- Add regression tests that verify expected routing behavior per track.

**Expected result**

- Better consistency between benchmark design and runtime behavior
- Small but reliable overall gain without changing the full architecture

### Priority 6 — Finish documentation and engineering guardrails

**What to do**

- Extend docstrings to remaining public helpers.
- Add `mypy` or `pyright` to catch schema/type drift between JSONL benchmark payloads and runtime models.
- Add one smoke test per retrieval mode and one end-to-end benchmark sanity check.

**Expected result**

- Lower maintenance risk
- Easier review and onboarding
- Faster iteration on retrieval changes without silent regressions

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
