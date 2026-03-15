# Track Benchmark Summary

- Queries: 96
- Qrels: 434
- Track A queries: 24
- Track B queries: 24
- Track C queries: 24
- Track D queries: 24
- Article-level qrels: 217
- Chunk-level qrels: 217

# Track Benchmark Results

## bm25

| Track | Metrics |
| --- | --- |
| A | MRR=0.9132, Recall@10=0.5069, nDCG@10=0.6589 |
| B | MRR=0.8056, Recall@10=0.4444, nDCG@10=0.5968 |
| C | FilterCompliance@10=1.0000, MRR=0.9792, Recall@10=1.0000, nDCG@10=0.9783 |
| D | AllSupportDocsFound@10=0.3333, ChunkRecall@10=0.0000, MRR=0.4000, SupportDocRecall@10=0.5208 |
| overall | AllSupportDocsFound@10=0.3333, ChunkRecall@10=0.0000, FilterCompliance@10=1.0000, MRR=0.7745, Recall@10=0.6505, SupportDocRecall@10=0.5208, nDCG@10=0.7447 |

## hybrid

| Track | Metrics |
| --- | --- |
| A | MRR=0.9125, Recall@10=0.4236, nDCG@10=0.6346 |
| B | MRR=0.8201, Recall@10=0.4861, nDCG@10=0.6062 |
| C | FilterCompliance@10=0.0000, MRR=0.0000, Recall@10=0.0000, nDCG@10=0.0000 |
| D | AllSupportDocsFound@10=0.1250, ChunkRecall@10=0.0000, MRR=0.2174, SupportDocRecall@10=0.2917 |
| overall | AllSupportDocsFound@10=0.1250, ChunkRecall@10=0.0000, FilterCompliance@10=0.0000, MRR=0.4875, Recall@10=0.3032, SupportDocRecall@10=0.2917, nDCG@10=0.4136 |
