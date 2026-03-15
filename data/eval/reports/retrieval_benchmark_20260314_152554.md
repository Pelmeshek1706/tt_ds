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

## dense

| Track | Metrics |
| --- | --- |
| A | MRR=0.8274, Recall@10=0.4236, nDCG@10=0.5964 |
| B | MRR=0.7118, Recall@10=0.3472, nDCG@10=0.5077 |
| C | FilterCompliance@10=0.0000, MRR=0.0000, Recall@10=0.0000, nDCG@10=0.0000 |
| D | AllSupportDocsFound@10=0.0417, ChunkRecall@10=0.0000, MRR=0.1685, SupportDocRecall@10=0.1667 |
| overall | AllSupportDocsFound@10=0.0417, ChunkRecall@10=0.0000, FilterCompliance@10=0.0000, MRR=0.4269, Recall@10=0.2569, SupportDocRecall@10=0.1667, nDCG@10=0.3681 |

## hybrid

| Track | Metrics |
| --- | --- |
| A | MRR=0.9125, Recall@10=0.4236, nDCG@10=0.6346 |
| B | MRR=0.8201, Recall@10=0.4861, nDCG@10=0.6062 |
| C | FilterCompliance@10=0.0000, MRR=0.0000, Recall@10=0.0000, nDCG@10=0.0000 |
| D | AllSupportDocsFound@10=0.1250, ChunkRecall@10=0.0000, MRR=0.2174, SupportDocRecall@10=0.2917 |
| overall | AllSupportDocsFound@10=0.1250, ChunkRecall@10=0.0000, FilterCompliance@10=0.0000, MRR=0.4875, Recall@10=0.3032, SupportDocRecall@10=0.2917, nDCG@10=0.4136 |

## chunk

| Track | Metrics |
| --- | --- |
| A | MRR=0.8344, Recall@10=0.4097, nDCG@10=0.5948 |
| B | MRR=0.7049, Recall@10=0.3472, nDCG@10=0.5032 |
| C | FilterCompliance@10=0.0000, MRR=0.0000, Recall@10=0.0000, nDCG@10=0.0000 |
| D | AllSupportDocsFound@10=0.0417, ChunkRecall@10=0.0833, MRR=0.1344, SupportDocRecall@10=0.1458 |
| overall | AllSupportDocsFound@10=0.0417, ChunkRecall@10=0.0833, FilterCompliance@10=0.0000, MRR=0.4184, Recall@10=0.2523, SupportDocRecall@10=0.1458, nDCG@10=0.3660 |

## auto

| Track | Metrics |
| --- | --- |
| A | MRR=0.9132, Recall@10=0.5069, nDCG@10=0.6589 |
| B | MRR=0.8201, Recall@10=0.4861, nDCG@10=0.6062 |
| C | FilterCompliance@10=0.0000, MRR=0.0000, Recall@10=0.0000, nDCG@10=0.0000 |
| D | AllSupportDocsFound@10=0.0000, ChunkRecall@10=0.0000, MRR=0.0000, SupportDocRecall@10=0.0000 |
| overall | AllSupportDocsFound@10=0.0000, ChunkRecall@10=0.0000, FilterCompliance@10=0.0000, MRR=0.4333, Recall@10=0.3310, SupportDocRecall@10=0.0000, nDCG@10=0.4217 |
