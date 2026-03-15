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
| C | FilterCompliance@10=1.0000, MRR=0.9146, Recall@10=1.0000, nDCG@10=0.9273 |
| D | AllSupportDocsFound@10=0.0417, ChunkRecall@10=0.0000, MRR=0.1685, SupportDocRecall@10=0.1667 |
| overall | AllSupportDocsFound@10=0.0417, ChunkRecall@10=0.0000, FilterCompliance@10=1.0000, MRR=0.6556, Recall@10=0.5903, SupportDocRecall@10=0.1667, nDCG@10=0.6772 |

## hybrid

| Track | Metrics |
| --- | --- |
| A | MRR=0.9125, Recall@10=0.4236, nDCG@10=0.6346 |
| B | MRR=0.8201, Recall@10=0.4861, nDCG@10=0.6062 |
| C | FilterCompliance@10=1.0000, MRR=0.9146, Recall@10=1.0000, nDCG@10=0.9273 |
| D | AllSupportDocsFound@10=0.1250, ChunkRecall@10=0.0000, MRR=0.2174, SupportDocRecall@10=0.2917 |
| overall | AllSupportDocsFound@10=0.1250, ChunkRecall@10=0.0000, FilterCompliance@10=1.0000, MRR=0.7162, Recall@10=0.6366, SupportDocRecall@10=0.2917, nDCG@10=0.7227 |

## chunk

| Track | Metrics |
| --- | --- |
| A | MRR=0.8344, Recall@10=0.4097, nDCG@10=0.5948 |
| B | MRR=0.7049, Recall@10=0.3472, nDCG@10=0.5032 |
| C | FilterCompliance@10=1.0000, MRR=0.9688, Recall@10=0.9792, nDCG@10=0.9551 |
| D | AllSupportDocsFound@10=0.0417, ChunkRecall@10=0.0833, MRR=0.1344, SupportDocRecall@10=0.1458 |
| overall | AllSupportDocsFound@10=0.0417, ChunkRecall@10=0.0833, FilterCompliance@10=1.0000, MRR=0.6606, Recall@10=0.5787, SupportDocRecall@10=0.1458, nDCG@10=0.6844 |

## auto

| Track | Metrics |
| --- | --- |
| A | MRR=0.9132, Recall@10=0.5069, nDCG@10=0.6589 |
| B | MRR=0.8201, Recall@10=0.4861, nDCG@10=0.6062 |
| C | FilterCompliance@10=1.0000, MRR=0.9146, Recall@10=1.0000, nDCG@10=0.9273 |
| D | AllSupportDocsFound@10=0.2083, ChunkRecall@10=0.2708, MRR=0.2410, SupportDocRecall@10=0.3333 |
| overall | AllSupportDocsFound@10=0.2083, ChunkRecall@10=0.2708, FilterCompliance@10=1.0000, MRR=0.7222, Recall@10=0.6644, SupportDocRecall@10=0.3333, nDCG@10=0.7308 |
