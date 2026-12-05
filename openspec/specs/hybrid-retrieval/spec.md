# hybrid-retrieval Specification

## Purpose

Finds the policy chunks most relevant to a query by combining keyword and semantic search, fusing their rankings and reranking the result.

## Requirements

### Requirement: Dual keyword and vector retrieval
For each query, retrieval SHALL run both a BM25 keyword search and a vector similarity search over the full chunk corpus, each returning its own ranked candidate list.

#### Scenario: Exact term match found by keyword search
- **WHEN** a query contains a distinctive policy term that appears verbatim in one chunk (for example a fee code)
- **THEN** that chunk appears among the keyword-search candidates

#### Scenario: Paraphrased query found by vector search
- **WHEN** a query paraphrases a policy without sharing its key terms
- **THEN** the matching chunk appears among the vector-search candidates

### Requirement: Reciprocal rank fusion
Retrieval SHALL merge the keyword and vector lists using reciprocal rank fusion, scoring each chunk as the sum of 1/(k + rank) over the lists it appears in, with a configurable constant k (default 60).

#### Scenario: Chunk ranked by both searches is promoted
- **WHEN** one chunk ranks in the middle of both lists and another chunk ranks first in only one list
- **THEN** their fused scores follow the RRF formula, and the fused order reflects those scores

#### Scenario: Duplicates are merged
- **WHEN** the same chunk ID appears in both lists
- **THEN** it appears exactly once in the fused list

### Requirement: Reranking of fused candidates
Retrieval SHALL rerank the top fused candidates by scoring each one against the query, and return the top N (configurable, default 5) in reranked order, each with its relevance score.

#### Scenario: Reranked results returned
- **WHEN** a query is run
- **THEN** at most N chunks come back, ordered by descending rerank score, each with its score and chunk metadata

### Requirement: Reranking requires no additional credentials
Reranking SHALL NOT need any API credential beyond the OpenAI key that embeddings already use.

#### Scenario: Reranking with only an OpenAI key configured
- **WHEN** retrieval runs with only `OPENAI_API_KEY` set
- **THEN** reranking completes and returns scored results
