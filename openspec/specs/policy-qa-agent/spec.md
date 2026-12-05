# policy-qa-agent Specification

## Purpose

Answers banking policy questions through a tool-calling agent that searches the corpus and answers only from retrieved chunks, citing each one by ID.

## Requirements

### Requirement: Tool-calling search loop
The agent SHALL answer by calling a policy search tool backed by hybrid retrieval. It MAY call the tool more than once per question (for example, to refine a query), up to a configurable limit (default 4 calls), and then produce a final answer.

#### Scenario: Single search answers the question
- **WHEN** a user asks an in-scope question that one search can answer
- **THEN** the agent calls the search tool at least once and returns an answer

#### Scenario: Tool-call limit reached
- **WHEN** the agent reaches the tool-call limit without enough evidence
- **THEN** it stops searching and returns a refusal saying the policies do not cover the question

### Requirement: Answers grounded only in retrieved chunks
Every factual statement in an answer SHALL be supported by chunks retrieved during that run. The agent MUST NOT use outside knowledge to fill gaps in the corpus.

#### Scenario: Corpus lacks a detail
- **WHEN** a question asks for a policy detail that no retrieved chunk contains
- **THEN** the answer says the policies do not specify that detail, instead of supplying a value

### Requirement: Inline chunk-ID citations
Each answer SHALL cite its supporting chunks inline as bracketed chunk IDs (for example `[POL-OVD-003]`), and the response SHALL list the cited chunks with their document title, section and text.

#### Scenario: Answer includes citations
- **WHEN** the agent returns a non-refusal answer
- **THEN** the answer text contains at least one bracketed chunk ID, and the response lists every chunk cited

### Requirement: Citation validation
Before an answer is returned, every cited chunk ID SHALL be checked against the chunks retrieved in that run. Citations to IDs that were not retrieved MUST be removed. If no valid citation is left, the answer MUST be replaced with a refusal.

#### Scenario: Hallucinated citation removed
- **WHEN** the model's draft cites a chunk ID that was not retrieved in the run
- **THEN** that citation is not in the returned answer or the citation list

#### Scenario: No valid citations remain
- **WHEN** every citation in the draft is invalid, or the draft has none
- **THEN** the response is a refusal with no citations

### Requirement: Run tracing
When tracing credentials are configured, each agent run SHALL produce a trace that records the guardrail decision, each tool call with its query and returned chunk IDs, and the final answer. The agent MUST work normally when tracing is not configured.

#### Scenario: Tracing enabled
- **WHEN** a question is answered with tracing enabled
- **THEN** a trace for that run is recorded in the configured tracing project

#### Scenario: Tracing disabled
- **WHEN** no tracing credentials are set
- **THEN** questions are answered normally and no tracing error is raised
