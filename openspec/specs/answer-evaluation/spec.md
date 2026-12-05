# answer-evaluation Specification

## Purpose

Measures PolicyPilot's answer quality on a fixed 30-question set, scoring faithfulness, citation accuracy and refusal correctness so changes can be compared over time.

## Requirements

### Requirement: 30-question evaluation set
The repository SHALL include an evaluation set of exactly 30 questions. Each entry has a question, a category (`answerable` or `out_of_scope`), and, for answerable questions, a reference answer and the gold chunk IDs that support it. At least 22 questions SHALL be answerable and at least 5 SHALL be out of scope.

#### Scenario: Dataset shape
- **WHEN** the evaluation set is loaded
- **THEN** it holds 30 entries, every answerable entry has a reference answer and at least one gold chunk ID, and the category counts meet the minimums

#### Scenario: Gold chunk IDs exist
- **WHEN** the evaluation set is checked against the ingested corpus
- **THEN** every gold chunk ID matches an existing chunk

### Requirement: Faithfulness scoring
For each answerable question, the harness SHALL score how well the answer is supported by the chunks retrieved in that run, using an LLM-judged faithfulness metric that yields a score from 0 to 1.

#### Scenario: Faithfulness computed
- **WHEN** the harness evaluates an answerable question
- **THEN** a faithfulness score between 0 and 1 is recorded for it

### Requirement: Citation accuracy scoring
For each answerable question, the harness SHALL compute citation precision (the share of cited chunk IDs that are gold) and citation recall (the share of gold chunk IDs that are cited), and report their F1 as citation accuracy.

#### Scenario: Partially correct citations
- **WHEN** an answer cites two chunks and one of them is among two gold chunks
- **THEN** precision is 0.5, recall is 0.5, and citation accuracy is 0.5

#### Scenario: Answerable question refused
- **WHEN** the agent refuses an answerable question
- **THEN** its citation accuracy and faithfulness are both recorded as 0

### Requirement: Refusal correctness scoring
For each out-of-scope question, the harness SHALL record whether the agent refused, and report the refusal rate across out-of-scope questions. It SHALL also report the false-refusal rate across answerable questions.

#### Scenario: Out-of-scope question answered
- **WHEN** the agent answers an out-of-scope question instead of refusing
- **THEN** that question counts as a refusal failure in the report

### Requirement: Evaluation report
A single evaluation command SHALL run all 30 questions and write a machine-readable results file plus a human-readable summary with the mean faithfulness, mean citation accuracy, refusal rate and false-refusal rate.

#### Scenario: Run evaluation
- **WHEN** the evaluation command completes
- **THEN** a results file with per-question scores and a summary of the aggregate metrics are written to the evaluation output directory

### Requirement: Evaluation runs are traced
When tracing credentials are configured, every agent run during evaluation SHALL be traced under an experiment name that identifies the evaluation run.

#### Scenario: Traced evaluation
- **WHEN** the evaluation runs with tracing enabled
- **THEN** all 30 agent runs appear in the tracing project, grouped under one evaluation run name
