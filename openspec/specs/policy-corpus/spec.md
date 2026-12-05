# policy-corpus Specification

## Purpose

Provides the synthetic banking policy documents PolicyPilot answers from, and turns them into searchable chunks with stable, citable IDs.

## Requirements

### Requirement: Synthetic-only policy corpus
The corpus SHALL contain only synthetic policy documents for a clearly fictional bank. No document may contain real customer data, real account numbers, or the name or branding of a real financial institution.

#### Scenario: Every document is marked synthetic
- **WHEN** any document in the policy corpus is opened
- **THEN** it begins with a notice stating that it is synthetic and for demonstration only

#### Scenario: No real-looking personal data
- **WHEN** the corpus is scanned for personal data patterns (card numbers, national ID numbers, email addresses of real domains)
- **THEN** no matches are found

### Requirement: Corpus covers core banking policy areas
The corpus SHALL include at least eight policy documents covering, at minimum, account opening and identity verification, fees and overdrafts, wire and electronic transfers, card disputes, fraud and unauthorized transactions, savings and interest, account closure, and privacy and data retention.

#### Scenario: Topic coverage
- **WHEN** the list of corpus documents is inspected
- **THEN** each listed policy area is covered by at least one document

### Requirement: Deterministic chunking with stable chunk IDs
Ingestion SHALL split each document into chunks and give each one an ID derived from its document ID and position (for example `POL-OVD-003`). Re-ingesting an unchanged corpus MUST produce the same chunk IDs with the same text.

#### Scenario: Re-ingestion is stable
- **WHEN** ingestion runs twice on an unchanged corpus
- **THEN** both runs produce the same set of chunk IDs, and each ID maps to the same text

#### Scenario: Chunk IDs are unique
- **WHEN** ingestion completes
- **THEN** no two chunks share an ID

### Requirement: Chunk metadata
Each chunk SHALL record its chunk ID, document ID, document title and source section heading, so citations can be shown to users.

#### Scenario: Metadata available for a chunk
- **WHEN** a chunk is retrieved
- **THEN** its chunk ID, document ID, document title and section heading are all present

### Requirement: Ingestion command builds all indexes
A single ingestion command SHALL build both the keyword index and the vector index from the corpus, replacing any earlier index contents.

#### Scenario: Fresh ingestion
- **WHEN** the ingestion command runs with a valid OpenAI API key
- **THEN** both indexes hold every chunk, and the command reports how many documents and chunks it indexed

#### Scenario: Missing API key
- **WHEN** the ingestion command runs without an OpenAI API key
- **THEN** it exits with a non-zero status and a message naming the missing key, and existing indexes are left unchanged
