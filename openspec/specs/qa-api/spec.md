# qa-api Specification

## Purpose

Exposes PolicyPilot over HTTP so the chat UI and other clients can ask policy questions and check whether the service is ready.

## Requirements

### Requirement: Ask endpoint
The API SHALL accept `POST /ask` with a JSON body holding a non-empty `question` string, and return JSON with `answer`, `citations` (each with `chunk_id`, `doc_id`, `doc_title`, `section` and `text`), `refused`, and `refusal_reason` (null when not refused).

#### Scenario: Answered question
- **WHEN** a client posts an in-scope question
- **THEN** the API responds 200 with an answer, at least one citation, and `refused` false

#### Scenario: Refused question
- **WHEN** a client posts an out-of-scope question
- **THEN** the API responds 200 with `refused` true, a `refusal_reason`, and an empty `citations` list

### Requirement: Input validation
The API SHALL reject requests that have a missing, empty or whitespace-only question, or a question longer than a configured maximum (default 1000 characters), with a 422 response.

#### Scenario: Empty question
- **WHEN** a client posts `{"question": "  "}`
- **THEN** the API responds 422 and does not call the agent

#### Scenario: Oversized question
- **WHEN** a client posts a question longer than the maximum length
- **THEN** the API responds 422

### Requirement: Health endpoint
The API SHALL expose `GET /health`, reporting whether the indexes are loaded and how many chunks are indexed.

#### Scenario: Indexes loaded
- **WHEN** the service has started after ingestion
- **THEN** `GET /health` responds 200 with status `ok` and a chunk count greater than zero

#### Scenario: Indexes missing
- **WHEN** the service starts before ingestion has run
- **THEN** `GET /health` responds 503 with a message saying ingestion is needed

### Requirement: Upstream failure handling
If the language model or embedding provider fails, the API SHALL respond 502 with a generic error message and MUST NOT expose credentials or stack traces.

#### Scenario: Provider outage
- **WHEN** the OpenAI API returns an error during a request
- **THEN** the API responds 502 with a generic error message
