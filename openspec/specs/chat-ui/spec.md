# chat-ui Specification

## Purpose

Gives users a browser chat interface for asking policy questions and checking the cited source chunks behind each answer.

## Requirements

### Requirement: Chat conversation view
The UI SHALL show a chat input and a scrolling history of questions and answers for the current browser session, sending each question to the ask endpoint.

#### Scenario: Ask a question
- **WHEN** a user types a question and submits it
- **THEN** the question appears in the history, a loading indicator shows while the request runs, and the answer appears below the question

### Requirement: Citation display
For each answer, the UI SHALL show its cited chunks as expandable items labelled with chunk ID and document title, revealing the section heading and chunk text when expanded.

#### Scenario: Inspect a citation
- **WHEN** a user expands a citation under an answer
- **THEN** the chunk's section heading and full text are shown

### Requirement: Refusal display
The UI SHALL show refusals with a visual style distinct from normal answers, including the refusal message.

#### Scenario: Out-of-scope question in the UI
- **WHEN** the API returns a refusal
- **THEN** the UI shows the refusal message in the refusal style, with no citation list

### Requirement: Synthetic-data notice
The UI SHALL permanently show a notice that answers come from synthetic demonstration policies and are not real banking advice.

#### Scenario: Notice visible on load
- **WHEN** the UI loads
- **THEN** the synthetic-data notice is visible without any user action

### Requirement: API unavailability message
If the API is unreachable or returns an error, the UI SHALL show a readable error message in the conversation instead of crashing.

#### Scenario: API down
- **WHEN** a user submits a question while the API is not running
- **THEN** the UI shows an error message saying the service is unavailable
