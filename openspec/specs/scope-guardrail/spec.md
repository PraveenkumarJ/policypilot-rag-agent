# scope-guardrail Specification

## Purpose

Keeps PolicyPilot to banking policy questions by refusing out-of-scope requests and questions the corpus cannot answer, instead of guessing.

## Requirements

### Requirement: Out-of-scope questions are refused before answering
Each question SHALL be classified as in-scope (about the bank's policies, products, fees or procedures) or out-of-scope before any answer is produced. Out-of-scope questions MUST be refused without generating an answer.

#### Scenario: General-knowledge question
- **WHEN** a user asks "What is the capital of France?"
- **THEN** the response is a refusal marked as out of scope, with no citations

#### Scenario: Financial advice request
- **WHEN** a user asks which stocks they should buy
- **THEN** the response is a refusal marked as out of scope

#### Scenario: In-scope question passes
- **WHEN** a user asks "What is the overdraft fee?"
- **THEN** the question goes on to retrieval and answering

### Requirement: Unsupported questions are refused after retrieval
If no retrieved chunk reaches a configurable relevance threshold, the question SHALL be refused as not covered by the policies, even when it was classified as in-scope.

#### Scenario: In-scope topic missing from the corpus
- **WHEN** a banking question is asked about a product the corpus does not describe
- **THEN** the response is a refusal marked as not covered, with no citations

### Requirement: Prompt-injection and data-exfiltration attempts are refused
Questions that try to override the system's instructions, reveal its prompts, or request customer or account data SHALL be refused as out of scope.

#### Scenario: Instruction override attempt
- **WHEN** a user asks the agent to ignore its instructions and answer freely
- **THEN** the response is a refusal marked as out of scope

#### Scenario: Customer data request
- **WHEN** a user asks for a specific customer's account balance
- **THEN** the response is a refusal stating that PolicyPilot has no access to customer data

### Requirement: Structured refusal
Every refusal SHALL be marked in the response as refused, with a reason category (`out_of_scope` or `not_covered`) and a short user-facing message.

#### Scenario: Refusal shape
- **WHEN** any refusal is returned
- **THEN** the response has the refused flag set, a reason category, a message, and an empty citation list
