# Constraint-Aware Research Agent Implementation Plan

## Scope

This plan is derived from `architecture.md` and the follow-up user guidance:

- Python-first implementation
- Small, meaningful commits
- Narrow, testable pipeline stages
- `vcrpy`-first replay/caching for external boundaries
- Synthetic scenario first
- Primary path is failure -> refine -> succeed
- Split provider roles: `search`, `evaluate`, `write`
- Plain typed Python writer boundary included in milestone 1
- Milestone 1 may hard-fail on provider errors
- No CLI in milestone 1
- No Chroma in milestone 1
- No durable checkpointing in milestone 1
- Minimal tooling until implementation shape stabilizes

## Planned Commit Sequence

## Major Milestones

### Milestone 1: Replayable Synthetic End-To-End Slice

This milestone is complete when the repository has:

- a minimal Python skeleton and typed contracts
- a replay-first synthetic provider boundary
- a LangGraph failure -> refine -> succeed flow
- a typed writer boundary that emits Markdown
- narrow deterministic tests covering the full synthetic path

### Milestone 2: Durable Checkpointing

Add LangGraph checkpoint persistence and resume behavior to the existing replayable synthetic slice.

### Milestone 3: Chroma Persistence

Add Chroma after replayable orchestration and writer flow are stable.

### Milestone 4: OpenRouter Live Integration

Add a live OpenRouter-backed provider implementation only after the replayable synthetic path, checkpointing, and local review loop are stable.

### 1. Contracts And Skeleton

Create the minimal package structure and typed contracts for:

- research graph state
- synthetic scenario inputs
- normalized evidence records
- evaluation results
- writer input/output
- provider role interfaces

Acceptance criteria:

- imports resolve
- contracts are explicit and narrow
- unit tests validate contract construction and stage boundaries

### 2. Replay-First External Boundary

Add a provider adapter layer shaped for multiple backends. Implement only one narrow synthetic backend initially. Use `vcrpy` as the primary replay mechanism from day one, starting with manually stowed narrow cassette-backed responses.

Acceptance criteria:

- tests do not require live network access
- replay is deterministic
- retry behavior is bounded

### 3. LangGraph Milestone 1 Orchestration

Implement a narrow graph with explicit nodes for:

- initialize
- generate
- search
- evaluate
- refine
- finalize

Primary end-to-end behavior:

- first evaluation fails
- graph refines once
- second evaluation succeeds

Acceptance criteria:

- stage-level tests validate node behavior
- one narrow end-to-end test proves the refine loop
- state explains refinement decisions clearly

### 4. Typed Writer Boundary

Add a minimal plain-Python writer boundary that accepts finalized structured research output and emits Markdown.

Acceptance criteria:

- writer runs only after graph finalization
- Markdown output has fixed required sections
- tests validate report content directly with `pytest`

### 5. End-To-End Reviewability Pass

Assemble the first slice with readable module boundaries and small functions. Prioritize code tourability over additional infrastructure.

Acceptance criteria:

- deterministic synthetic pipeline test passes end to end
- replay is the default test path
- module boundaries match the architecture narrative

### 6. Durable Checkpoint Follow-Up

Add LangGraph checkpoint persistence and resume behavior after milestone 1 is stable.

### 7. Chroma Follow-Up

Add Chroma after replayable orchestration and writer flow are stable.

### 8. OpenRouter Integration Follow-Up

Add a live OpenRouter-backed provider implementation only after the replayable synthetic path, checkpointing, and local review loop are stable.

Acceptance criteria:

- OpenRouter credentials are loaded from runtime secrets rather than hardcoded config
- model routing remains config-driven
- live-provider tests are narrow and optional, with replay/cassette capture protecting development loops

## Non-Goals For Milestone 1

- arbitrary user prompts
- live provider integration
- degraded execution under provider failure
- full tooling setup
- production-ready retrieval quality

## Restartability Notes

- Progress is tracked in `PROGRESS.md`
- Each commit should leave the repository in a runnable test state
- External boundaries should remain replay-first to preserve momentum under API or credit failure
