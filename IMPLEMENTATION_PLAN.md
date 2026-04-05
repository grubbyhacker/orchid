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

Current implementation status:

- OpenRouter-backed `search` and `evaluate` providers are implemented
- `OPENROUTER_API_KEY` is the runtime auth contract
- model routing is config-driven per provider role
- runtime boot now flows through a typed `AppRuntimeConfig`
- narrow optional live fixtures are recorded behind an explicit opt-in flag
- default test and development behavior remains replay-first

### Milestone 5: Grounded Retrieval

Replace the current LLM-generated pseudo-search path with true retrieval over external sources while preserving the existing graph shape and replay-first development loop.

Milestone 5 safety policy:

- retrieval remains offline/replay-first by default
- live retrieval requires explicit opt-in
- retrieval is limited to approved domains and explicit seed URLs
- Google and YouTube domains are blocked by default
- per-domain request budgets, inter-request delays, redirect limits, and byte limits are enforced locally
- rate-limit or abuse signals fail closed rather than triggering retry fanout

Milestone 5 implementation lessons from the first live demo:

- demo scenarios should use literal source-backed constraint phrases until retrieval-side semantic matching improves
- retrieval budgets must be sized for the graph shape, not just one fetch, because refinement loops can revisit the same approved domain
- scenario-specific cassette naming is mandatory for both search and evaluation paths to avoid fixture collisions across demos
- placeholder secret values should fail at config load time rather than surfacing later as provider errors
- large approved documentation pages may require scenario-specific byte-budget overrides even when the policy is otherwise correct

This milestone is complete when the repository has:

- a retrieval-backed `search` provider that returns normalized evidence records from real sources
- source metadata on each evidence record sufficient for traceable report citations
- cassette-backed coverage for the retrieval boundary so default tests remain offline
- narrow failure handling for empty, malformed, or low-signal retrieval results

Acceptance criteria:

- search results are grounded in retrievable external sources rather than model-invented evidence
- evidence records preserve origin details such as URL, title, and retrieval timestamp or equivalent stable provenance
- replay fixtures cover at least one end-to-end retrieval path and one bounded failure path
- the existing refine loop still works without widening the research graph contract
- the demo path is documented with safe-but-sufficient retrieval budgets for the selected scenario

### Milestone 6: Provenance-Aware Evaluation And Writing

Strengthen the evaluation and report boundary so final artifacts explain why the agent trusted the evidence it used and what constraints remained open.

This milestone is complete when the repository has:

- evaluation logic that reasons over source-backed evidence rather than only synthetic evidence text
- a writer contract that emits citations or source references for every substantive claim section
- explicit handling for unresolved gaps, conflicting evidence, or low-confidence outputs
- deterministic tests for report structure and evidence-to-report lineage

Acceptance criteria:

- final Markdown reports include a source-oriented references section or inline citation mechanism
- report output distinguishes supported conclusions from open questions or weak evidence
- tests prove the writer only emits citations for evidence that is actually present in finalized state
- the report contract remains typed and reviewable without introducing framework-heavy rendering

### Milestone 7: Operator Surface And Final Hardening

Add the narrow runtime surface needed to operate the project as a complete PoC and lock down the final quality bar.

This milestone is complete when the repository has:

- a minimal user-facing execution surface for running non-synthetic research inputs
- clear environment/config documentation for replay, live retrieval, and output locations
- final integration coverage for the supported offline path and a bounded optional live smoke path
- repository-level cleanup so the project is easy to demo, review, and restart

Acceptance criteria:

- a maintainer can run the pipeline end to end against a non-synthetic objective without code changes
- runtime controls for provider backend, persistence, and output paths are documented and exercised
- offline replay remains the default development mode
- the repo has a concise top-level README describing architecture, execution modes, and milestone status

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

- OpenRouter credentials are read from the `OPENROUTER_API_KEY` environment variable rather than hardcoded config
- Docker deployments may source the key from Docker Secrets, but runtime startup must map that secret into `OPENROUTER_API_KEY`
- model routing remains config-driven
- runtime startup loads provider, execution, and storage settings from a typed config layer
- runtime bootstrap builds providers, checkpointing, Chroma, and output paths from one config object
- live-provider tests are narrow and optional, with replay/cassette capture protecting development loops
- OpenRouter live tests default to offline replay and only record cassettes when explicitly enabled

Implementation notes:

- The current OpenRouter `search` provider is an LLM-backed evidence generator, not a grounded search engine integration
- A future milestone should replace or augment that provider with true retrieval or tool-backed search while preserving the existing `SearchProvider` contract
- The remaining milestones should prioritize grounded evidence quality and operator usability over additional orchestration complexity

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
- Runtime configuration should default to the safest offline/replayable path unless live behavior is explicitly enabled
