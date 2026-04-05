# Progress Log

## 2026-04-04

### Completed

- Read `architecture.md`
- Interviewed for implementation preferences and constraints
- Established a commit-oriented implementation plan
- Confirmed restartability requirement and repository-local progress tracking
- Persisted the implementation plan in `IMPLEMENTATION_PLAN.md`
- Created the minimal Python package skeleton under `src/`
- Added typed contracts for research, writer, and provider-role boundaries
- Added narrow `pytest` coverage for the synthetic scenario and contract behavior
- Installed `pytest` locally to validate the initial milestone slice
- Verified the initial test suite passes with `4 passed`
- Installed `vcrpy` locally for replay-first provider development
- Added a replay-first provider adapter layer shaped for multiple backends
- Implemented a narrow synthetic backend for `search` and `evaluate`
- Added hand-authored cassette files under `data/cassettes/`
- Added deterministic provider tests, including bounded failure behavior
- Verified the expanded test suite passes with `8 passed`
- Installed LangGraph locally for milestone 1 orchestration
- Implemented a narrow LangGraph state machine for failure -> refine -> succeed
- Added second-pass cassette fixtures for the refined search/evaluation path
- Added an end-to-end graph test proving one refine loop before success
- Added a simple Markdown writer boundary and report assembly helper
- Added an end-to-end writer test from graph result to Markdown artifact
- Verified the current suite passes with `10 passed`
- Removed Semantic Kernel from the design in favor of a plain typed Python writer boundary
- Added a file-backed LangGraph checkpoint saver for repository-local persistence
- Extended graph coverage to prove interrupt/resume across a fresh saver instance
- Added a Chroma-backed evidence store with deterministic local embeddings
- Wired the research graph to optionally persist search evidence into Chroma
- Added persistence tests covering fresh-client Chroma reloads and graph-driven writes
- Verified the expanded suite passes with `13 passed`
- Added an OpenRouter-backed live provider path for `search` and `evaluate`
- Read OpenRouter credentials from `OPENROUTER_API_KEY`
- Added config-driven model routing with a free primary model and paid fallback model
- Added typed runtime configuration for provider, execution, and storage settings
- Added a runtime bootstrap entrypoint that builds providers, checkpointing, Chroma, and report output from one config object
- Added narrow optional OpenRouter cassette capture guarded by an explicit opt-in flag
- Verified OpenRouter live fixtures can be captured and replayed without affecting the default offline test path
- Clarified rate-limit behavior so `429` responses fail fast without retry fanout
- Verified the expanded suite passes with `25 passed`
- Formalized the Milestone 5 retrieval safety policy around replay-first execution, live opt-in, domain allowlists, and Google/YouTube default blocks
- Added a replay-first retrieval backend that only fetches explicit seed URLs and carries source provenance on evidence records
- Added per-domain retrieval budgets for request count, delay, redirects, and response size, with fail-closed handling for `429` and challenge pages
- Added deterministic retrieval cassettes and tests covering safe replay, blocked domains, request-budget exhaustion, and no-match failures
- Verified the expanded suite passes with `30 passed`
- Added a minimal demo runner and comparison guide for abridged, grounded, and replayed research runs
- Hardened evaluator cassette naming so non-synthetic demo scenarios do not collide with synthetic fixtures
- Added config validation to reject placeholder OpenRouter API key values before provider startup
- Tightened the demo scenario constraints to use literal source-backed phrases after the first live retrieval run exposed matcher drift and runaway refinement
- Confirmed the full grounding demo succeeds live and via replay once the scenario-specific retrieval budgets are set appropriately
- Implemented provenance-aware evaluation findings, unresolved gaps, open questions, and conflict tracking with typed validation at the contract boundary
- Hardened the Markdown writer so substantive claim sections carry evidence citations and the references section only emits finalized cited evidence
- Added deterministic tests for citation lineage, invalid citation rejection, source-backed retrieval findings, and end-to-end provenance-aware report output
- Verified the expanded suite passes with `36 passed`
- Added an inline-scenario CLI surface so maintainers can run non-synthetic objectives without editing Python or authoring a scenario file first
- Added top-level runtime documentation in `README.md` covering architecture, execution modes, env controls, and output locations
- Added end-to-end CLI coverage for the supported offline retrieval replay path using inline operator inputs
- Confirmed milestone 7 acceptance criteria are implemented in code and documentation
- Evolved Chroma from passive persistence into evaluator-visible agent memory with explicit memory recall APIs
- Wired the research graph to recall prior scenario evidence from Chroma and pass it into retrieval evaluation
- Added memory-aware evaluation scoring, gap analysis, and conflict reporting while keeping fresh evidence primary
- Extended Markdown reports to surface memory context, memory-backed findings, and memory-origin references
- Added deterministic tests covering Chroma recall, memory-aware evaluation, and memory-aware report output

### Current Focus

- Milestone 7 operator surface and final hardening are implemented
- Next focus: stronger semantic embeddings and retrieval quality beyond literal constraint matching

### Next Steps

1. Decide whether to keep deterministic local embeddings as the only default or add a real embedding backend behind an explicit live mode
2. Improve retrieval-side matching so semantic constraints benefit from Chroma memory rather than still depending on literal phrase overlap
3. Decide whether the retrieval path should remain seed-URL-first or add a similarly safe discovery layer under the same allowlist and rate-limit policy

### Risks / Open Constraints

- Tooling remains intentionally minimal until the implementation shape hardens
- Milestone 1 should avoid dependency on live APIs or broad infrastructure work
- Python runtime in the current environment is `3.10.12`, so the package floor was adjusted to `>=3.10`
- The current OpenRouter `search` path is live and replayable, but it is still LLM-generated evidence rather than grounded external retrieval
- Chroma is pinned at `1.5.5` and currently exercised with a deterministic local embedding function to keep persistence tests replayable and offline
- The agreed runtime contract for milestone 4 is `OPENROUTER_API_KEY`; Docker Secrets can be used as the source in containers if startup maps the secret into that environment variable
- The runtime config currently defaults checkpoints and Chroma to enabled; that should remain an explicit product decision as the app surface grows
- Retrieval safety now depends on keeping live mode opt-in and domain allowlists narrow; broad web discovery remains intentionally disabled by default
- Retrieval demos can still fail closed for legitimate reasons if byte budgets or per-domain request caps are undersized for the selected scenario
- The current retrieval matcher is intentionally simple and benefits from literal, source-backed constraints; richer semantic matching remains future work
- Report provenance now depends on evaluators continuing to emit valid evidence IDs; the writer rejects invalid lineage, but future provider changes should preserve that contract explicitly
- The new inline operator surface intentionally keeps runtime control in environment variables rather than adding a second config channel, which is simpler today but may feel sparse if the PoC grows beyond demo scope
- Chroma memory recall currently uses the deterministic local embedding function, which is good for replayability but still weaker semantically than a real embedding backend
