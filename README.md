# Orchid

Orchid is a technical demo and learning project for its author, built to explore LangGraph orchestration, replay-first agent workflows, Chroma-backed memory, and traceable report generation.

It is a constraint-aware research agent PoC focused on explicit state, replay-first execution, and traceable Markdown output.

Orchid is intentionally narrow. It is useful for grounded analysis over a bounded source set. It is not a general autonomous web researcher.

## Architecture

- `src/orchid/research/`: LangGraph orchestration for search, evaluation, refinement, and finalization
- `src/orchid/providers/`: synthetic, OpenRouter, and grounded retrieval provider adapters
- `src/orchid/writer/`: typed Markdown writer with citation-aware output
- `src/orchid/config.py`: typed environment-driven runtime config
- `src/orchid/main.py`: operator-facing entrypoint

Chroma now serves two runtime roles:

- persistent local evidence storage across runs
- evaluator-side memory recall for prior evidence that can corroborate or challenge fresh evidence

Default development posture is offline and replay-first:

- synthetic backend is the safe default
- OpenRouter live traffic is opt-in
- grounded retrieval live traffic is opt-in
- checkpoints, Chroma, and output paths are controlled by env vars

## What Orchid Is

Orchid is good at:

- taking a specific research objective and explicit constraints
- retrieving evidence from known or operator-approved sources
- iterating through search, evaluation, and refinement with explicit state
- writing a traceable Markdown report with source references
- replaying runs offline from local cassettes
- using Chroma as local evidence memory to enrich evaluation across runs

In practical terms, Orchid works best when you already know the sources or at least the domains you want it to consider.

## What Orchid Is Not

Orchid is not currently:

- a general-purpose arbitrary-topic web research agent
- an open-web crawler
- a search-engine replacement
- a semantic discovery system that can find authoritative sources from a topic alone
- a fully autonomous source-ranking and trust-assessment engine

For retrieval mode today, the operator still provides the topic framing, the constraints, the seed URLs, and the domain allowlist.

## Current Boundary

Today the most reliable Orchid workflow is:

1. Choose a topic.
2. Choose 2-4 authoritative seed URLs.
3. Express the constraints as literal, source-backed phrases.
4. Run Orchid against that bounded source set.

That means Orchid is strongest at:

- release-note analysis
- changelog or announcement synthesis
- comparing official docs and official blog posts
- grounded reporting over known documentation sets

It is weaker at:

- broad news research
- open-ended discovery across the web
- vague or highly semantic prompts without source-aware phrasing
- topics where the source set itself is the main unknown

## Gap To Arbitrary-Topic Research

The gap between Orchid today and “give it any topic and let it go research” is substantial but well-defined.

### Missing discovery

Orchid can fetch known pages safely, but it cannot yet discover which pages to fetch for a new topic. A true arbitrary-topic flow would need a discovery layer such as search-engine APIs, a curated index, or another tool-backed search step.

### Missing source selection

Even after discovery, Orchid would need to decide which sources are authoritative enough to trust. Today that choice is deliberately externalized to the operator through `seed_urls` and `ORCHID_RETRIEVAL_ALLOWED_DOMAINS`.

### Limited semantic matching

Constraint matching is still intentionally simple. The current system works best when constraints resemble phrases that actually appear in source text. Chroma now helps memory and evaluation, but it does not yet solve first-pass open-ended semantic discovery.

### Safety model is scoped to bounded retrieval

Orchid already has a conservative fail-closed retrieval policy: allowlists, blocked domains, request caps, byte caps, redirect caps, and challenge-page rejection. That model is well-suited for seed-URL retrieval, but broad autonomous web exploration would require more policy around source reputation, crawl depth, robots behavior, duplicate suppression, and anti-abuse handling.

### Query planning is still narrow

The graph can refine constraints and rerun retrieval, but it does not yet plan a broader discovery strategy on its own. Arbitrary-topic research would require the agent to generate search sub-questions, discover new sources, compare them, and adapt its plan based on what it finds.

### Evaluation would need to get stronger

Once the system starts pulling from heterogeneous sources, evaluation would need deeper source weighting, conflict handling, recency reasoning, and trust scoring than the current bounded-source evaluator.

## Recommended Positioning

The clearest way to describe Orchid today is:

- “a grounded research runner for bounded, operator-approved sources”
- “a replay-first research PoC with explicit state, durable checkpoints, and traceable outputs”
- “a tool for analyzing known source sets, not for discovering the web from scratch”

That is a useful product boundary and keeps the system understandable. It also avoids turning Orchid into a much more complex general-purpose agent before the narrow workflow is fully hardened.

## Execution Modes

Common operator flows are exposed through `make help`, `make test`, `make demo`, and `make demo-live`.

### 1. Default Synthetic Run

```bash
PYTHONPATH=src python3 -m orchid.main --show-evidence-ledger
```

This writes `outputs/synthetic-narrow-pipe.md`.

### 2. Inline Non-Synthetic Run

This is the narrow operator surface added for milestone 7. You can run a real scenario without editing Python or authoring a JSON file first.

```bash
ORCHID_PROVIDER_BACKEND=retrieval \
ORCHID_ALLOW_LIVE_RETRIEVAL=false \
ORCHID_RECORD_RETRIEVAL=false \
ORCHID_RETRIEVAL_ALLOWED_DOMAINS=github.blog,docs.github.com \
ORCHID_RETRIEVAL_MAX_BYTES_PER_PAGE=600000 \
PYTHONPATH=src python3 -m orchid.main \
  --scenario-id github-copilot-cloud-agent-controls-2026-04-03 \
  --objective "Explain what GitHub changed for Copilot cloud agent organization controls on April 3, 2026 and why the changes matter operationally." \
  --initial-query "Find grounded evidence about GitHub Copilot cloud agent organization controls released on April 3, 2026." \
  --constraint "April 3 2026" \
  --constraint "organization runner controls" \
  --constraint "organization firewall settings" \
  --constraint "configure runner for coding agent" \
  --expected-refinement "add corroborating details from GitHub Docs" \
  --seed-url https://github.blog/changelog/2026-04-03-organization-runner-controls-for-copilot-cloud-agent \
  --seed-url https://github.blog/changelog/2026-04-03-organization-firewall-settings-for-copilot-cloud-agent \
  --seed-url https://docs.github.com/copilot/how-tos/administer-copilot/manage-for-organization/configure-runner-for-coding-agent \
  --show-evidence-ledger
```

### 3. Scenario File Run

```bash
PYTHONPATH=src python3 -m orchid.main \
  --scenario-file demo/github-copilot-cloud-agent-controls-2026-04-03.json \
  --show-evidence-ledger
```

### 4. Demo Wrapper

For repeated experimentation, prefer the `Makefile` targets:

```bash
make demo
make demo-live
```

They wrap the repo demo script with sensible defaults. You can override the scenario file or allowlist at invocation time:

```bash
make demo \
  SCENARIO_FILE=demo/github-copilot-cloud-agent-controls-2026-04-03.json \
  ALLOWED_DOMAINS=github.blog,docs.github.com
```

The underlying wrapper is still available if you want the full flag surface directly:

```bash
scripts/run_demo.sh \
  --scenario-file demo/github-copilot-cloud-agent-controls-2026-04-03.json \
  --allowed-domains github.blog,docs.github.com \
  --show-evidence-ledger
```

Live capture of a new topic:

```bash
scripts/run_demo.sh \
  --scenario-file demo/scenario-template.json \
  --mode live \
  --allowed-domains example.com,docs.example.com \
  --verbose-retrieval \
  --show-evidence-ledger
```

Start from `demo/scenario-template.json` for ad hoc topics.

## Runtime Controls

Important environment variables:

- `ORCHID_PROVIDER_BACKEND`: `synthetic`, `openrouter`, or `retrieval`
- `ORCHID_ALLOW_LIVE_OPENROUTER`: opt in to live OpenRouter traffic
- `ORCHID_RECORD_OPENROUTER`: record OpenRouter cassettes once
- `ORCHID_ALLOW_LIVE_RETRIEVAL`: opt in to live retrieval fetches
- `ORCHID_RECORD_RETRIEVAL`: record retrieval cassettes once
- `ORCHID_RETRIEVAL_ALLOWED_DOMAINS`: comma-separated retrieval allowlist
- `ORCHID_RETRIEVAL_MAX_BYTES_PER_PAGE`: per-page byte budget for retrieval safety
- `ORCHID_ENABLE_CHECKPOINTS`: enable file-backed LangGraph checkpoints
- `ORCHID_ENABLE_CHROMA`: enable Chroma evidence persistence
- `ORCHID_ENABLE_MEMORY_RECALL`: enable evaluator-side Chroma memory recall
- `ORCHID_MEMORY_RECALL_LIMIT`: max recalled evidence items per evaluation
- `ORCHID_MEMORY_SIMILARITY_THRESHOLD`: upper distance bound for recalled memory
- `ORCHID_MEMORY_CURRENT_EVIDENCE_WEIGHT`: scoring weight for fresh evidence
- `ORCHID_MEMORY_PRIOR_EVIDENCE_WEIGHT`: scoring weight for recalled memory
- `ORCHID_CASSETTE_DIR`: cassette directory, default `data/cassettes`
- `ORCHID_CHECKPOINT_PATH`: checkpoint file path, default `data/checkpoints/checkpoints.pkl`
- `ORCHID_CHROMA_DIR`: Chroma directory, default `data/chroma`
- `ORCHID_OUTPUT_DIR`: report directory, default `outputs`
- `OPENROUTER_API_KEY`: required only for the OpenRouter backend

Retrieval safety defaults:

- live retrieval is disabled by default
- Google and YouTube domains are blocked by default
- fetches are limited by per-domain request caps, redirect caps, and byte caps
- larger documentation pages may need a scenario-specific `ORCHID_RETRIEVAL_MAX_BYTES_PER_PAGE` override
- Chroma memory recall does not replace safe retrieval; it only enriches evaluation with prior evidence

## Outputs

- reports: `outputs/*.md`
- cassettes: `data/cassettes/`
- checkpoints: `data/checkpoints/`
- Chroma persistence: `data/chroma/`

## Testing

```bash
make test
```

The suite keeps offline replay as the default path. Optional live smoke coverage exists for OpenRouter cassette capture and replay when explicitly enabled.

## Milestone Status

- M1: replayable synthetic end-to-end slice complete
- M2: durable checkpointing complete
- M3: Chroma persistence complete
- M4: OpenRouter live integration complete
- M5: grounded retrieval complete
- M6: provenance-aware evaluation and writing complete
- M7: operator surface and final hardening complete

See `IMPLEMENTATION_PLAN.md`, `PROGRESS.md`, and `demo/README.md` for the project narrative, status, and demo scenarios.
