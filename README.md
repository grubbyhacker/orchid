# Orchid

Constraint-aware research agent PoC focused on explicit state, replay-first execution, and traceable Markdown output.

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

## Execution Modes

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

For repeated experimentation, use the repo wrapper instead of rebuilding the retrieval command by hand:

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

Start from [scenario-template.json](/home/roger/src/orchid/demo/scenario-template.json#L1) for ad hoc topics.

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
PYTHONPATH=src pytest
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

See [IMPLEMENTATION_PLAN.md](/home/roger/src/orchid/IMPLEMENTATION_PLAN.md), [PROGRESS.md](/home/roger/src/orchid/PROGRESS.md), and [DEMO.md](/home/roger/src/orchid/DEMO.md) for the project narrative and demo flow.
