# Demo Scenarios

This directory holds the scenario files used for repeatable Orchid demos.

For the common replay and live flows, use the repo entrypoints:

```bash
make demo
make demo-live
```

Override the scenario file or domain allowlist as needed:

```bash
make demo \
  SCENARIO_FILE=demo/github-copilot-cloud-agent-controls-2026-04-03.json \
  ALLOWED_DOMAINS=github.blog,docs.github.com
```

## Included Scenarios

- `github-copilot-cloud-agent-controls-2026-04-03.json`: bounded retrieval demo against official GitHub sources
- `anthropic-api-console-vs-consumer-plans-2026-04-04.json`: step A for populating Chroma-backed evidence memory
- `anthropic-api-console-vs-consumer-plans-memory-step-b-2026-04-04.json`: step B for replaying a related scenario with an incomplete fresh source set
- `scenario-template.json`: starting point for ad hoc topics

## Chroma Memory Demo

The Anthropic pair is the most useful demo of Orchid's current memory behavior.

Important detail:

- both scenario files share the same `scenario_id`
- that lets the second run recall prior evidence from Chroma

### Step A: Populate Memory

```bash
scripts/run_demo.sh \
  --scenario-file demo/anthropic-api-console-vs-consumer-plans-2026-04-04.json \
  --mode live \
  --output-dir outputs/anthropic-a \
  --chroma-dir data/chroma \
  --show-evidence-ledger
```

What this demonstrates:

- the run uses a bounded 3-page source set
- evidence is persisted into Chroma for the shared scenario ID
- the report is driven primarily by current evidence

### Step B: Replay With Incomplete Fresh Sources

```bash
scripts/run_demo.sh \
  --scenario-file demo/anthropic-api-console-vs-consumer-plans-memory-step-b-2026-04-04.json \
  --mode replay \
  --output-dir outputs/anthropic-b \
  --chroma-dir data/chroma \
  --show-evidence-ledger
```

What this demonstrates:

- the second run refreshes only part of the source set
- Orchid does not discover the missing page automatically
- the evaluator can recall prior evidence from Chroma for the same scenario
- the report should include memory-aware sections such as `## Memory Context`

Correct framing:

- Chroma here is bounded agent memory, not open-web retrieval
- this is a demo of evaluation continuity across runs, not autonomous discovery
