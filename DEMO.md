# Milestone 5 Demo

This repo now supports a simple "grounding vs. hallucination" comparison using the same scenario file across two backends:

- `openrouter`: model-generated evidence without web retrieval
- `retrieval`: source-backed evidence from explicit seed URLs, with replay-first fetches

## Recommended Demo Topic

Use the scenario in `demo/github-copilot-cloud-agent-controls-2026-04-03.json`.

If you want to experiment with your own topic, copy `demo/scenario-template.json` and replace:

- `scenario_id`
- `objective`
- `base_constraints`
- `seed_urls`

For repeatable operator usage, prefer `scripts/run_demo.sh` over hand-assembling the environment each time.

Why this topic works:

- it is recent enough that grounded retrieval matters
- it is technical and specific rather than generic news
- it can be sourced from official GitHub properties
- it avoids Google and YouTube entirely

Seed URLs in that scenario:

- `https://github.blog/changelog/2026-04-03-organization-runner-controls-for-copilot-cloud-agent`
- `https://github.blog/changelog/2026-04-03-organization-firewall-settings-for-copilot-cloud-agent`
- `https://docs.github.com/copilot/how-tos/administer-copilot/manage-for-organization/configure-runner-for-coding-agent`

## Step 1: Abridged Run

This shows the pre-grounding style: the model invents plausible evidence instead of retrieving real sources.

```bash
ORCHID_PROVIDER_BACKEND=openrouter \
ORCHID_ALLOW_LIVE_OPENROUTER=true \
ORCHID_RECORD_OPENROUTER=true \
OPENROUTER_API_KEY=... \
PYTHONPATH=src python3 -m orchid.main \
  --scenario-file demo/github-copilot-cloud-agent-controls-2026-04-03.json \
  --show-evidence-ledger
```

What to point out:

- evidence items will look coherent
- source URIs will be `openrouter://...`
- there will be no real URL provenance

Shortcut for the retrieval path:

```bash
scripts/run_demo.sh \
  --scenario-file demo/github-copilot-cloud-agent-controls-2026-04-03.json \
  --allowed-domains github.blog,docs.github.com \
  --show-evidence-ledger
```

## Step 2: Grounded Live Retrieval

This hits only the explicit seed URLs and respects the local retrieval policy.

```bash
ORCHID_PROVIDER_BACKEND=retrieval \
ORCHID_ALLOW_LIVE_RETRIEVAL=true \
ORCHID_RECORD_RETRIEVAL=true \
ORCHID_RETRIEVAL_ALLOWED_DOMAINS=github.blog,docs.github.com \
ORCHID_RETRIEVAL_MIN_INTERVAL_SECONDS=2.0 \
ORCHID_RETRIEVAL_MAX_REQUESTS_PER_DOMAIN=2 \
ORCHID_RETRIEVAL_MAX_BYTES_PER_PAGE=600000 \
PYTHONPATH=src python3 -m orchid.main \
  --scenario-file demo/github-copilot-cloud-agent-controls-2026-04-03.json \
  --verbose-retrieval \
  --show-evidence-ledger
```

What to point out:

- console logs should show `retrieval record fetch ...` on first capture
- the seed URLs are official GitHub sources
- the evidence ledger prints real URLs, domains, and retrieval timestamps
- this demo scenario uses literal source-backed constraint phrases so the retrieval matcher can terminate without runaway refinement

## Step 3: Offline Replay

Run the same retrieval command again, but disable live traffic and recording:

```bash
ORCHID_PROVIDER_BACKEND=retrieval \
ORCHID_ALLOW_LIVE_RETRIEVAL=false \
ORCHID_RECORD_RETRIEVAL=false \
ORCHID_RETRIEVAL_ALLOWED_DOMAINS=github.blog,docs.github.com \
ORCHID_RETRIEVAL_MAX_BYTES_PER_PAGE=600000 \
PYTHONPATH=src python3 -m orchid.main \
  --scenario-file demo/github-copilot-cloud-agent-controls-2026-04-03.json \
  --verbose-retrieval \
  --show-evidence-ledger
```

What to point out:

- console logs should show `retrieval replay fetch ...`
- the run should complete from local cassettes
- the evidence ledger should still show the grounded URLs

## Safety Notes

- live retrieval is opt-in
- retrieval is seed-URL-first, not open-web crawling
- Google and YouTube are blocked by default in the retrieval policy
- rate-limit or challenge responses fail closed
- the GitHub Docs page in this scenario requires a higher byte cap than the global default

## Chroma Memory Demo

The Anthropic support-doc scenario is a good way to show what Chroma does in Orchid today.

Use these two scenario files:

- `demo/anthropic-api-console-vs-consumer-plans-2026-04-04.json`
- `demo/anthropic-api-console-vs-consumer-plans-memory-step-b-2026-04-04.json`

Important detail:

- both files share the same `scenario_id`
- that allows the second run to recall prior evidence from Chroma

### Step A: Populate Memory With The Full Source Set

```bash
scripts/run_demo.sh \
  --scenario-file demo/anthropic-api-console-vs-consumer-plans-2026-04-04.json \
  --mode live \
  --output-dir outputs/anthropic-a \
  --chroma-dir data/chroma \
  --show-evidence-ledger
```

What to point out:

- this run uses the full 3-page bounded source set
- evidence is persisted into Chroma for the shared scenario ID
- the report should primarily reflect current evidence

### Step B: Run A Related Scenario With An Incomplete Fresh Source Set

```bash
scripts/run_demo.sh \
  --scenario-file demo/anthropic-api-console-vs-consumer-plans-memory-step-b-2026-04-04.json \
  --mode replay \
  --output-dir outputs/anthropic-b \
  --chroma-dir data/chroma \
  --show-evidence-ledger
```

What to point out:

- this run only refreshes 2 of the 3 pages
- Orchid does not discover the missing page automatically
- instead, the evaluator can recall prior evidence from Chroma for the same scenario
- the report should now show memory-aware sections such as `## Memory Context` and `## Memory-Supported Findings`
- referenced evidence may be labeled with `Origin=memory`

### Correct Framing

- Chroma here is bounded agent memory, not open-web retrieval
- the second run benefits from prior scenario evidence, but Orchid still depends on operator-defined source sets
- this is a good demo of durable memory and evaluation continuity, not autonomous discovery
