#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/run_demo.sh --scenario-file PATH [options]

Required:
  --scenario-file PATH         JSON scenario file for orchid.main

Options:
  --mode live|replay           Retrieval mode. Default: replay
  --allowed-domains CSV        Domain allowlist for retrieval. Default: derived from seed URLs
  --output-dir PATH            Report output directory. Default: outputs
  --checkpoint-path PATH       Checkpoint file path. Default: data/checkpoints/checkpoints.pkl
  --chroma-dir PATH            Chroma directory. Default: data/chroma
  --max-requests N             Max requests per domain. Default: 2x the seed URL count on the busiest domain
  --max-pages N                Max pages per run. Default: 3
  --max-bytes N                Max bytes per page. Default: 600000
  --min-interval SECONDS       Min interval between requests. Default: 2.0 for live, 0.0 for replay
  --no-checkpoints             Disable LangGraph checkpoint persistence
  --no-chroma                  Disable Chroma persistence and memory recall
  --no-memory-recall           Disable evaluator-side Chroma memory recall
  --show-evidence-ledger       Print final evidence ledger
  --verbose-retrieval          Enable retrieval transport logs
  --help                       Show this help

Examples:
  scripts/run_demo.sh \
    --scenario-file demo/github-copilot-cloud-agent-controls-2026-04-03.json \
    --allowed-domains github.blog,docs.github.com

  scripts/run_demo.sh \
    --scenario-file demo/my-topic.json \
    --mode live \
    --allowed-domains example.com,docs.example.com \
    --verbose-retrieval \
    --show-evidence-ledger
EOF
}

SCENARIO_FILE=""
MODE="replay"
ALLOWED_DOMAINS=""
OUTPUT_DIR="outputs"
CHECKPOINT_PATH="data/checkpoints/checkpoints.pkl"
CHROMA_DIR="data/chroma"
MAX_REQUESTS=""
MAX_PAGES="3"
MAX_BYTES="600000"
MIN_INTERVAL=""
ENABLE_CHECKPOINTS="true"
ENABLE_CHROMA="true"
ENABLE_MEMORY_RECALL="true"
SHOW_EVIDENCE_LEDGER="false"
VERBOSE_RETRIEVAL="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scenario-file)
      SCENARIO_FILE="${2:-}"
      shift 2
      ;;
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    --allowed-domains)
      ALLOWED_DOMAINS="${2:-}"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="${2:-}"
      shift 2
      ;;
    --checkpoint-path)
      CHECKPOINT_PATH="${2:-}"
      shift 2
      ;;
    --chroma-dir)
      CHROMA_DIR="${2:-}"
      shift 2
      ;;
    --max-requests)
      MAX_REQUESTS="${2:-}"
      shift 2
      ;;
    --max-pages)
      MAX_PAGES="${2:-}"
      shift 2
      ;;
    --max-bytes)
      MAX_BYTES="${2:-}"
      shift 2
      ;;
    --min-interval)
      MIN_INTERVAL="${2:-}"
      shift 2
      ;;
    --no-checkpoints)
      ENABLE_CHECKPOINTS="false"
      shift
      ;;
    --no-chroma)
      ENABLE_CHROMA="false"
      ENABLE_MEMORY_RECALL="false"
      shift
      ;;
    --no-memory-recall)
      ENABLE_MEMORY_RECALL="false"
      shift
      ;;
    --show-evidence-ledger)
      SHOW_EVIDENCE_LEDGER="true"
      shift
      ;;
    --verbose-retrieval)
      VERBOSE_RETRIEVAL="true"
      shift
      ;;
    --help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$SCENARIO_FILE" ]]; then
  echo "--scenario-file is required." >&2
  usage >&2
  exit 2
fi

if [[ ! -f "$SCENARIO_FILE" ]]; then
  echo "Scenario file not found: $SCENARIO_FILE" >&2
  exit 2
fi

if [[ "$MODE" != "live" && "$MODE" != "replay" ]]; then
  echo "--mode must be 'live' or 'replay'." >&2
  exit 2
fi

if [[ -z "$ALLOWED_DOMAINS" ]]; then
  ALLOWED_DOMAINS="$(python3 - "$SCENARIO_FILE" <<'PY'
import json
import sys
from urllib.parse import urlparse

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    payload = json.load(handle)

domains = []
for url in payload.get("seed_urls", []):
    domain = urlparse(url).netloc.strip().lower()
    if domain and domain not in domains:
        domains.append(domain)

print(",".join(domains))
PY
)"
fi

if [[ -z "$ALLOWED_DOMAINS" ]]; then
  echo "Could not derive allowed domains from scenario seed URLs." >&2
  exit 2
fi

if [[ -z "$MAX_REQUESTS" ]]; then
  MAX_REQUESTS="$(python3 - "$SCENARIO_FILE" <<'PY'
import json
import sys
from collections import Counter
from urllib.parse import urlparse

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    payload = json.load(handle)

counts = Counter()
for url in payload.get("seed_urls", []):
    domain = urlparse(url).netloc.strip().lower()
    if domain:
        counts[domain] += 1

print(max(max(counts.values(), default=1) * 2, 2))
PY
)"
fi

if [[ -z "$MIN_INTERVAL" ]]; then
  if [[ "$MODE" == "live" ]]; then
    MIN_INTERVAL="2.0"
  else
    MIN_INTERVAL="0.0"
  fi
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="${PYTHONPATH:-src}"
export ORCHID_PROVIDER_BACKEND="retrieval"
export ORCHID_ALLOW_LIVE_RETRIEVAL="$([[ "$MODE" == "live" ]] && echo true || echo false)"
export ORCHID_RECORD_RETRIEVAL="$([[ "$MODE" == "live" ]] && echo true || echo false)"
export ORCHID_RETRIEVAL_ALLOWED_DOMAINS="$ALLOWED_DOMAINS"
export ORCHID_RETRIEVAL_MAX_REQUESTS_PER_DOMAIN="$MAX_REQUESTS"
export ORCHID_RETRIEVAL_MAX_PAGES_PER_RUN="$MAX_PAGES"
export ORCHID_RETRIEVAL_MAX_BYTES_PER_PAGE="$MAX_BYTES"
export ORCHID_RETRIEVAL_MIN_INTERVAL_SECONDS="$MIN_INTERVAL"
export ORCHID_OUTPUT_DIR="$OUTPUT_DIR"
export ORCHID_CHECKPOINT_PATH="$CHECKPOINT_PATH"
export ORCHID_CHROMA_DIR="$CHROMA_DIR"
export ORCHID_ENABLE_CHECKPOINTS="$ENABLE_CHECKPOINTS"
export ORCHID_ENABLE_CHROMA="$ENABLE_CHROMA"
export ORCHID_ENABLE_MEMORY_RECALL="$ENABLE_MEMORY_RECALL"

CMD=(python3 -m orchid.main --scenario-file "$SCENARIO_FILE")
if [[ "$SHOW_EVIDENCE_LEDGER" == "true" ]]; then
  CMD+=(--show-evidence-ledger)
fi
if [[ "$VERBOSE_RETRIEVAL" == "true" ]]; then
  CMD+=(--verbose-retrieval)
fi

echo "orchid demo mode=$MODE scenario=$SCENARIO_FILE output_dir=$OUTPUT_DIR allowed_domains=$ALLOWED_DOMAINS max_requests=$MAX_REQUESTS"
"${CMD[@]}"
