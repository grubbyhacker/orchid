.PHONY: help test demo demo-live clean

PYTHONPATH ?= src
SCENARIO_FILE ?= demo/github-copilot-cloud-agent-controls-2026-04-03.json
LIVE_SCENARIO_FILE ?= demo/scenario-template.json
ALLOWED_DOMAINS ?= github.blog,docs.github.com
LIVE_ALLOWED_DOMAINS ?= example.com,docs.example.com

help:
	@printf "Available targets:\n"
	@printf "  make test                       Run the test suite\n"
	@printf "  make demo                       Run the replay demo wrapper\n"
	@printf "  make demo-live                  Run the live demo wrapper\n"
	@printf "  make clean                      Remove local outputs and persisted state\n"
	@printf "\n"
	@printf "Override variables as needed, for example:\n"
	@printf "  make demo SCENARIO_FILE=demo/my-topic.json ALLOWED_DOMAINS=example.com\n"
	@printf "  make demo-live LIVE_SCENARIO_FILE=demo/my-topic.json LIVE_ALLOWED_DOMAINS=example.com\n"

test:
	PYTHONPATH=$(PYTHONPATH) pytest

demo:
	scripts/run_demo.sh \
		--scenario-file "$(SCENARIO_FILE)" \
		--allowed-domains "$(ALLOWED_DOMAINS)" \
		--show-evidence-ledger

demo-live:
	scripts/run_demo.sh \
		--scenario-file "$(LIVE_SCENARIO_FILE)" \
		--mode live \
		--allowed-domains "$(LIVE_ALLOWED_DOMAINS)" \
		--verbose-retrieval \
		--show-evidence-ledger

clean:
	rm -rf outputs data/checkpoints data/chroma
