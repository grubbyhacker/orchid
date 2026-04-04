from pathlib import Path

import pytest

from orchid.providers.adapters import (
    ProviderBackend,
    ProviderReplayError,
    RetryPolicy,
    build_provider_bundle,
)
from orchid.research.contracts import EvaluationStatus, SearchRequest, build_synthetic_failure_then_refine_scenario


CASSETTE_DIR = Path("data/cassettes")


def test_provider_bundle_builds_synthetic_backend() -> None:
    bundle = build_provider_bundle(
        backend=ProviderBackend.SYNTHETIC,
        cassette_library_dir=CASSETTE_DIR,
    )

    assert bundle.backend is ProviderBackend.SYNTHETIC
    assert bundle.search is not None
    assert bundle.evaluate is not None


def test_synthetic_search_provider_replays_manual_cassette() -> None:
    scenario = build_synthetic_failure_then_refine_scenario()
    bundle = build_provider_bundle(
        backend=ProviderBackend.SYNTHETIC,
        cassette_library_dir=CASSETTE_DIR,
    )

    evidence = bundle.search.search(
        SearchRequest(
            scenario_id=scenario.scenario_id,
            objective=scenario.objective,
            query_text=scenario.initial_query,
            constraints=scenario.base_constraints,
            iteration=0,
        )
    )

    assert len(evidence) == 1
    assert evidence[0].evidence_id == "ev-0"
    assert evidence[0].supports_constraints == ("identify the bottleneck",)


def test_synthetic_evaluate_provider_replays_manual_cassette() -> None:
    scenario = build_synthetic_failure_then_refine_scenario()
    bundle = build_provider_bundle(
        backend=ProviderBackend.SYNTHETIC,
        cassette_library_dir=CASSETTE_DIR,
    )

    evidence = bundle.search.search(
        SearchRequest(
            scenario_id=scenario.scenario_id,
            objective=scenario.objective,
            query_text=scenario.initial_query,
            constraints=scenario.base_constraints,
            iteration=0,
        )
    )
    evaluation = bundle.evaluate.evaluate(
        objective=scenario.objective,
        evidence=evidence,
        active_constraints=scenario.base_constraints,
        iteration=0,
    )

    assert evaluation.status is EvaluationStatus.REFINE
    assert evaluation.next_query_hint == (
        "add mitigation details and concrete resolution evidence"
    )


def test_replay_transport_fails_fast_when_cassette_is_missing() -> None:
    bundle = build_provider_bundle(
        backend=ProviderBackend.SYNTHETIC,
        cassette_library_dir=CASSETTE_DIR,
        retry_policy=RetryPolicy(max_attempts=2, timeout_seconds=0.1),
    )

    with pytest.raises(ProviderReplayError) as exc_info:
        bundle.search.search(
            SearchRequest(
                scenario_id="missing-scenario",
                objective="No cassette exists for this request.",
                query_text="missing query",
                constraints=("constraint-a",),
                iteration=99,
            )
        )

    assert "2 attempts" in str(exc_info.value)
