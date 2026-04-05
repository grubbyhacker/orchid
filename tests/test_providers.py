import os
from pathlib import Path

import pytest

from orchid.providers.adapters import (
    OpenRouterConfig,
    OpenRouterConfigurationError,
    OpenRouterModelRoute,
    OpenRouterRateLimitError,
    OpenRouterResponseError,
    ProviderBackend,
    ProviderReplayError,
    RetrievalPolicyError,
    RetrievalResponseError,
    RetrievalSafetyPolicy,
    RetryPolicy,
    _build_openrouter_request,
    _parse_response_content_as_json,
    build_provider_bundle,
)
from orchid.config import AppRuntimeConfig, ProviderRuntimeConfig, ExecutionRuntimeConfig, StorageRuntimeConfig
from orchid.research.contracts import (
    EvaluationStatus,
    EvidenceRecord,
    MemoryHit,
    ResearchScenario,
    SearchRequest,
    build_synthetic_failure_then_refine_scenario,
)


CASSETTE_DIR = Path("data/cassettes")
LIVE_RECORD_ENV = "ORCHID_RECORD_OPENROUTER"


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
        scenario_id=scenario.scenario_id,
        objective=scenario.objective,
        evidence=evidence,
        active_constraints=scenario.base_constraints,
        iteration=0,
    )

    assert evaluation.status is EvaluationStatus.REFINE
    assert evaluation.next_query_hint == (
        "add mitigation details and concrete resolution evidence"
    )
    assert evaluation.supported_findings[0].citations[0].evidence_id == "ev-0"
    assert evaluation.unresolved_gaps[0].constraint == (
        "include mitigation details and concrete resolution evidence"
    )
    assert evaluation.low_confidence_findings[0].citations[0].evidence_id == "ev-0"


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


def test_openrouter_config_reads_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")

    config = OpenRouterConfig.from_env()

    assert config.api_key == "test-openrouter-key"
    assert config.search_route.primary_model == "google/gemma-3-27b-it:free"
    assert config.evaluate_route.primary_model == "google/gemma-3-27b-it:free"
    assert config.search_route.fallback_models == ("google/gemini-3.1-flash-lite-preview",)
    assert config.evaluate_route.fallback_models == ("google/gemini-3.1-flash-lite-preview",)


def test_openrouter_config_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(OpenRouterConfigurationError):
        OpenRouterConfig.from_env()


def test_build_provider_bundle_builds_openrouter_backend() -> None:
    bundle = build_provider_bundle(
        backend=ProviderBackend.OPENROUTER,
        cassette_library_dir=CASSETTE_DIR,
        openrouter_config=OpenRouterConfig(api_key="test-key"),
    )

    assert bundle.backend is ProviderBackend.OPENROUTER
    assert bundle.search is not None
    assert bundle.evaluate is not None


def test_build_provider_bundle_builds_retrieval_backend_from_runtime_config() -> None:
    runtime_config = AppRuntimeConfig(
        provider=ProviderRuntimeConfig(
            backend=ProviderBackend.RETRIEVAL,
            retrieval_policy=RetrievalSafetyPolicy(
                allowed_domains=("allowed.source.test",),
                max_requests_per_domain=1,
                min_interval_seconds=0.0,
                max_pages_per_run=1,
            ),
        ),
        execution=ExecutionRuntimeConfig(
            retry_policy=RetryPolicy(max_attempts=1, timeout_seconds=0.1),
        ),
        storage=StorageRuntimeConfig(cassette_library_dir=CASSETTE_DIR),
    )

    bundle = build_provider_bundle(runtime_config=runtime_config)

    assert bundle.backend is ProviderBackend.RETRIEVAL
    assert bundle.search is not None
    assert bundle.evaluate is not None


def test_retrieval_search_provider_replays_safe_html_sources() -> None:
    scenario = _build_retrieval_scenario()
    runtime_config = AppRuntimeConfig(
        provider=ProviderRuntimeConfig(
            backend=ProviderBackend.RETRIEVAL,
            retrieval_policy=RetrievalSafetyPolicy(
                allowed_domains=("allowed.source.test",),
                max_requests_per_domain=2,
                min_interval_seconds=0.0,
                max_pages_per_run=2,
            ),
        ),
        execution=ExecutionRuntimeConfig(
            retry_policy=RetryPolicy(max_attempts=1, timeout_seconds=0.1),
        ),
        storage=StorageRuntimeConfig(cassette_library_dir=CASSETTE_DIR),
    )
    bundle = build_provider_bundle(runtime_config=runtime_config)

    evidence = bundle.search.search(
        SearchRequest(
            scenario_id=scenario.scenario_id,
            objective=scenario.objective,
            query_text=scenario.initial_query,
            constraints=scenario.base_constraints,
            iteration=0,
            seed_urls=scenario.seed_urls,
        )
    )

    assert len(evidence) == 2
    assert evidence[0].source_uri == "https://allowed.source.test/page-one"
    assert evidence[0].source_domain == "allowed.source.test"
    assert evidence[0].retrieved_at is not None
    assert "identify the bottleneck" in evidence[0].supports_constraints
    assert "show why the first pass is insufficient" in evidence[1].supports_constraints


def test_retrieval_evaluator_returns_source_backed_findings() -> None:
    scenario = _build_retrieval_scenario()
    runtime_config = AppRuntimeConfig(
        provider=ProviderRuntimeConfig(
            backend=ProviderBackend.RETRIEVAL,
            retrieval_policy=RetrievalSafetyPolicy(
                allowed_domains=("allowed.source.test",),
                max_requests_per_domain=2,
                min_interval_seconds=0.0,
                max_pages_per_run=2,
            ),
        ),
        execution=ExecutionRuntimeConfig(
            retry_policy=RetryPolicy(max_attempts=1, timeout_seconds=0.1),
        ),
        storage=StorageRuntimeConfig(cassette_library_dir=CASSETTE_DIR),
    )
    bundle = build_provider_bundle(runtime_config=runtime_config)
    evidence = bundle.search.search(
        SearchRequest(
            scenario_id=scenario.scenario_id,
            objective=scenario.objective,
            query_text=scenario.initial_query,
            constraints=scenario.base_constraints,
            iteration=0,
            seed_urls=scenario.seed_urls,
        )
    )

    evaluation = bundle.evaluate.evaluate(
        scenario_id=scenario.scenario_id,
        objective=scenario.objective,
        evidence=evidence,
        active_constraints=scenario.base_constraints,
        iteration=0,
    )

    assert evaluation.status is EvaluationStatus.PASS
    assert evaluation.supported_findings
    assert {
        citation.evidence_id
        for finding in evaluation.supported_findings
        for citation in finding.citations
    } == {"retrieval-0-0", "retrieval-0-1"}
    assert evaluation.unresolved_gaps == ()


def test_retrieval_evaluator_can_finalize_with_strong_recalled_memory() -> None:
    runtime_config = AppRuntimeConfig(
        provider=ProviderRuntimeConfig(backend=ProviderBackend.RETRIEVAL),
        execution=ExecutionRuntimeConfig(
            memory_current_evidence_weight=0.75,
            memory_prior_evidence_weight=0.25,
        ),
        storage=StorageRuntimeConfig(cassette_library_dir=CASSETTE_DIR),
    )
    bundle = build_provider_bundle(runtime_config=runtime_config)
    current_evidence = [
        EvidenceRecord(
            evidence_id="retrieval-live-0",
            title="Runner controls source",
            summary="GitHub introduced organization runner controls.",
            source_uri="https://github.blog/example-runner",
            supports_constraints=("organization runner controls",),
            quality_score=0.9,
        )
    ]
    recalled_memory = [
        MemoryHit(
            evidence=EvidenceRecord(
                evidence_id="memory-0",
                title="Firewall settings source",
                summary="GitHub introduced organization firewall settings.",
                source_uri="https://github.blog/example-firewall",
                supports_constraints=("organization firewall settings",),
                quality_score=0.95,
            ),
            distance=0.0,
            source_iteration=0,
            source_query="earlier query",
        )
    ]

    evaluation = bundle.evaluate.evaluate(
        scenario_id="memory-aware-demo",
        objective="Explain GitHub cloud agent changes.",
        evidence=current_evidence,
        memory_hits=recalled_memory,
        active_constraints=(
            "organization runner controls",
            "organization firewall settings",
        ),
        iteration=1,
    )

    assert evaluation.status is EvaluationStatus.PASS
    assert evaluation.memory_findings
    assert evaluation.memory_summary is not None
    assert evaluation.memory_findings[0].citations[0].evidence_id == "memory-0"


def test_retrieval_evaluator_marks_weak_memory_as_gap() -> None:
    runtime_config = AppRuntimeConfig(
        provider=ProviderRuntimeConfig(backend=ProviderBackend.RETRIEVAL),
        execution=ExecutionRuntimeConfig(),
        storage=StorageRuntimeConfig(cassette_library_dir=CASSETTE_DIR),
    )
    bundle = build_provider_bundle(runtime_config=runtime_config)
    recalled_memory = [
        MemoryHit(
            evidence=EvidenceRecord(
                evidence_id="memory-weak",
                title="Weak prior source",
                summary="Some prior notes mention firewall settings without much detail.",
                source_uri="https://example.test/memory",
                supports_constraints=("organization firewall settings",),
                quality_score=0.5,
            ),
            distance=0.4,
            source_iteration=0,
            source_query="older query",
        )
    ]

    evaluation = bundle.evaluate.evaluate(
        scenario_id="memory-aware-demo",
        objective="Explain GitHub cloud agent changes.",
        evidence=[],
        memory_hits=recalled_memory,
        active_constraints=("organization firewall settings",),
        iteration=1,
    )

    assert evaluation.status is EvaluationStatus.REFINE
    assert evaluation.unresolved_gaps
    assert "Prior memory suggests partial support" in evaluation.unresolved_gaps[0].explanation


def test_retrieval_search_provider_blocks_disallowed_domains() -> None:
    runtime_config = AppRuntimeConfig(
        provider=ProviderRuntimeConfig(
            backend=ProviderBackend.RETRIEVAL,
            retrieval_policy=RetrievalSafetyPolicy(
                allowed_domains=("allowed.source.test",),
                blocked_domains=("google.com", "youtube.com"),
                max_requests_per_domain=1,
                min_interval_seconds=0.0,
            ),
        ),
        execution=ExecutionRuntimeConfig(
            retry_policy=RetryPolicy(max_attempts=1, timeout_seconds=0.1),
        ),
        storage=StorageRuntimeConfig(cassette_library_dir=CASSETTE_DIR),
    )
    bundle = build_provider_bundle(runtime_config=runtime_config)

    with pytest.raises(RetrievalPolicyError):
        bundle.search.search(
            SearchRequest(
                scenario_id="retrieval-safe-demo",
                objective="Test retrieval safety policy.",
                query_text="blocked",
                constraints=("identify the bottleneck",),
                iteration=0,
                seed_urls=("https://www.google.com/search?q=orchid",),
            )
        )


def test_retrieval_search_provider_enforces_per_domain_budget() -> None:
    scenario = _build_retrieval_scenario()
    runtime_config = AppRuntimeConfig(
        provider=ProviderRuntimeConfig(
            backend=ProviderBackend.RETRIEVAL,
            retrieval_policy=RetrievalSafetyPolicy(
                allowed_domains=("allowed.source.test",),
                max_requests_per_domain=1,
                min_interval_seconds=0.0,
                max_pages_per_run=2,
            ),
        ),
        execution=ExecutionRuntimeConfig(
            retry_policy=RetryPolicy(max_attempts=1, timeout_seconds=0.1),
        ),
        storage=StorageRuntimeConfig(cassette_library_dir=CASSETTE_DIR),
    )
    bundle = build_provider_bundle(runtime_config=runtime_config)

    with pytest.raises(RetrievalPolicyError):
        bundle.search.search(
            SearchRequest(
                scenario_id=scenario.scenario_id,
                objective=scenario.objective,
                query_text=scenario.initial_query,
                constraints=scenario.base_constraints,
                iteration=0,
                seed_urls=scenario.seed_urls,
            )
        )


def test_retrieval_search_provider_requires_matching_evidence() -> None:
    runtime_config = AppRuntimeConfig(
        provider=ProviderRuntimeConfig(
            backend=ProviderBackend.RETRIEVAL,
            retrieval_policy=RetrievalSafetyPolicy(
                allowed_domains=("allowed.source.test",),
                max_requests_per_domain=1,
                min_interval_seconds=0.0,
                max_pages_per_run=1,
            ),
        ),
        execution=ExecutionRuntimeConfig(
            retry_policy=RetryPolicy(max_attempts=1, timeout_seconds=0.1),
        ),
        storage=StorageRuntimeConfig(cassette_library_dir=CASSETTE_DIR),
    )
    bundle = build_provider_bundle(runtime_config=runtime_config)

    with pytest.raises(RetrievalResponseError):
        bundle.search.search(
            SearchRequest(
                scenario_id="retrieval-safe-demo",
                objective="No matching evidence should be found.",
                query_text="no match",
                constraints=("unrelated impossible constraint",),
                iteration=0,
                seed_urls=("https://allowed.source.test/page-one",),
            )
        )


def test_openrouter_request_includes_primary_and_fallback_models() -> None:
    request_body = _build_openrouter_request(
        route=OpenRouterModelRoute(
            primary_model="google/gemma-3-27b-it:free",
            fallback_models=("google/gemini-3.1-flash-lite-preview",),
        ),
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=100,
    )

    assert request_body["model"] == "google/gemma-3-27b-it:free"
    assert request_body["models"] == [
        "google/gemma-3-27b-it:free",
        "google/gemini-3.1-flash-lite-preview",
    ]
    assert request_body["temperature"] == 0


def test_openrouter_response_parser_extracts_json_from_code_fence() -> None:
    response = {
        "choices": [
            {
                "message": {
                    "content": '```json\n{"status":"pass","score":0.9,"rationale":"ok","missing_constraints":[],"next_query_hint":null}\n```'
                }
            }
        ]
    }

    payload = _parse_response_content_as_json(response)

    assert payload["status"] == "pass"
    assert payload["score"] == 0.9


def test_openrouter_response_parser_rejects_non_json_content() -> None:
    response = {
        "choices": [
            {
                "message": {
                    "content": "This is not JSON."
                }
            }
        ]
    }

    with pytest.raises(OpenRouterResponseError):
        _parse_response_content_as_json(response)


def test_openrouter_live_providers_replay_or_record_once() -> None:
    scenario = build_synthetic_failure_then_refine_scenario()
    search_cassette = CASSETTE_DIR / f"{scenario.scenario_id}/openrouter_search_iteration_0.yaml"
    evaluate_cassette = CASSETTE_DIR / f"{scenario.scenario_id}/openrouter_evaluate_iteration_0.yaml"
    should_record = os.getenv(LIVE_RECORD_ENV) == "1"
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    if should_record and not api_key:
        pytest.skip(f"{LIVE_RECORD_ENV}=1 requires OPENROUTER_API_KEY.")
    if should_record:
        _remove_file_if_present(search_cassette)
        _remove_file_if_present(evaluate_cassette)
    if not should_record and (not search_cassette.exists() or not evaluate_cassette.exists()):
        pytest.skip(
            "OpenRouter live fixtures are absent. Set "
            f"{LIVE_RECORD_ENV}=1 with OPENROUTER_API_KEY to record them once."
        )

    config = OpenRouterConfig(
        api_key=api_key or "test-openrouter-key",
        search_route=OpenRouterModelRoute(primary_model="google/gemma-3-27b-it:free"),
        evaluate_route=OpenRouterModelRoute(primary_model="google/gemma-3-27b-it:free"),
        record_mode="once" if should_record else "none",
    )
    bundle = build_provider_bundle(
        backend=ProviderBackend.OPENROUTER,
        cassette_library_dir=CASSETTE_DIR,
        retry_policy=RetryPolicy(max_attempts=1, timeout_seconds=20.0),
        openrouter_config=config,
    )

    try:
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
            scenario_id=scenario.scenario_id,
            objective=scenario.objective,
            evidence=evidence,
            active_constraints=scenario.base_constraints,
            iteration=0,
        )
    except OpenRouterRateLimitError as exc:
        _remove_file_if_present(search_cassette)
        _remove_file_if_present(evaluate_cassette)
        pytest.skip(f"OpenRouter rate-limited the live fixture capture: {exc}")

    assert evidence
    assert all(item.source_uri.startswith("openrouter://") for item in evidence)
    assert evaluation.status in {EvaluationStatus.PASS, EvaluationStatus.REFINE}


def _remove_file_if_present(path: Path) -> None:
    if path.exists():
        path.unlink()


def _build_retrieval_scenario() -> ResearchScenario:
    return ResearchScenario(
        scenario_id="retrieval-safe-demo",
        objective="Explain the safe retrieval bottleneck findings.",
        initial_query="Find grounded evidence about the safe retrieval bottleneck.",
        base_constraints=(
            "identify the bottleneck",
            "show why the first pass is insufficient",
        ),
        expected_refinement="include mitigation details and concrete resolution evidence",
        success_threshold=0.75,
        seed_urls=(
            "https://allowed.source.test/page-one",
            "https://allowed.source.test/page-two",
        ),
    )
