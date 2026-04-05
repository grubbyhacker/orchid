from pathlib import Path

import pytest

from orchid.config import AppRuntimeConfig
from orchid.providers.adapters import (
    OpenRouterConfigurationError,
    ProviderBackend,
    build_provider_bundle,
)


def test_app_runtime_config_from_env_uses_safe_defaults(
    monkeypatch,
) -> None:
    monkeypatch.delenv("ORCHID_PROVIDER_BACKEND", raising=False)
    monkeypatch.delenv("ORCHID_ALLOW_LIVE_OPENROUTER", raising=False)
    monkeypatch.delenv("ORCHID_RECORD_OPENROUTER", raising=False)
    monkeypatch.delenv("ORCHID_CASSETTE_DIR", raising=False)
    monkeypatch.delenv("ORCHID_CHECKPOINT_PATH", raising=False)
    monkeypatch.delenv("ORCHID_CHROMA_DIR", raising=False)
    monkeypatch.delenv("ORCHID_OPENROUTER_SEARCH_MODEL", raising=False)
    monkeypatch.delenv("ORCHID_OPENROUTER_SEARCH_FALLBACK_MODELS", raising=False)
    monkeypatch.delenv("ORCHID_OPENROUTER_EVALUATE_MODEL", raising=False)
    monkeypatch.delenv("ORCHID_OPENROUTER_EVALUATE_FALLBACK_MODELS", raising=False)
    monkeypatch.delenv("ORCHID_ALLOW_LIVE_RETRIEVAL", raising=False)
    monkeypatch.delenv("ORCHID_RECORD_RETRIEVAL", raising=False)
    monkeypatch.delenv("ORCHID_RETRIEVAL_ALLOWED_DOMAINS", raising=False)
    monkeypatch.delenv("ORCHID_RETRIEVAL_BLOCKED_DOMAINS", raising=False)
    monkeypatch.delenv("ORCHID_ENABLE_MEMORY_RECALL", raising=False)
    monkeypatch.delenv("ORCHID_MEMORY_RECALL_LIMIT", raising=False)
    monkeypatch.delenv("ORCHID_MEMORY_SIMILARITY_THRESHOLD", raising=False)
    monkeypatch.delenv("ORCHID_MEMORY_CURRENT_EVIDENCE_WEIGHT", raising=False)
    monkeypatch.delenv("ORCHID_MEMORY_PRIOR_EVIDENCE_WEIGHT", raising=False)

    config = AppRuntimeConfig.from_env()

    assert config.provider.backend is ProviderBackend.SYNTHETIC
    assert config.execution.allow_live_openrouter is False
    assert config.execution.record_openrouter_cassettes is False
    assert config.execution.enable_checkpoints is True
    assert config.execution.enable_chroma is True
    assert config.execution.enable_memory_recall is True
    assert config.execution.memory_recall_limit == 3
    assert config.execution.memory_similarity_threshold == 0.3
    assert config.execution.memory_current_evidence_weight == 0.75
    assert config.execution.memory_prior_evidence_weight == 0.25
    assert config.storage.cassette_library_dir == Path("data/cassettes")
    assert config.storage.checkpoint_path == Path("data/checkpoints/checkpoints.pkl")
    assert config.storage.chroma_dir == Path("data/chroma")
    assert config.storage.output_dir == Path("outputs")
    assert config.provider.search_route.primary_model == "google/gemma-3-27b-it:free"
    assert config.provider.search_route.fallback_models == (
        "google/gemini-3.1-flash-lite-preview",
    )
    assert config.provider.retrieval_policy.allow_live_requests is False
    assert "google.com" in config.provider.retrieval_policy.blocked_domains
    assert "youtube.com" in config.provider.retrieval_policy.blocked_domains


def test_app_runtime_config_from_env_reads_provider_and_storage_overrides(
    monkeypatch,
) -> None:
    monkeypatch.setenv("ORCHID_PROVIDER_BACKEND", "retrieval")
    monkeypatch.setenv("ORCHID_ALLOW_LIVE_OPENROUTER", "true")
    monkeypatch.setenv("ORCHID_RECORD_OPENROUTER", "true")
    monkeypatch.setenv("ORCHID_ALLOW_LIVE_RETRIEVAL", "true")
    monkeypatch.setenv("ORCHID_RECORD_RETRIEVAL", "true")
    monkeypatch.setenv("ORCHID_RETRIEVAL_ALLOWED_DOMAINS", "docs.python.org,developer.mozilla.org")
    monkeypatch.setenv("ORCHID_RETRIEVAL_BLOCKED_DOMAINS", "google.com,youtube.com")
    monkeypatch.setenv("ORCHID_RETRIEVAL_MAX_REQUESTS_PER_DOMAIN", "1")
    monkeypatch.setenv("ORCHID_RETRIEVAL_MIN_INTERVAL_SECONDS", "3.5")
    monkeypatch.setenv("ORCHID_RETRIEVAL_MAX_PAGES_PER_RUN", "2")
    monkeypatch.setenv("ORCHID_RETRIEVAL_MAX_REDIRECTS", "1")
    monkeypatch.setenv("ORCHID_RETRIEVAL_MAX_BYTES_PER_PAGE", "4096")
    monkeypatch.setenv("ORCHID_PROVIDER_MAX_ATTEMPTS", "1")
    monkeypatch.setenv("ORCHID_PROVIDER_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("ORCHID_ENABLE_CHECKPOINTS", "false")
    monkeypatch.setenv("ORCHID_ENABLE_CHROMA", "false")
    monkeypatch.setenv("ORCHID_ENABLE_MEMORY_RECALL", "false")
    monkeypatch.setenv("ORCHID_MEMORY_RECALL_LIMIT", "5")
    monkeypatch.setenv("ORCHID_MEMORY_SIMILARITY_THRESHOLD", "0.15")
    monkeypatch.setenv("ORCHID_MEMORY_CURRENT_EVIDENCE_WEIGHT", "0.8")
    monkeypatch.setenv("ORCHID_MEMORY_PRIOR_EVIDENCE_WEIGHT", "0.2")
    monkeypatch.setenv("ORCHID_CASSETTE_DIR", "/tmp/cassettes")
    monkeypatch.setenv("ORCHID_CHECKPOINT_PATH", "/tmp/checkpoints.pkl")
    monkeypatch.setenv("ORCHID_CHROMA_DIR", "/tmp/chroma")
    monkeypatch.setenv("ORCHID_OUTPUT_DIR", "/tmp/outputs")
    monkeypatch.setenv("ORCHID_OPENROUTER_SEARCH_MODEL", "primary-search")
    monkeypatch.setenv("ORCHID_OPENROUTER_SEARCH_FALLBACK_MODELS", "fallback-a,fallback-b")
    monkeypatch.setenv("ORCHID_OPENROUTER_EVALUATE_MODEL", "primary-evaluate")
    monkeypatch.setenv("ORCHID_OPENROUTER_EVALUATE_FALLBACK_MODELS", "fallback-c")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")

    config = AppRuntimeConfig.from_env()
    openrouter_config = config.provider.build_openrouter_config(
        execution=config.execution
    )

    assert config.provider.backend is ProviderBackend.RETRIEVAL
    assert config.execution.allow_live_openrouter is True
    assert config.execution.record_openrouter_cassettes is True
    assert config.execution.enable_checkpoints is False
    assert config.execution.enable_chroma is False
    assert config.execution.enable_memory_recall is False
    assert config.execution.retry_policy.max_attempts == 1
    assert config.execution.retry_policy.timeout_seconds == 12.5
    assert config.execution.memory_recall_limit == 5
    assert config.execution.memory_similarity_threshold == 0.15
    assert config.execution.memory_current_evidence_weight == 0.8
    assert config.execution.memory_prior_evidence_weight == 0.2
    assert config.storage.cassette_library_dir == Path("/tmp/cassettes")
    assert config.storage.checkpoint_path == Path("/tmp/checkpoints.pkl")
    assert config.storage.chroma_dir == Path("/tmp/chroma")
    assert config.storage.output_dir == Path("/tmp/outputs")
    assert config.provider.search_route.primary_model == "primary-search"
    assert config.provider.search_route.fallback_models == ("fallback-a", "fallback-b")
    assert config.provider.evaluate_route.primary_model == "primary-evaluate"
    assert config.provider.evaluate_route.fallback_models == ("fallback-c",)
    assert config.provider.retrieval_policy.allow_live_requests is True
    assert config.provider.retrieval_policy.record_mode == "once"
    assert config.provider.retrieval_policy.allowed_domains == (
        "docs.python.org",
        "developer.mozilla.org",
    )
    assert config.provider.retrieval_policy.blocked_domains == (
        "google.com",
        "youtube.com",
    )
    assert config.provider.retrieval_policy.max_requests_per_domain == 1
    assert config.provider.retrieval_policy.min_interval_seconds == 3.5
    assert config.provider.retrieval_policy.max_pages_per_run == 2
    assert config.provider.retrieval_policy.max_redirects == 1
    assert config.provider.retrieval_policy.max_bytes_per_page == 4096
    assert openrouter_config.record_mode == "once"
    assert openrouter_config.allow_live_requests is True


def test_build_provider_bundle_accepts_runtime_config(monkeypatch) -> None:
    monkeypatch.setenv("ORCHID_PROVIDER_BACKEND", "synthetic")

    bundle = build_provider_bundle(runtime_config=AppRuntimeConfig.from_env())

    assert bundle.backend is ProviderBackend.SYNTHETIC


def test_openrouter_runtime_config_requires_api_key(monkeypatch) -> None:
    monkeypatch.setenv("ORCHID_PROVIDER_BACKEND", "openrouter")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(OpenRouterConfigurationError):
        build_provider_bundle(runtime_config=AppRuntimeConfig.from_env())


def test_openrouter_runtime_config_rejects_placeholder_api_key(monkeypatch) -> None:
    monkeypatch.setenv("ORCHID_PROVIDER_BACKEND", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "...")

    with pytest.raises(OpenRouterConfigurationError) as exc_info:
        build_provider_bundle(runtime_config=AppRuntimeConfig.from_env())

    assert "placeholder value" in str(exc_info.value)
