from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from orchid.providers.adapters import (
    OpenRouterConfig,
    OpenRouterConfigurationError,
    OpenRouterModelRoute,
    ProviderBackend,
    RetrievalSafetyPolicy,
    RetryPolicy,
)


def _read_bool(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _read_csv_env(name: str) -> tuple[str, ...]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _looks_like_placeholder_secret(value: str) -> bool:
    normalized = value.strip().lower()
    return normalized in {"...", "your-api-key", "replace-me", "changeme", "example"}


@dataclass(frozen=True, slots=True)
class StorageRuntimeConfig:
    cassette_library_dir: Path = Path("data/cassettes")
    checkpoint_path: Path = Path("data/checkpoints/checkpoints.pkl")
    chroma_dir: Path = Path("data/chroma")
    output_dir: Path = Path("outputs")


@dataclass(frozen=True, slots=True)
class ExecutionRuntimeConfig:
    retry_policy: RetryPolicy = RetryPolicy()
    allow_live_openrouter: bool = False
    record_openrouter_cassettes: bool = False
    enable_checkpoints: bool = True
    enable_chroma: bool = True
    enable_memory_recall: bool = True
    memory_recall_limit: int = 3
    memory_similarity_threshold: float = 0.3
    memory_current_evidence_weight: float = 0.75
    memory_prior_evidence_weight: float = 0.25


@dataclass(frozen=True, slots=True)
class ProviderRuntimeConfig:
    backend: ProviderBackend = ProviderBackend.SYNTHETIC
    search_route: OpenRouterModelRoute = OpenRouterModelRoute()
    evaluate_route: OpenRouterModelRoute = OpenRouterModelRoute()
    retrieval_policy: RetrievalSafetyPolicy = RetrievalSafetyPolicy()
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1/chat/completions"
    openrouter_app_name: str = "orchid"
    openrouter_referer: str | None = None

    def build_openrouter_config(
        self,
        *,
        execution: ExecutionRuntimeConfig,
    ) -> OpenRouterConfig:
        api_key = (self.openrouter_api_key or os.getenv("OPENROUTER_API_KEY", "")).strip()
        if not api_key:
            raise OpenRouterConfigurationError(
                "OPENROUTER_API_KEY is required for the OpenRouter backend."
            )
        if _looks_like_placeholder_secret(api_key):
            raise OpenRouterConfigurationError(
                "OPENROUTER_API_KEY looks like a placeholder value. "
                "Set it to a real OpenRouter key before using the OpenRouter backend."
            )
        return OpenRouterConfig(
            api_key=api_key,
            search_route=self.search_route,
            evaluate_route=self.evaluate_route,
            base_url=self.openrouter_base_url,
            app_name=self.openrouter_app_name,
            referer=self.openrouter_referer,
            record_mode="once" if execution.record_openrouter_cassettes else "none",
            allow_live_requests=execution.allow_live_openrouter,
        )


@dataclass(frozen=True, slots=True)
class AppRuntimeConfig:
    provider: ProviderRuntimeConfig = ProviderRuntimeConfig()
    execution: ExecutionRuntimeConfig = ExecutionRuntimeConfig()
    storage: StorageRuntimeConfig = StorageRuntimeConfig()

    @classmethod
    def from_env(cls) -> AppRuntimeConfig:
        return cls(
            provider=ProviderRuntimeConfig(
                backend=ProviderBackend(os.getenv("ORCHID_PROVIDER_BACKEND", "synthetic")),
                search_route=OpenRouterModelRoute(
                    primary_model=os.getenv(
                        "ORCHID_OPENROUTER_SEARCH_MODEL",
                        OpenRouterModelRoute().primary_model,
                    ),
                    fallback_models=_read_csv_env("ORCHID_OPENROUTER_SEARCH_FALLBACK_MODELS")
                    or OpenRouterModelRoute().fallback_models,
                ),
                evaluate_route=OpenRouterModelRoute(
                    primary_model=os.getenv(
                        "ORCHID_OPENROUTER_EVALUATE_MODEL",
                        OpenRouterModelRoute().primary_model,
                    ),
                    fallback_models=_read_csv_env(
                    "ORCHID_OPENROUTER_EVALUATE_FALLBACK_MODELS"
                    )
                    or OpenRouterModelRoute().fallback_models,
                ),
                retrieval_policy=RetrievalSafetyPolicy(
                    allow_live_requests=_read_bool(
                        "ORCHID_ALLOW_LIVE_RETRIEVAL",
                        default=False,
                    ),
                    record_mode="once"
                    if _read_bool("ORCHID_RECORD_RETRIEVAL", default=False)
                    else "none",
                    allowed_domains=_read_csv_env("ORCHID_RETRIEVAL_ALLOWED_DOMAINS"),
                    blocked_domains=_read_csv_env("ORCHID_RETRIEVAL_BLOCKED_DOMAINS")
                    or RetrievalSafetyPolicy().blocked_domains,
                    user_agent=os.getenv(
                        "ORCHID_RETRIEVAL_USER_AGENT",
                        RetrievalSafetyPolicy().user_agent,
                    ),
                    max_requests_per_domain=int(
                        os.getenv("ORCHID_RETRIEVAL_MAX_REQUESTS_PER_DOMAIN", "2")
                    ),
                    min_interval_seconds=float(
                        os.getenv("ORCHID_RETRIEVAL_MIN_INTERVAL_SECONDS", "2.0")
                    ),
                    max_pages_per_run=int(
                        os.getenv("ORCHID_RETRIEVAL_MAX_PAGES_PER_RUN", "3")
                    ),
                    max_redirects=int(
                        os.getenv("ORCHID_RETRIEVAL_MAX_REDIRECTS", "3")
                    ),
                    max_bytes_per_page=int(
                        os.getenv("ORCHID_RETRIEVAL_MAX_BYTES_PER_PAGE", "250000")
                    ),
                ),
                openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
                openrouter_base_url=os.getenv(
                    "OPENROUTER_BASE_URL",
                    "https://openrouter.ai/api/v1/chat/completions",
                ),
                openrouter_app_name=os.getenv("ORCHID_OPENROUTER_APP_NAME", "orchid"),
                openrouter_referer=os.getenv("OPENROUTER_REFERER"),
            ),
            execution=ExecutionRuntimeConfig(
                retry_policy=RetryPolicy(
                    max_attempts=int(os.getenv("ORCHID_PROVIDER_MAX_ATTEMPTS", "2")),
                    timeout_seconds=float(
                        os.getenv("ORCHID_PROVIDER_TIMEOUT_SECONDS", "5.0")
                    ),
                ),
                allow_live_openrouter=_read_bool(
                    "ORCHID_ALLOW_LIVE_OPENROUTER",
                    default=False,
                ),
                record_openrouter_cassettes=_read_bool(
                    "ORCHID_RECORD_OPENROUTER",
                    default=False,
                ),
                enable_checkpoints=_read_bool(
                    "ORCHID_ENABLE_CHECKPOINTS",
                    default=True,
                ),
                enable_chroma=_read_bool(
                    "ORCHID_ENABLE_CHROMA",
                    default=True,
                ),
                enable_memory_recall=_read_bool(
                    "ORCHID_ENABLE_MEMORY_RECALL",
                    default=True,
                ),
                memory_recall_limit=int(
                    os.getenv("ORCHID_MEMORY_RECALL_LIMIT", "3")
                ),
                memory_similarity_threshold=float(
                    os.getenv("ORCHID_MEMORY_SIMILARITY_THRESHOLD", "0.3")
                ),
                memory_current_evidence_weight=float(
                    os.getenv("ORCHID_MEMORY_CURRENT_EVIDENCE_WEIGHT", "0.75")
                ),
                memory_prior_evidence_weight=float(
                    os.getenv("ORCHID_MEMORY_PRIOR_EVIDENCE_WEIGHT", "0.25")
                ),
            ),
            storage=StorageRuntimeConfig(
                cassette_library_dir=Path(
                    os.getenv("ORCHID_CASSETTE_DIR", "data/cassettes")
                ),
                checkpoint_path=Path(
                    os.getenv(
                        "ORCHID_CHECKPOINT_PATH",
                        "data/checkpoints/checkpoints.pkl",
                    )
                ),
                chroma_dir=Path(os.getenv("ORCHID_CHROMA_DIR", "data/chroma")),
                output_dir=Path(os.getenv("ORCHID_OUTPUT_DIR", "outputs")),
            ),
        )
