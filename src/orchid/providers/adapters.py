from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import requests
import vcr

from orchid.providers.contracts import EvaluateProvider, SearchProvider
from orchid.research.contracts import (
    EvidenceCitation,
    EvidenceConflict,
    EvaluationResult,
    EvaluationStatus,
    EvidenceRecord,
    MemoryHit,
    ProvenanceFinding,
    SearchRequest,
    UnresolvedGap,
)

if TYPE_CHECKING:
    from orchid.config import AppRuntimeConfig


LOGGER = logging.getLogger(__name__)


class ProviderBackend(str, Enum):
    SYNTHETIC = "synthetic"
    OPENROUTER = "openrouter"
    RETRIEVAL = "retrieval"


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 2
    timeout_seconds: float = 5.0


class ProviderReplayError(RuntimeError):
    """Raised when a replay-backed provider cannot satisfy a request."""


class OpenRouterConfigurationError(RuntimeError):
    """Raised when OpenRouter runtime configuration is incomplete."""


class OpenRouterResponseError(RuntimeError):
    """Raised when an OpenRouter response cannot be normalized."""


class OpenRouterRateLimitError(OpenRouterResponseError):
    """Raised when OpenRouter or the upstream model returns a rate limit."""


class RetrievalPolicyError(RuntimeError):
    """Raised when a retrieval request violates the local safety policy."""


class RetrievalResponseError(RuntimeError):
    """Raised when a retrieval response is missing usable source material."""


@dataclass(frozen=True, slots=True)
class ReplayTransport:
    cassette_library_dir: Path
    retry_policy: RetryPolicy = RetryPolicy()

    def __post_init__(self) -> None:
        self.cassette_library_dir.mkdir(parents=True, exist_ok=True)

    def request_json(
        self,
        *,
        cassette_name: str,
        method: str,
        url: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        cassette_path = self.cassette_library_dir / cassette_name
        recorder = vcr.VCR(
            cassette_library_dir=str(self.cassette_library_dir),
            record_mode="none",
            match_on=("method", "scheme", "host", "port", "path"),
        )

        last_error: Exception | None = None

        for _attempt in range(1, self.retry_policy.max_attempts + 1):
            try:
                with recorder.use_cassette(
                    str(cassette_path),
                    allow_playback_repeats=True,
                ):
                    response = requests.request(
                        method=method,
                        url=url,
                        json=payload,
                        timeout=self.retry_policy.timeout_seconds,
                    )
                    response.raise_for_status()
                    return response.json()
            except Exception as exc:  # pragma: no cover - exercised via failure test
                last_error = exc

        raise ProviderReplayError(
            f"Replay request failed after {self.retry_policy.max_attempts} attempts "
            f"for cassette '{cassette_name}'."
        ) from last_error


@dataclass(frozen=True, slots=True)
class ProviderBundle:
    backend: ProviderBackend
    search: SearchProvider
    evaluate: EvaluateProvider


@dataclass(frozen=True, slots=True)
class RetrievalSafetyPolicy:
    allow_live_requests: bool = False
    record_mode: str = "none"
    allowed_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = (
        "google.com",
        "www.google.com",
        "youtube.com",
        "www.youtube.com",
        "youtu.be",
    )
    user_agent: str = "orchid-retrieval/0.1 (+https://example.invalid/offline-by-default)"
    max_requests_per_domain: int = 2
    min_interval_seconds: float = 2.0
    max_pages_per_run: int = 3
    max_redirects: int = 3
    max_bytes_per_page: int = 250000


@dataclass(frozen=True, slots=True)
class OpenRouterModelRoute:
    primary_model: str = "google/gemma-3-27b-it:free"
    fallback_models: tuple[str, ...] = ("google/gemini-3.1-flash-lite-preview",)


@dataclass(frozen=True, slots=True)
class OpenRouterConfig:
    api_key: str
    search_route: OpenRouterModelRoute = OpenRouterModelRoute()
    evaluate_route: OpenRouterModelRoute = OpenRouterModelRoute()
    base_url: str = "https://openrouter.ai/api/v1/chat/completions"
    app_name: str = "orchid"
    referer: str | None = None
    record_mode: str = "once"
    allow_live_requests: bool = False

    @classmethod
    def from_env(
        cls,
        *,
        search_route: OpenRouterModelRoute = OpenRouterModelRoute(),
        evaluate_route: OpenRouterModelRoute = OpenRouterModelRoute(),
        base_url: str = "https://openrouter.ai/api/v1/chat/completions",
        app_name: str = "orchid",
        referer: str | None = None,
        record_mode: str = "once",
    ) -> OpenRouterConfig:
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise OpenRouterConfigurationError(
                "OPENROUTER_API_KEY is required for the OpenRouter backend."
            )
        return cls(
            api_key=api_key,
            search_route=search_route,
            evaluate_route=evaluate_route,
            base_url=base_url,
            app_name=app_name,
            referer=referer,
            record_mode=record_mode,
            allow_live_requests=False,
        )


@dataclass(frozen=True, slots=True)
class OpenRouterTransport:
    cassette_library_dir: Path
    config: OpenRouterConfig
    retry_policy: RetryPolicy = RetryPolicy()

    def __post_init__(self) -> None:
        self.cassette_library_dir.mkdir(parents=True, exist_ok=True)

    def request_json(
        self,
        *,
        cassette_name: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        cassette_path = self.cassette_library_dir / cassette_name
        if (
            self.config.allow_live_requests
            and self.config.record_mode == "none"
            and not cassette_path.exists()
        ):
            return self._request_live(body=body)

        recorder = vcr.VCR(
            cassette_library_dir=str(self.cassette_library_dir),
            record_mode=self.config.record_mode,
            match_on=("method", "scheme", "host", "port", "path", "body"),
            filter_headers=["authorization"],
        )

        last_error: Exception | None = None
        headers = _build_openrouter_headers(self.config)

        for _attempt in range(1, self.retry_policy.max_attempts + 1):
            try:
                with recorder.use_cassette(
                    str(cassette_path),
                    allow_playback_repeats=True,
                ):
                    response = requests.request(
                        method="POST",
                        url=self.config.base_url,
                        headers=headers,
                        json=body,
                        timeout=self.retry_policy.timeout_seconds,
                    )
                    if response.status_code == 429:
                        raise OpenRouterRateLimitError(
                            _build_openrouter_http_error_message(response)
                        )
                    if 400 <= response.status_code < 500:
                        raise OpenRouterResponseError(
                            _build_openrouter_http_error_message(response)
                        )
                    response.raise_for_status()
                    return response.json()
            except OpenRouterRateLimitError:
                raise
            except OpenRouterResponseError:
                raise
            except Exception as exc:  # pragma: no cover - exercised via live/replay failure
                last_error = exc

        raise OpenRouterResponseError(
            f"OpenRouter request failed after {self.retry_policy.max_attempts} attempts "
            f"for cassette '{cassette_name}'."
        ) from last_error

    def _request_live(self, *, body: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        headers = _build_openrouter_headers(self.config)

        for _attempt in range(1, self.retry_policy.max_attempts + 1):
            try:
                response = requests.request(
                    method="POST",
                    url=self.config.base_url,
                    headers=headers,
                    json=body,
                    timeout=self.retry_policy.timeout_seconds,
                )
                if response.status_code == 429:
                    raise OpenRouterRateLimitError(
                        _build_openrouter_http_error_message(response)
                    )
                if 400 <= response.status_code < 500:
                    raise OpenRouterResponseError(
                        _build_openrouter_http_error_message(response)
                    )
                response.raise_for_status()
                return response.json()
            except OpenRouterRateLimitError:
                raise
            except OpenRouterResponseError:
                raise
            except Exception as exc:  # pragma: no cover - exercised via live/replay failure
                last_error = exc

        raise OpenRouterResponseError(
            f"OpenRouter live request failed after {self.retry_policy.max_attempts} attempts."
        ) from last_error


@dataclass(slots=True)
class RetrievalTransport:
    cassette_library_dir: Path
    policy: RetrievalSafetyPolicy = RetrievalSafetyPolicy()
    retry_policy: RetryPolicy = RetryPolicy(max_attempts=1, timeout_seconds=10.0)
    _request_counts: dict[str, int] = field(init=False, repr=False)
    _last_request_at: dict[str, float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.cassette_library_dir.mkdir(parents=True, exist_ok=True)
        self._request_counts: dict[str, int] = {}
        self._last_request_at: dict[str, float] = {}

    def fetch_text(self, *, url: str, cassette_name: str) -> str:
        domain = _normalized_domain(url)
        self._validate_domain(domain)
        self._enforce_budget(domain)

        cassette_path = self.cassette_library_dir / cassette_name
        if (
            self.policy.allow_live_requests
            and self.policy.record_mode == "none"
            and not cassette_path.exists()
        ):
            LOGGER.info(
                "retrieval live fetch domain=%s url=%s cassette=%s",
                domain,
                url,
                cassette_name,
            )
            return self._request_live(url=url)

        recorder = vcr.VCR(
            cassette_library_dir=str(self.cassette_library_dir),
            record_mode=self.policy.record_mode,
            match_on=("method", "scheme", "host", "port", "path", "query"),
            filter_headers=["user-agent"],
        )
        headers = {"User-Agent": self.policy.user_agent}
        last_error: Exception | None = None
        self._record_request(domain)

        for _attempt in range(1, self.retry_policy.max_attempts + 1):
            try:
                with recorder.use_cassette(str(cassette_path), allow_playback_repeats=True):
                    mode = "replay" if cassette_path.exists() else "record"
                    LOGGER.info(
                        "retrieval %s fetch domain=%s url=%s cassette=%s",
                        mode,
                        domain,
                        url,
                        cassette_name,
                    )
                    response = requests.get(
                        url,
                        headers=headers,
                        timeout=self.retry_policy.timeout_seconds,
                        allow_redirects=True,
                    )
                    return self._validate_response(url=url, response=response)
            except RetrievalPolicyError:
                raise
            except Exception as exc:  # pragma: no cover - exercised via failure test
                last_error = exc

        raise RetrievalResponseError(
            f"Retrieval request failed after {self.retry_policy.max_attempts} attempts for '{url}'."
        ) from last_error

    def _request_live(self, *, url: str) -> str:
        domain = _normalized_domain(url)
        headers = {"User-Agent": self.policy.user_agent}
        last_error: Exception | None = None
        self._record_request(domain)

        for _attempt in range(1, self.retry_policy.max_attempts + 1):
            try:
                response = requests.get(
                    url,
                    headers=headers,
                    timeout=self.retry_policy.timeout_seconds,
                    allow_redirects=True,
                )
                return self._validate_response(url=url, response=response)
            except RetrievalPolicyError:
                raise
            except Exception as exc:  # pragma: no cover - exercised via failure test
                last_error = exc

        raise RetrievalResponseError(
            f"Retrieval live request failed after {self.retry_policy.max_attempts} attempts for '{url}'."
        ) from last_error

    def _enforce_budget(self, domain: str) -> None:
        count = self._request_counts.get(domain, 0)
        if count >= self.policy.max_requests_per_domain:
            raise RetrievalPolicyError(
                f"Retrieval policy exhausted the request budget for domain '{domain}'."
            )
        if self.policy.min_interval_seconds <= 0:
            return
        last_request_at = self._last_request_at.get(domain)
        if last_request_at is None:
            return
        remaining = self.policy.min_interval_seconds - (time.monotonic() - last_request_at)
        if remaining > 0:
            LOGGER.info(
                "retrieval wait domain=%s delay_seconds=%.3f",
                domain,
                remaining,
            )
            time.sleep(remaining)

    def _record_request(self, domain: str) -> None:
        self._request_counts[domain] = self._request_counts.get(domain, 0) + 1
        self._last_request_at[domain] = time.monotonic()

    def _validate_domain(self, domain: str) -> None:
        if _domain_matches(domain, self.policy.blocked_domains):
            raise RetrievalPolicyError(
                f"Retrieval policy blocks domain '{domain}'."
            )
        if self.policy.allowed_domains and not _domain_matches(domain, self.policy.allowed_domains):
            raise RetrievalPolicyError(
                f"Retrieval policy does not allow domain '{domain}'."
            )

    def _validate_response(self, *, url: str, response: requests.Response) -> str:
        if response.status_code == 429:
            raise RetrievalPolicyError(f"Retrieval rate-limited for '{url}'.")
        response.raise_for_status()
        if len(response.history) > self.policy.max_redirects:
            raise RetrievalPolicyError(f"Retrieval exceeded redirect budget for '{url}'.")
        content_type = response.headers.get("Content-Type", "")
        if "text/html" not in content_type and "text/plain" not in content_type:
            raise RetrievalResponseError(
                f"Retrieval response for '{url}' was not HTML or plain text."
            )
        body = response.text
        if len(body.encode("utf-8")) > self.policy.max_bytes_per_page:
            raise RetrievalPolicyError(f"Retrieval exceeded byte budget for '{url}'.")
        if _looks_like_abuse_challenge(body):
            raise RetrievalPolicyError(f"Retrieval encountered a challenge page for '{url}'.")
        return body


def build_provider_bundle(
    *,
    backend: ProviderBackend = ProviderBackend.SYNTHETIC,
    cassette_library_dir: Path = Path("data/cassettes"),
    retry_policy: RetryPolicy = RetryPolicy(),
    openrouter_config: OpenRouterConfig | None = None,
    runtime_config: AppRuntimeConfig | None = None,
) -> ProviderBundle:
    if runtime_config is not None:
        backend = runtime_config.provider.backend
        cassette_library_dir = runtime_config.storage.cassette_library_dir
        retry_policy = runtime_config.execution.retry_policy
        if backend is ProviderBackend.OPENROUTER:
            openrouter_config = runtime_config.provider.build_openrouter_config(
                execution=runtime_config.execution
            )

    if backend is ProviderBackend.SYNTHETIC:
        transport = ReplayTransport(
            cassette_library_dir=cassette_library_dir,
            retry_policy=retry_policy,
        )
        return ProviderBundle(
            backend=backend,
            search=SyntheticSearchProvider(transport),
            evaluate=SyntheticEvaluateProvider(transport),
        )

    if backend is ProviderBackend.OPENROUTER:
        transport = OpenRouterTransport(
            cassette_library_dir=cassette_library_dir,
            config=openrouter_config or OpenRouterConfig.from_env(),
            retry_policy=retry_policy,
        )
        return ProviderBundle(
            backend=backend,
            search=OpenRouterSearchProvider(
                transport=transport,
                route=transport.config.search_route,
            ),
            evaluate=OpenRouterEvaluateProvider(
                transport=transport,
                route=transport.config.evaluate_route,
            ),
        )

    if backend is ProviderBackend.RETRIEVAL:
        transport = RetrievalTransport(
            cassette_library_dir=cassette_library_dir,
            policy=(
                runtime_config.provider.retrieval_policy
                if runtime_config is not None
                else RetrievalSafetyPolicy()
            ),
            retry_policy=retry_policy,
        )
        return ProviderBundle(
            backend=backend,
            search=RetrievalSearchProvider(transport=transport),
            evaluate=ConstraintCoverageEvaluateProvider(
                current_evidence_weight=(
                    runtime_config.execution.memory_current_evidence_weight
                    if runtime_config is not None
                    else 0.75
                ),
                prior_evidence_weight=(
                    runtime_config.execution.memory_prior_evidence_weight
                    if runtime_config is not None
                    else 0.25
                ),
            ),
        )

    raise NotImplementedError(f"Backend '{backend.value}' is not implemented yet.")


@dataclass(frozen=True, slots=True)
class SyntheticSearchProvider:
    transport: ReplayTransport

    def search(self, request: SearchRequest) -> list[EvidenceRecord]:
        payload = {
            "scenario_id": request.scenario_id,
            "objective": request.objective,
            "query_text": request.query_text,
            "constraints": list(request.constraints),
            "iteration": request.iteration,
        }
        response = self.transport.request_json(
            cassette_name=f"{request.scenario_id}/search_iteration_{request.iteration}.yaml",
            method="POST",
            url=(
                "https://synthetic.provider.test/"
                f"search/{request.scenario_id}/{request.iteration}"
            ),
            payload=payload,
        )
        return [
            EvidenceRecord(
                evidence_id=item["evidence_id"],
                title=item["title"],
                summary=item["summary"],
                source_uri=item["source_uri"],
                supports_constraints=tuple(item["supports_constraints"]),
                quality_score=float(item["quality_score"]),
            )
            for item in response["evidence"]
        ]


@dataclass(frozen=True, slots=True)
class SyntheticEvaluateProvider:
    transport: ReplayTransport

    def evaluate(
        self,
        *,
        scenario_id: str,
        objective: str,
        evidence: list[EvidenceRecord],
        memory_hits: list[MemoryHit] | None = None,
        active_constraints: tuple[str, ...],
        iteration: int,
    ) -> EvaluationResult:
        del memory_hits
        payload = {
            "objective": objective,
            "active_constraints": list(active_constraints),
            "iteration": iteration,
            "evidence": [
                {
                    "evidence_id": item.evidence_id,
                    "title": item.title,
                    "summary": item.summary,
                    "source_uri": item.source_uri,
                    "supports_constraints": list(item.supports_constraints),
                    "quality_score": item.quality_score,
                }
                for item in evidence
            ],
        }
        response = self.transport.request_json(
            cassette_name=f"{scenario_id}/evaluate_iteration_{iteration}.yaml",
            method="POST",
            url=f"https://synthetic.provider.test/evaluate/{scenario_id}/{iteration}",
            payload=payload,
        )
        return EvaluationResult(
            status=EvaluationStatus(response["status"]),
            score=float(response["score"]),
            rationale=response["rationale"],
            missing_constraints=tuple(response["missing_constraints"]),
            next_query_hint=response.get("next_query_hint"),
            supported_findings=_build_supported_findings(
                evidence=evidence,
                active_constraints=active_constraints,
            ),
            low_confidence_findings=_build_low_confidence_findings(evidence=evidence),
            unresolved_gaps=_build_unresolved_gaps(
                evidence=evidence,
                missing_constraints=tuple(response["missing_constraints"]),
            ),
            conflicts=_build_conflicts(evidence=evidence),
            open_questions=_build_open_questions(
                active_constraints=active_constraints,
                missing_constraints=tuple(response["missing_constraints"]),
            ),
        )


@dataclass(frozen=True, slots=True)
class RetrievalSearchProvider:
    transport: RetrievalTransport

    def search(self, request: SearchRequest) -> list[EvidenceRecord]:
        seed_urls = tuple(dict.fromkeys(request.seed_urls))
        if not seed_urls:
            raise RetrievalPolicyError(
                "Retrieval search requires explicit seed URLs. Live web discovery is not enabled by default."
            )

        evidence: list[EvidenceRecord] = []
        for index, url in enumerate(seed_urls[: self.transport.policy.max_pages_per_run]):
            html = self.transport.fetch_text(
                url=url,
                cassette_name=(
                    f"{request.scenario_id}/retrieval_iteration_{request.iteration}_{index}.yaml"
                ),
            )
            parsed = _extract_retrieval_document(url=url, body=html)
            matched_constraints = _match_constraints(
                constraints=request.constraints,
                text=f"{parsed.title}\n{parsed.summary}\n{parsed.content}",
            )
            if not matched_constraints:
                continue
            evidence.append(
                EvidenceRecord(
                    evidence_id=f"retrieval-{request.iteration}-{index}",
                    title=parsed.title,
                    summary=parsed.summary,
                    source_uri=url,
                    source_domain=_normalized_domain(url),
                    retrieved_at=datetime.now(timezone.utc).isoformat(),
                    supports_constraints=matched_constraints,
                    quality_score=_score_retrieval_quality(
                        matched_constraints=matched_constraints,
                        total_constraints=request.constraints,
                        content=parsed.content,
                    ),
                )
            )

        if not evidence:
            raise RetrievalResponseError(
                "Retrieval search did not produce any evidence that matched the active constraints."
            )
        return evidence


@dataclass(frozen=True, slots=True)
class ConstraintCoverageEvaluateProvider:
    current_evidence_weight: float = 0.75
    prior_evidence_weight: float = 0.25

    def evaluate(
        self,
        *,
        scenario_id: str,
        objective: str,
        evidence: list[EvidenceRecord],
        memory_hits: list[MemoryHit] | None = None,
        active_constraints: tuple[str, ...],
        iteration: int,
    ) -> EvaluationResult:
        del scenario_id, objective, iteration
        memory_hits = memory_hits or []
        covered = {
            constraint
            for item in evidence
            for constraint in item.supports_constraints
            if constraint in active_constraints
        }
        memory_covered = {
            constraint
            for hit in memory_hits
            for constraint in hit.evidence.supports_constraints
            if constraint in active_constraints
        }

        supported_constraints: list[str] = []
        memory_supported_constraints: list[str] = []
        weak_memory_constraints: list[str] = []
        missing_constraints: list[str] = []

        for constraint in active_constraints:
            current_strength = _constraint_strength_from_evidence(
                evidence=evidence,
                constraint=constraint,
            )
            memory_strength = _constraint_strength_from_memory(
                memory_hits=memory_hits,
                constraint=constraint,
            )
            blended_strength = (
                current_strength * self.current_evidence_weight
                + memory_strength * self.prior_evidence_weight
            )

            if current_strength >= 0.55:
                supported_constraints.append(constraint)
                continue
            if (blended_strength >= 0.55 and memory_strength >= 0.6) or memory_strength >= 0.85:
                memory_supported_constraints.append(constraint)
                continue
            if memory_strength >= 0.35:
                weak_memory_constraints.append(constraint)
                continue
            missing_constraints.append(constraint)

        all_missing = tuple([*missing_constraints, *weak_memory_constraints])
        average_quality = (
            sum(item.quality_score for item in evidence) / len(evidence) if evidence else 0.0
        )
        memory_quality = (
            sum(_memory_hit_strength(hit) for hit in memory_hits) / len(memory_hits)
            if memory_hits
            else 0.0
        )
        coverage_ratio = (
            (len(supported_constraints) + len(memory_supported_constraints))
            / len(active_constraints)
            if active_constraints
            else 1.0
        )
        score = round(
            ((coverage_ratio * 0.6) + (average_quality * 0.25) + (memory_quality * 0.15)),
            3,
        )
        if all_missing:
            missing_text = ", ".join(all_missing)
            return EvaluationResult(
                status=EvaluationStatus.REFINE,
                score=score,
                rationale=_build_memory_aware_rationale(
                    current_covered=covered,
                    memory_covered=memory_covered,
                    missing_constraints=tuple(missing_constraints),
                    weak_memory_constraints=tuple(weak_memory_constraints),
                ),
                missing_constraints=all_missing,
                next_query_hint=f"find sources covering: {missing_text}",
                supported_findings=_build_supported_findings(
                    evidence=evidence,
                    active_constraints=tuple(supported_constraints),
                ),
                low_confidence_findings=_build_low_confidence_findings(
                    evidence=evidence,
                    memory_hits=memory_hits,
                ),
                unresolved_gaps=_build_unresolved_gaps(
                    evidence=evidence,
                    missing_constraints=tuple(missing_constraints),
                    weak_memory_constraints=tuple(weak_memory_constraints),
                    memory_hits=memory_hits,
                ),
                conflicts=_build_conflicts(evidence=evidence),
                open_questions=_build_open_questions(
                    active_constraints=active_constraints,
                    missing_constraints=all_missing,
                ),
                memory_findings=_build_memory_findings(
                    memory_hits=memory_hits,
                    active_constraints=tuple(memory_supported_constraints),
                ),
                memory_summary=_build_memory_summary(
                    memory_hits=memory_hits,
                    supported_constraints=tuple(memory_supported_constraints),
                ),
                memory_conflicts=_build_memory_conflicts(
                    evidence=evidence,
                    memory_hits=memory_hits,
                ),
            )
        return EvaluationResult(
            status=EvaluationStatus.PASS,
            score=score,
            rationale=_build_memory_aware_rationale(
                current_covered=covered,
                memory_covered=memory_covered,
                missing_constraints=(),
                weak_memory_constraints=(),
            ),
            missing_constraints=(),
            supported_findings=_build_supported_findings(
                evidence=evidence,
                active_constraints=tuple(supported_constraints),
            ),
            low_confidence_findings=_build_low_confidence_findings(
                evidence=evidence,
                memory_hits=memory_hits,
            ),
            unresolved_gaps=(),
            conflicts=_build_conflicts(evidence=evidence),
            open_questions=(),
            memory_findings=_build_memory_findings(
                memory_hits=memory_hits,
                active_constraints=tuple(memory_supported_constraints),
            ),
            memory_summary=_build_memory_summary(
                memory_hits=memory_hits,
                supported_constraints=tuple(memory_supported_constraints),
            ),
            memory_conflicts=_build_memory_conflicts(
                evidence=evidence,
                memory_hits=memory_hits,
            ),
        )


@dataclass(frozen=True, slots=True)
class OpenRouterSearchProvider:
    transport: OpenRouterTransport
    route: OpenRouterModelRoute

    def search(self, request: SearchRequest) -> list[EvidenceRecord]:
        response = self.transport.request_json(
            cassette_name=(
                f"{request.scenario_id}/openrouter_search_iteration_{request.iteration}.yaml"
            ),
            body=_build_openrouter_request(
                route=self.route,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are Orchid's search provider. Return only valid JSON. "
                            "Do not use markdown fences. Produce 1 to 3 evidence items."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Return JSON with the shape "
                            '{"evidence":[{"title":"string","summary":"string",'
                            '"supports_constraints":["string"],"quality_score":0.0}]}. '
                            "Use the objective, query, and constraints to propose concise "
                            "evidence summaries. If uncertain, say so directly in the summary.\n"
                            f"Objective: {request.objective}\n"
                            f"Query: {request.query_text}\n"
                            f"Constraints: {list(request.constraints)}\n"
                            f"Iteration: {request.iteration}"
                        ),
                    },
                ],
                max_tokens=700,
            ),
        )
        payload = _parse_response_content_as_json(response)
        model_name = str(response.get("model", self.route.primary_model))
        evidence_items = payload.get("evidence")
        if not isinstance(evidence_items, list) or not evidence_items:
            raise OpenRouterResponseError("OpenRouter search response did not include evidence.")

        normalized: list[EvidenceRecord] = []
        for index, item in enumerate(evidence_items):
            if not isinstance(item, dict):
                raise OpenRouterResponseError("OpenRouter search evidence item was not an object.")
            normalized.append(
                EvidenceRecord(
                    evidence_id=f"openrouter-{request.iteration}-{index}",
                    title=str(item["title"]).strip(),
                    summary=str(item["summary"]).strip(),
                    source_uri=f"openrouter://{model_name}/search/{request.iteration}/{index}",
                    supports_constraints=tuple(item.get("supports_constraints", ())),
                    quality_score=_coerce_quality_score(item.get("quality_score", 0.0)),
                )
            )
        return normalized


@dataclass(frozen=True, slots=True)
class OpenRouterEvaluateProvider:
    transport: OpenRouterTransport
    route: OpenRouterModelRoute

    def evaluate(
        self,
        *,
        scenario_id: str,
        objective: str,
        evidence: list[EvidenceRecord],
        memory_hits: list[MemoryHit] | None = None,
        active_constraints: tuple[str, ...],
        iteration: int,
    ) -> EvaluationResult:
        del memory_hits
        response = self.transport.request_json(
            cassette_name=f"{scenario_id}/openrouter_evaluate_iteration_{iteration}.yaml",
            body=_build_openrouter_request(
                route=self.route,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are Orchid's evaluator. Return only valid JSON. "
                            "Do not use markdown fences."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Return JSON with the shape "
                            '{"status":"pass|refine","score":0.0,"rationale":"string",'
                            '"missing_constraints":["string"],"next_query_hint":"string|null"}. '
                            "Score how well the evidence satisfies the constraints. "
                            "Use status=pass only when the evidence is sufficient.\n"
                            f"Objective: {objective}\n"
                            f"Constraints: {list(active_constraints)}\n"
                            f"Iteration: {iteration}\n"
                            f"Evidence: {_serialize_evidence(evidence)}"
                        ),
                    },
                ],
                max_tokens=500,
            ),
        )
        payload = _parse_response_content_as_json(response)
        missing_constraints = tuple(payload.get("missing_constraints", ()))
        return EvaluationResult(
            status=EvaluationStatus(str(payload["status"])),
            score=_coerce_quality_score(payload["score"]),
            rationale=str(payload["rationale"]).strip(),
            missing_constraints=missing_constraints,
            next_query_hint=payload.get("next_query_hint"),
            supported_findings=_parse_findings(
                payload=payload.get("supported_findings"),
                fallback=_build_supported_findings(
                    evidence=evidence,
                    active_constraints=active_constraints,
                ),
            ),
            low_confidence_findings=_parse_findings(
                payload=payload.get("low_confidence_findings"),
                fallback=_build_low_confidence_findings(evidence=evidence),
            ),
            unresolved_gaps=_parse_unresolved_gaps(
                payload=payload.get("unresolved_gaps"),
                fallback=_build_unresolved_gaps(
                    evidence=evidence,
                    missing_constraints=missing_constraints,
                ),
            ),
            conflicts=_parse_conflicts(
                payload=payload.get("conflicts"),
                fallback=_build_conflicts(evidence=evidence),
            ),
            open_questions=_parse_open_questions(
                payload=payload.get("open_questions"),
                fallback=_build_open_questions(
                    active_constraints=active_constraints,
                    missing_constraints=missing_constraints,
                ),
            ),
        )


@dataclass(frozen=True, slots=True)
class ParsedRetrievalDocument:
    title: str
    summary: str
    content: str


def _build_openrouter_request(
    *,
    route: OpenRouterModelRoute,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> dict[str, Any]:
    request_body: dict[str, Any] = {
        "model": route.primary_model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "plugins": [{"id": "response-healing"}],
    }
    if route.fallback_models:
        request_body["models"] = [route.primary_model, *route.fallback_models]
    return request_body


def _build_supported_findings(
    *,
    evidence: list[EvidenceRecord],
    active_constraints: tuple[str, ...],
) -> tuple[ProvenanceFinding, ...]:
    findings: list[ProvenanceFinding] = []
    for constraint in active_constraints:
        supporting = [
            item for item in evidence if constraint in item.supports_constraints
        ]
        if not supporting:
            continue
        confidence = round(max(item.quality_score for item in supporting), 3)
        findings.append(
            ProvenanceFinding(
                finding_id=_slugify(constraint),
                statement=f"Available evidence supports: {constraint}.",
                citations=tuple(
                    EvidenceCitation(
                        evidence_id=item.evidence_id,
                        note=item.title,
                    )
                    for item in supporting
                ),
                confidence_score=confidence,
            )
        )
    return tuple(findings)


def _build_low_confidence_findings(
    *,
    evidence: list[EvidenceRecord],
    memory_hits: list[MemoryHit] | None = None,
) -> tuple[ProvenanceFinding, ...]:
    findings: list[ProvenanceFinding] = []
    for item in evidence:
        if item.quality_score >= 0.7:
            continue
        findings.append(
            ProvenanceFinding(
                finding_id=f"low-confidence-{item.evidence_id}",
                statement=(
                    f"Evidence '{item.title}' contributes to the evaluation but remains weak."
                ),
                citations=(
                    EvidenceCitation(
                        evidence_id=item.evidence_id,
                        note=f"quality={item.quality_score:.2f}",
                    ),
                ),
                confidence_score=item.quality_score,
            )
        )
    for hit in memory_hits or []:
        confidence = round(_memory_hit_strength(hit), 3)
        if confidence >= 0.7:
            continue
        findings.append(
            ProvenanceFinding(
                finding_id=f"memory-low-confidence-{hit.evidence.evidence_id}",
                statement=(
                    f"Recalled memory '{hit.evidence.title}' is relevant but not strong enough "
                    "to replace fresh corroboration."
                ),
                citations=(
                    EvidenceCitation(
                        evidence_id=hit.evidence.evidence_id,
                        note=f"memory distance={hit.distance:.3f}",
                    ),
                ),
                confidence_score=confidence,
            )
        )
    return tuple(findings)


def _build_unresolved_gaps(
    *,
    evidence: list[EvidenceRecord],
    missing_constraints: tuple[str, ...],
    weak_memory_constraints: tuple[str, ...] = (),
    memory_hits: list[MemoryHit] | None = None,
) -> tuple[UnresolvedGap, ...]:
    combined_missing = tuple(dict.fromkeys([*missing_constraints, *weak_memory_constraints]))
    if not combined_missing:
        return ()
    observed = sorted(
        {
            constraint
            for item in evidence
            for constraint in item.supports_constraints
        }
    )
    evidence_context = ", ".join(observed) if observed else "no covered constraints"
    memory_context = {
        constraint
        for hit in memory_hits or []
        for constraint in hit.evidence.supports_constraints
    }
    gaps: list[UnresolvedGap] = []
    for constraint in combined_missing:
        explanation = (
            "The finalized evidence set does not yet cover this constraint. "
            f"Observed coverage: {evidence_context}."
        )
        if constraint in memory_context:
            explanation += (
                " Prior memory suggests partial support, but fresh corroboration is still needed."
            )
        gaps.append(
            UnresolvedGap(
                constraint=constraint,
                explanation=explanation,
            )
        )
    return tuple(gaps)


def _build_conflicts(
    *,
    evidence: list[EvidenceRecord],
) -> tuple[EvidenceConflict, ...]:
    grouped: dict[str, list[EvidenceRecord]] = {}
    for item in evidence:
        for constraint in item.supports_constraints:
            grouped.setdefault(constraint, []).append(item)
    conflicts: list[EvidenceConflict] = []
    for constraint, supporting in grouped.items():
        if len(supporting) < 2:
            continue
        quality_values = {round(item.quality_score, 3) for item in supporting}
        if len(quality_values) < 2:
            continue
        conflicts.append(
            EvidenceConflict(
                summary=(
                    f"Constraint '{constraint}' is supported by evidence with differing quality signals."
                ),
                evidence_ids=tuple(item.evidence_id for item in supporting),
            )
        )
    return tuple(conflicts)


def _build_open_questions(
    *,
    active_constraints: tuple[str, ...],
    missing_constraints: tuple[str, ...],
) -> tuple[str, ...]:
    if not missing_constraints:
        return ()
    return tuple(
        f"What source-backed evidence can satisfy '{constraint}'?"
        for constraint in missing_constraints
        if constraint in active_constraints
    )


def _build_memory_findings(
    *,
    memory_hits: list[MemoryHit],
    active_constraints: tuple[str, ...],
) -> tuple[ProvenanceFinding, ...]:
    findings: list[ProvenanceFinding] = []
    for constraint in active_constraints:
        supporting = [
            hit for hit in memory_hits if constraint in hit.evidence.supports_constraints
        ]
        if not supporting:
            continue
        findings.append(
            ProvenanceFinding(
                finding_id=f"memory-{_slugify(constraint)}",
                statement=f"Recalled prior evidence supports: {constraint}.",
                citations=tuple(
                    EvidenceCitation(
                        evidence_id=hit.evidence.evidence_id,
                        note=f"recalled from iteration {hit.source_iteration}",
                    )
                    for hit in supporting
                ),
                confidence_score=round(max(_memory_hit_strength(hit) for hit in supporting), 3),
            )
        )
    return tuple(findings)


def _build_memory_summary(
    *,
    memory_hits: list[MemoryHit],
    supported_constraints: tuple[str, ...],
) -> str | None:
    if not memory_hits:
        return None
    if not supported_constraints:
        return (
            f"Recalled {len(memory_hits)} prior evidence item(s), but none were strong enough "
            "to replace fresh corroboration."
        )
    return (
        f"Recalled {len(memory_hits)} prior evidence item(s) that strengthened coverage for: "
        f"{', '.join(supported_constraints)}."
    )


def _build_memory_conflicts(
    *,
    evidence: list[EvidenceRecord],
    memory_hits: list[MemoryHit],
) -> tuple[EvidenceConflict, ...]:
    conflicts: list[EvidenceConflict] = []
    for item in evidence:
        current_polarity = _text_polarity(item.summary)
        if current_polarity == "neutral":
            continue
        for hit in memory_hits:
            overlap = set(item.supports_constraints) & set(hit.evidence.supports_constraints)
            if not overlap:
                continue
            memory_polarity = _text_polarity(hit.evidence.summary)
            if memory_polarity == "neutral" or memory_polarity == current_polarity:
                continue
            conflicts.append(
                EvidenceConflict(
                    summary=(
                        "Current evidence and recalled memory disagree on: "
                        f"{', '.join(sorted(overlap))}."
                    ),
                    evidence_ids=(item.evidence_id, hit.evidence.evidence_id),
                )
            )
    unique: dict[tuple[str, ...], EvidenceConflict] = {}
    for conflict in conflicts:
        unique[tuple(sorted(conflict.evidence_ids))] = conflict
    return tuple(unique.values())


def _constraint_strength_from_evidence(
    *,
    evidence: list[EvidenceRecord],
    constraint: str,
) -> float:
    supporting = [item.quality_score for item in evidence if constraint in item.supports_constraints]
    return max(supporting, default=0.0)


def _constraint_strength_from_memory(
    *,
    memory_hits: list[MemoryHit],
    constraint: str,
) -> float:
    supporting = [
        _memory_hit_strength(hit)
        for hit in memory_hits
        if constraint in hit.evidence.supports_constraints
    ]
    return max(supporting, default=0.0)


def _memory_hit_strength(hit: MemoryHit) -> float:
    return max(0.0, min(1.0, hit.evidence.quality_score * (1.0 - hit.distance)))


def _build_memory_aware_rationale(
    *,
    current_covered: set[str],
    memory_covered: set[str],
    missing_constraints: tuple[str, ...],
    weak_memory_constraints: tuple[str, ...],
) -> str:
    parts = [
        "Evaluation combined fresh evidence with recalled Chroma memory."
    ]
    if current_covered:
        parts.append(f"Current evidence covered: {', '.join(sorted(current_covered))}.")
    if memory_covered:
        parts.append(f"Prior memory touched: {', '.join(sorted(memory_covered))}.")
    if weak_memory_constraints:
        parts.append(
            "Prior memory suggests partial support for: "
            f"{', '.join(weak_memory_constraints)}."
        )
    if missing_constraints:
        parts.append(f"Fresh corroboration is still missing for: {', '.join(missing_constraints)}.")
    if not missing_constraints and not weak_memory_constraints:
        parts.append("Active constraints are covered strongly enough to finalize.")
    return " ".join(parts)


def _text_polarity(text: str) -> str:
    normalized = text.lower()
    negative_markers = (" not ", " no ", " never ", " without ", " absent ", " missing ", " lacks ")
    if any(marker in f" {normalized} " for marker in negative_markers):
        return "negative"
    positive_markers = (" enabled ", " supports ", " includes ", " available ", " allows ", " introduced ")
    if any(marker in f" {normalized} " for marker in positive_markers):
        return "positive"
    return "neutral"


def _parse_findings(
    *,
    payload: Any,
    fallback: tuple[ProvenanceFinding, ...],
) -> tuple[ProvenanceFinding, ...]:
    if not isinstance(payload, list):
        return fallback
    findings: list[ProvenanceFinding] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            return fallback
        citations_payload = item.get("citations")
        if not isinstance(citations_payload, list) or not citations_payload:
            return fallback
        try:
            findings.append(
                ProvenanceFinding(
                    finding_id=str(item.get("finding_id") or f"finding-{index}").strip(),
                    statement=str(item["statement"]).strip(),
                    citations=tuple(
                        EvidenceCitation(
                            evidence_id=str(citation["evidence_id"]).strip(),
                            note=str(citation.get("note") or "source").strip(),
                        )
                        for citation in citations_payload
                        if isinstance(citation, dict)
                    ),
                    confidence_score=_coerce_quality_score(
                        item.get("confidence_score", item.get("confidence", 0.0))
                    ),
                )
            )
        except (KeyError, TypeError, ValueError):
            return fallback
    return tuple(findings) or fallback


def _parse_unresolved_gaps(
    *,
    payload: Any,
    fallback: tuple[UnresolvedGap, ...],
) -> tuple[UnresolvedGap, ...]:
    if not isinstance(payload, list):
        return fallback
    gaps: list[UnresolvedGap] = []
    for item in payload:
        if not isinstance(item, dict):
            return fallback
        try:
            gaps.append(
                UnresolvedGap(
                    constraint=str(item["constraint"]).strip(),
                    explanation=str(item["explanation"]).strip(),
                )
            )
        except (KeyError, TypeError, ValueError):
            return fallback
    return tuple(gaps)


def _parse_conflicts(
    *,
    payload: Any,
    fallback: tuple[EvidenceConflict, ...],
) -> tuple[EvidenceConflict, ...]:
    if not isinstance(payload, list):
        return fallback
    conflicts: list[EvidenceConflict] = []
    for item in payload:
        if not isinstance(item, dict):
            return fallback
        evidence_ids = item.get("evidence_ids")
        if not isinstance(evidence_ids, list):
            return fallback
        try:
            conflicts.append(
                EvidenceConflict(
                    summary=str(item["summary"]).strip(),
                    evidence_ids=tuple(str(value).strip() for value in evidence_ids),
                )
            )
        except (KeyError, TypeError, ValueError):
            return fallback
    return tuple(conflicts)


def _parse_open_questions(
    *,
    payload: Any,
    fallback: tuple[str, ...],
) -> tuple[str, ...]:
    if not isinstance(payload, list):
        return fallback
    try:
        normalized = tuple(str(item).strip() for item in payload)
    except Exception:
        return fallback
    if any(not item for item in normalized):
        return fallback
    return normalized


def _normalized_domain(url: str) -> str:
    return urlparse(url).netloc.lower()


def _slugify(text: str) -> str:
    slug = "".join(
        character if character.isalnum() else "-"
        for character in text.lower().strip()
    )
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug.strip("-") or "finding"


def _domain_matches(domain: str, patterns: tuple[str, ...]) -> bool:
    for pattern in patterns:
        normalized = pattern.lower()
        if domain == normalized or domain.endswith(f".{normalized}"):
            return True
    return False


def _looks_like_abuse_challenge(body: str) -> bool:
    lowered = body.lower()
    return any(
        marker in lowered
        for marker in (
            "captcha",
            "unusual traffic",
            "verify you are human",
            "access denied",
        )
    )


def _extract_retrieval_document(*, url: str, body: str) -> ParsedRetrievalDocument:
    parser = _HTMLTextExtractor()
    parser.feed(body)
    parser.close()

    title = parser.title or url
    text = " ".join(parser.text_chunks)
    text = " ".join(text.split())
    if not text:
        raise RetrievalResponseError(f"Retrieval source '{url}' did not contain usable text.")
    summary = text[:280].rsplit(" ", 1)[0].strip() if len(text) > 280 else text
    return ParsedRetrievalDocument(
        title=title.strip(),
        summary=summary.strip() or text[:280].strip(),
        content=text,
    )


def _match_constraints(*, constraints: tuple[str, ...], text: str) -> tuple[str, ...]:
    lowered_text = text.lower()
    matched: list[str] = []
    for constraint in constraints:
        constraint_text = constraint.lower()
        tokens = [
            token
            for token in constraint_text.replace("-", " ").split()
            if token and token not in {"the", "a", "an", "and", "or", "why", "show", "include"}
        ]
        if constraint_text in lowered_text:
            matched.append(constraint)
            continue
        if not tokens:
            continue
        overlap = sum(1 for token in tokens if token in lowered_text)
        if overlap / len(tokens) >= 0.6:
            matched.append(constraint)
    return tuple(matched)


def _score_retrieval_quality(
    *,
    matched_constraints: tuple[str, ...],
    total_constraints: tuple[str, ...],
    content: str,
) -> float:
    coverage = len(matched_constraints) / len(total_constraints) if total_constraints else 1.0
    text_factor = min(1.0, max(0.2, len(content) / 1200))
    return round(_coerce_quality_score((coverage * 0.75) + (text_factor * 0.25)), 3)


def _parse_response_content_as_json(response: dict[str, Any]) -> dict[str, Any]:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise OpenRouterResponseError("OpenRouter response did not include message content.") from exc

    text = _extract_message_text(content)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise OpenRouterResponseError("OpenRouter response content was not valid JSON.") from None
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise OpenRouterResponseError("OpenRouter response content was not valid JSON.") from exc


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "".join(parts).strip()
    raise OpenRouterResponseError("OpenRouter message content was not a supported text shape.")


def _coerce_quality_score(value: Any) -> float:
    return max(0.0, min(1.0, float(value)))


def _serialize_evidence(evidence: list[EvidenceRecord]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for item in evidence:
        payload = {
            "evidence_id": item.evidence_id,
            "title": item.title,
            "summary": item.summary,
            "source_uri": item.source_uri,
            "supports_constraints": list(item.supports_constraints),
            "quality_score": item.quality_score,
        }
        if item.source_domain is not None:
            payload["source_domain"] = item.source_domain
        if item.retrieved_at is not None:
            payload["retrieved_at"] = item.retrieved_at
        serialized.append(payload)
    return serialized


def _build_openrouter_http_error_message(response: requests.Response) -> str:
    detail = response.reason
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            detail = error["message"]
        metadata = error.get("metadata") if isinstance(error, dict) else None
        if isinstance(metadata, dict) and isinstance(metadata.get("raw"), str):
            detail = f"{detail}: {metadata['raw']}"
    return f"{response.status_code} {detail}"


def _build_openrouter_headers(config: OpenRouterConfig) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
        "X-Title": config.app_name,
    }
    if config.referer is not None:
        headers["HTTP-Referer"] = config.referer
    return headers


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._ignore_depth = 0
        self._in_title = False
        self.title = ""
        self.text_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag in {"script", "style", "noscript"}:
            self._ignore_depth += 1
            return
        if tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._ignore_depth > 0:
            self._ignore_depth -= 1
            return
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._ignore_depth > 0:
            return
        normalized = " ".join(data.split())
        if not normalized:
            return
        if self._in_title:
            self.title = normalized
            return
        self.text_chunks.append(normalized)
