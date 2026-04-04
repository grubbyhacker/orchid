from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import requests
import vcr

from orchid.providers.contracts import EvaluateProvider, SearchProvider
from orchid.research.contracts import (
    EvaluationResult,
    EvaluationStatus,
    EvidenceRecord,
    SearchRequest,
)


class ProviderBackend(str, Enum):
    SYNTHETIC = "synthetic"
    OPENROUTER = "openrouter"


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 2
    timeout_seconds: float = 5.0


class ProviderReplayError(RuntimeError):
    """Raised when a replay-backed provider cannot satisfy a request."""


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


def build_provider_bundle(
    *,
    backend: ProviderBackend,
    cassette_library_dir: Path,
    retry_policy: RetryPolicy = RetryPolicy(),
) -> ProviderBundle:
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
        objective: str,
        evidence: list[EvidenceRecord],
        active_constraints: tuple[str, ...],
        iteration: int,
    ) -> EvaluationResult:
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
            cassette_name=f"synthetic-narrow-pipe/evaluate_iteration_{iteration}.yaml",
            method="POST",
            url=f"https://synthetic.provider.test/evaluate/synthetic-narrow-pipe/{iteration}",
            payload=payload,
        )
        return EvaluationResult(
            status=EvaluationStatus(response["status"]),
            score=float(response["score"]),
            rationale=response["rationale"],
            missing_constraints=tuple(response["missing_constraints"]),
            next_query_hint=response.get("next_query_hint"),
        )
