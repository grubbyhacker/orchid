from __future__ import annotations

import json
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import requests
import vcr

from orchid.providers.contracts import EvaluateProvider, SearchProvider
from orchid.research.contracts import (
    EvaluationResult,
    EvaluationStatus,
    EvidenceRecord,
    SearchRequest,
)

if TYPE_CHECKING:
    from orchid.config import AppRuntimeConfig


class ProviderBackend(str, Enum):
    SYNTHETIC = "synthetic"
    OPENROUTER = "openrouter"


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
        objective: str,
        evidence: list[EvidenceRecord],
        active_constraints: tuple[str, ...],
        iteration: int,
    ) -> EvaluationResult:
        response = self.transport.request_json(
            cassette_name=(
                f"synthetic-narrow-pipe/openrouter_evaluate_iteration_{iteration}.yaml"
            ),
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
        return EvaluationResult(
            status=EvaluationStatus(str(payload["status"])),
            score=_coerce_quality_score(payload["score"]),
            rationale=str(payload["rationale"]).strip(),
            missing_constraints=tuple(payload.get("missing_constraints", ())),
            next_query_hint=payload.get("next_query_hint"),
        )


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
    return [
        {
            "evidence_id": item.evidence_id,
            "title": item.title,
            "summary": item.summary,
            "source_uri": item.source_uri,
            "supports_constraints": list(item.supports_constraints),
            "quality_score": item.quality_score,
        }
        for item in evidence
    ]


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
