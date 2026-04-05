from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from orchid.research.contracts import EvaluationResult, EvidenceRecord, MemoryHit, SearchRequest
from orchid.writer.contracts import MarkdownReport, WriterInput


@dataclass(frozen=True, slots=True)
class ProviderResponseMetadata:
    provider_name: str
    model_name: str
    replay_source: str


class SearchProvider(Protocol):
    """Resolves a fixed search request into normalized evidence records."""

    def search(self, request: SearchRequest) -> list[EvidenceRecord]:
        ...


class EvaluateProvider(Protocol):
    """Scores current evidence against active constraints."""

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
        ...


class WriterProvider(Protocol):
    """Formats finalized research output into a report artifact."""

    def write_report(self, writer_input: WriterInput) -> MarkdownReport:
        ...
