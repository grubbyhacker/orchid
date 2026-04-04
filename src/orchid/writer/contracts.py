from __future__ import annotations

from dataclasses import dataclass

from orchid.research.contracts import EvidenceRecord, EvaluationResult


@dataclass(frozen=True, slots=True)
class WriterInput:
    scenario_id: str
    objective: str
    final_query: str
    refinement_history: tuple[str, ...]
    evidence: tuple[EvidenceRecord, ...]
    final_evaluation: EvaluationResult


@dataclass(frozen=True, slots=True)
class MarkdownReport:
    title: str
    body: str

