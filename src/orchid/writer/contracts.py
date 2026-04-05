from __future__ import annotations

from dataclasses import dataclass, field

from orchid.research.contracts import EvidenceRecord, EvaluationResult, MemoryHit


@dataclass(frozen=True, slots=True)
class WriterInput:
    scenario_id: str
    objective: str
    final_query: str
    refinement_history: tuple[str, ...]
    evidence: tuple[EvidenceRecord, ...]
    final_evaluation: EvaluationResult
    memory_hits: tuple[MemoryHit, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.scenario_id.strip():
            raise ValueError("WriterInput.scenario_id must be non-empty.")
        if not self.objective.strip():
            raise ValueError("WriterInput.objective must be non-empty.")
        if not self.final_query.strip():
            raise ValueError("WriterInput.final_query must be non-empty.")
        if any(not item.strip() for item in self.refinement_history):
            raise ValueError("WriterInput.refinement_history cannot contain blanks.")

        evidence_ids = [item.evidence_id for item in self.evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("WriterInput.evidence cannot contain duplicate evidence IDs.")

        memory_ids = [item.evidence.evidence_id for item in self.memory_hits]
        if len(memory_ids) != len(set(memory_ids)):
            raise ValueError("WriterInput.memory_hits cannot contain duplicate evidence IDs.")

        available_evidence_ids = set(evidence_ids) | set(memory_ids)
        cited_evidence_ids = {
            citation.evidence_id
            for finding in (
                *self.final_evaluation.supported_findings,
                *self.final_evaluation.low_confidence_findings,
                *self.final_evaluation.memory_findings,
            )
            for citation in finding.citations
        }
        cited_evidence_ids.update(
            evidence_id
            for conflict in self.final_evaluation.conflicts
            for evidence_id in conflict.evidence_ids
        )
        cited_evidence_ids.update(
            evidence_id
            for conflict in self.final_evaluation.memory_conflicts
            for evidence_id in conflict.evidence_ids
        )
        missing = sorted(cited_evidence_ids - available_evidence_ids)
        if missing:
            joined = ", ".join(missing)
            raise ValueError(
                "WriterInput.final_evaluation cites evidence absent from finalized state: "
                f"{joined}."
            )


@dataclass(frozen=True, slots=True)
class MarkdownReport:
    title: str
    body: str

    def __post_init__(self) -> None:
        if not self.title.strip():
            raise ValueError("MarkdownReport.title must be non-empty.")
        if not self.body.strip():
            raise ValueError("MarkdownReport.body must be non-empty.")
