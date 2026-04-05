from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EvaluationStatus(str, Enum):
    PASS = "pass"
    REFINE = "refine"


@dataclass(frozen=True, slots=True)
class SearchRequest:
    scenario_id: str
    objective: str
    query_text: str
    constraints: tuple[str, ...]
    iteration: int
    seed_urls: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    evidence_id: str
    title: str
    summary: str
    source_uri: str
    supports_constraints: tuple[str, ...]
    quality_score: float
    source_domain: str | None = None
    retrieved_at: str | None = None

    def __post_init__(self) -> None:
        if not self.evidence_id.strip():
            raise ValueError("EvidenceRecord.evidence_id must be non-empty.")
        if not self.title.strip():
            raise ValueError("EvidenceRecord.title must be non-empty.")
        if not self.summary.strip():
            raise ValueError("EvidenceRecord.summary must be non-empty.")
        if not self.source_uri.strip():
            raise ValueError("EvidenceRecord.source_uri must be non-empty.")
        if not 0.0 <= self.quality_score <= 1.0:
            raise ValueError("EvidenceRecord.quality_score must be between 0.0 and 1.0.")
        if any(not item.strip() for item in self.supports_constraints):
            raise ValueError("EvidenceRecord.supports_constraints cannot contain blanks.")


@dataclass(frozen=True, slots=True)
class MemoryHit:
    evidence: EvidenceRecord
    distance: float
    source_iteration: int
    source_query: str

    def __post_init__(self) -> None:
        if self.distance < 0.0:
            raise ValueError("MemoryHit.distance must be non-negative.")
        if self.source_iteration < 0:
            raise ValueError("MemoryHit.source_iteration must be non-negative.")
        if not self.source_query.strip():
            raise ValueError("MemoryHit.source_query must be non-empty.")


@dataclass(frozen=True, slots=True)
class EvidenceCitation:
    evidence_id: str
    note: str

    def __post_init__(self) -> None:
        if not self.evidence_id.strip():
            raise ValueError("EvidenceCitation.evidence_id must be non-empty.")
        if not self.note.strip():
            raise ValueError("EvidenceCitation.note must be non-empty.")


@dataclass(frozen=True, slots=True)
class ProvenanceFinding:
    finding_id: str
    statement: str
    citations: tuple[EvidenceCitation, ...]
    confidence_score: float

    def __post_init__(self) -> None:
        if not self.finding_id.strip():
            raise ValueError("ProvenanceFinding.finding_id must be non-empty.")
        if not self.statement.strip():
            raise ValueError("ProvenanceFinding.statement must be non-empty.")
        if not self.citations:
            raise ValueError("ProvenanceFinding.citations must not be empty.")
        if not 0.0 <= self.confidence_score <= 1.0:
            raise ValueError(
                "ProvenanceFinding.confidence_score must be between 0.0 and 1.0."
            )
        citation_ids = [item.evidence_id for item in self.citations]
        if len(citation_ids) != len(set(citation_ids)):
            raise ValueError("ProvenanceFinding.citations cannot repeat evidence IDs.")


@dataclass(frozen=True, slots=True)
class UnresolvedGap:
    constraint: str
    explanation: str

    def __post_init__(self) -> None:
        if not self.constraint.strip():
            raise ValueError("UnresolvedGap.constraint must be non-empty.")
        if not self.explanation.strip():
            raise ValueError("UnresolvedGap.explanation must be non-empty.")


@dataclass(frozen=True, slots=True)
class EvidenceConflict:
    summary: str
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.summary.strip():
            raise ValueError("EvidenceConflict.summary must be non-empty.")
        if not self.evidence_ids:
            raise ValueError("EvidenceConflict.evidence_ids must not be empty.")
        if any(not item.strip() for item in self.evidence_ids):
            raise ValueError("EvidenceConflict.evidence_ids cannot contain blanks.")
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("EvidenceConflict.evidence_ids cannot repeat values.")


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    status: EvaluationStatus
    score: float
    rationale: str
    missing_constraints: tuple[str, ...]
    next_query_hint: str | None = None
    supported_findings: tuple[ProvenanceFinding, ...] = ()
    low_confidence_findings: tuple[ProvenanceFinding, ...] = ()
    unresolved_gaps: tuple[UnresolvedGap, ...] = ()
    conflicts: tuple[EvidenceConflict, ...] = ()
    open_questions: tuple[str, ...] = ()
    memory_findings: tuple[ProvenanceFinding, ...] = ()
    memory_summary: str | None = None
    memory_conflicts: tuple[EvidenceConflict, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("EvaluationResult.score must be between 0.0 and 1.0.")
        if not self.rationale.strip():
            raise ValueError("EvaluationResult.rationale must be non-empty.")
        if any(not item.strip() for item in self.missing_constraints):
            raise ValueError("EvaluationResult.missing_constraints cannot contain blanks.")
        if self.next_query_hint is not None and not self.next_query_hint.strip():
            raise ValueError("EvaluationResult.next_query_hint cannot be blank.")
        if any(not item.strip() for item in self.open_questions):
            raise ValueError("EvaluationResult.open_questions cannot contain blanks.")
        if self.memory_summary is not None and not self.memory_summary.strip():
            raise ValueError("EvaluationResult.memory_summary cannot be blank.")


@dataclass(frozen=True, slots=True)
class ResearchScenario:
    scenario_id: str
    objective: str
    initial_query: str
    base_constraints: tuple[str, ...]
    expected_refinement: str
    success_threshold: float
    seed_urls: tuple[str, ...] = ()


@dataclass(slots=True)
class ResearchState:
    scenario_id: str
    objective: str
    active_query: str
    active_constraints: tuple[str, ...]
    iteration: int = 0
    evidence: list[EvidenceRecord] = field(default_factory=list)
    recalled_memory: list[MemoryHit] = field(default_factory=list)
    evaluations: list[EvaluationResult] = field(default_factory=list)
    refinement_history: list[str] = field(default_factory=list)

    @property
    def latest_evaluation(self) -> EvaluationResult | None:
        if not self.evaluations:
            return None
        return self.evaluations[-1]


def build_synthetic_failure_then_refine_scenario() -> ResearchScenario:
    """Returns the narrow fixed scenario for milestone 1 tests."""

    return ResearchScenario(
        scenario_id="synthetic-narrow-pipe",
        objective="Explain why the synthetic pipeline bottleneck occurs and how refinement resolves it.",
        initial_query="Find evidence about a synthetic pipeline bottleneck.",
        base_constraints=(
            "identify the bottleneck",
            "show why the first pass is insufficient",
        ),
        expected_refinement="include mitigation details and concrete resolution evidence",
        success_threshold=0.8,
    )
