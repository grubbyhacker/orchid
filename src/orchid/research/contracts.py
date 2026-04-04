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


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    status: EvaluationStatus
    score: float
    rationale: str
    missing_constraints: tuple[str, ...]
    next_query_hint: str | None = None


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
