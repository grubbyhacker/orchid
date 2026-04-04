from orchid.research.contracts import (
    EvaluationResult,
    EvaluationStatus,
    EvidenceRecord,
    ResearchState,
    SearchRequest,
    build_synthetic_failure_then_refine_scenario,
)
from orchid.writer.contracts import MarkdownReport, WriterInput


def test_synthetic_scenario_is_narrow_and_refinement_oriented() -> None:
    scenario = build_synthetic_failure_then_refine_scenario()

    assert scenario.scenario_id == "synthetic-narrow-pipe"
    assert scenario.initial_query == "Find evidence about a synthetic pipeline bottleneck."
    assert scenario.expected_refinement == (
        "include mitigation details and concrete resolution evidence"
    )
    assert scenario.success_threshold == 0.8


def test_research_state_exposes_latest_evaluation() -> None:
    state = ResearchState(
        scenario_id="synthetic-narrow-pipe",
        objective="Test objective",
        active_query="initial query",
        active_constraints=("constraint-a",),
    )

    assert state.latest_evaluation is None

    evaluation = EvaluationResult(
        status=EvaluationStatus.REFINE,
        score=0.4,
        rationale="Missing mitigation detail.",
        missing_constraints=("constraint-b",),
        next_query_hint="add mitigation detail",
    )
    state.evaluations.append(evaluation)

    assert state.latest_evaluation is evaluation


def test_writer_input_preserves_structured_finalized_output() -> None:
    evidence = EvidenceRecord(
        evidence_id="ev-1",
        title="Synthetic bottleneck",
        summary="Initial evidence lacks mitigation detail.",
        source_uri="cassette://synthetic/ev-1",
        source_domain="synthetic",
        retrieved_at="2026-04-04T00:00:00+00:00",
        supports_constraints=("identify the bottleneck",),
        quality_score=0.55,
    )
    evaluation = EvaluationResult(
        status=EvaluationStatus.PASS,
        score=0.9,
        rationale="The refined evidence satisfies the narrow scenario.",
        missing_constraints=(),
    )

    writer_input = WriterInput(
        scenario_id="synthetic-narrow-pipe",
        objective="Summarize the synthetic research result.",
        final_query="refined query",
        refinement_history=("add mitigation detail",),
        evidence=(evidence,),
        final_evaluation=evaluation,
    )
    report = MarkdownReport(title="Synthetic Report", body="# Synthetic Report")

    assert writer_input.refinement_history == ("add mitigation detail",)
    assert writer_input.final_evaluation.status is EvaluationStatus.PASS
    assert report.title == "Synthetic Report"


def test_search_request_captures_iteration_specific_constraints() -> None:
    request = SearchRequest(
        scenario_id="synthetic-narrow-pipe",
        objective="Test objective",
        query_text="refined query",
        constraints=("identify bottleneck", "include mitigation details"),
        iteration=1,
        seed_urls=("https://allowed.source.test/page-one",),
    )

    assert request.iteration == 1
    assert request.constraints[-1] == "include mitigation details"
    assert request.seed_urls == ("https://allowed.source.test/page-one",)
