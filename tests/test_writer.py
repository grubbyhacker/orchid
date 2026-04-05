from pathlib import Path

from orchid.providers.adapters import ProviderBackend, build_provider_bundle
from orchid.research.contracts import (
    EvidenceCitation,
    EvaluationResult,
    EvaluationStatus,
    EvidenceRecord,
    MemoryHit,
    ProvenanceFinding,
    build_synthetic_failure_then_refine_scenario,
)
from orchid.research.graph import build_initial_graph_state, build_research_graph
from orchid.writer.markdown import SimpleMarkdownWriter, build_writer_input
from orchid.writer.contracts import WriterInput


def test_markdown_writer_emits_required_sections_from_graph_result() -> None:
    cassette_dir = Path("data/cassettes")
    scenario = build_synthetic_failure_then_refine_scenario()
    bundle = build_provider_bundle(
        backend=ProviderBackend.SYNTHETIC,
        cassette_library_dir=cassette_dir,
    )
    graph = build_research_graph(
        search_provider=bundle.search,
        evaluate_provider=bundle.evaluate,
    )

    result = graph.invoke(build_initial_graph_state(scenario))
    writer_input = build_writer_input(result)
    report = SimpleMarkdownWriter().write_report(writer_input)

    assert report.title == "Report: synthetic-narrow-pipe"
    assert "## Objective" in report.body
    assert "## Final Query" in report.body
    assert "## Refinement History" in report.body
    assert "## Supported Conclusions" in report.body
    assert "## Low-Confidence Findings" in report.body
    assert "## Memory Context" in report.body
    assert "## Memory-Supported Findings" in report.body
    assert "## Open Gaps" in report.body
    assert "## Memory Conflicts" in report.body
    assert "## Evaluation Summary" in report.body
    assert "## References" in report.body
    assert "add mitigation details and concrete resolution evidence" in report.body
    assert "The refined evidence explains both the bottleneck and the mitigation path." in report.body
    assert "Available evidence supports: identify the bottleneck." in report.body
    assert "ev-1: Synthetic bottleneck mitigation." in report.body
    assert "ev-0" not in report.body


def test_markdown_writer_emits_memory_sections_and_reference_origin() -> None:
    current = EvidenceRecord(
        evidence_id="current-1",
        title="Current source",
        summary="Fresh evidence supports the runner controls claim.",
        source_uri="https://github.blog/current",
        source_domain="github.blog",
        retrieved_at="2026-04-04T00:00:00+00:00",
        supports_constraints=("runner controls",),
        quality_score=0.9,
    )
    memory_hit = MemoryHit(
        evidence=EvidenceRecord(
            evidence_id="memory-1",
            title="Prior firewall source",
            summary="Prior evidence supports the firewall settings claim.",
            source_uri="https://github.blog/memory",
            source_domain="github.blog",
            retrieved_at="2026-04-03T00:00:00+00:00",
            supports_constraints=("firewall settings",),
            quality_score=0.92,
        ),
        distance=0.0,
        source_iteration=0,
        source_query="older cloud agent query",
    )
    writer_input = WriterInput(
        scenario_id="memory-demo",
        objective="Summarize the memory-aware demo.",
        final_query="query",
        refinement_history=(),
        evidence=(current,),
        final_evaluation=EvaluationResult(
            status=EvaluationStatus.PASS,
            score=0.88,
            rationale="Fresh evidence plus recalled memory cover the active constraints.",
            missing_constraints=(),
            supported_findings=(
                ProvenanceFinding(
                    finding_id="runner",
                    statement="Current evidence supports runner controls.",
                    citations=(EvidenceCitation(evidence_id="current-1", note="current"),),
                    confidence_score=0.9,
                ),
            ),
            memory_findings=(
                ProvenanceFinding(
                    finding_id="memory-firewall",
                    statement="Recalled prior evidence supports firewall settings.",
                    citations=(EvidenceCitation(evidence_id="memory-1", note="memory"),),
                    confidence_score=0.92,
                ),
            ),
            memory_summary="Recalled prior evidence strengthened the firewall settings coverage.",
        ),
        memory_hits=(memory_hit,),
    )

    report = SimpleMarkdownWriter().write_report(writer_input)

    assert "Recalled prior evidence strengthened the firewall settings coverage." in report.body
    assert "Recalled prior evidence supports firewall settings." in report.body
    assert "Origin=memory." in report.body
