from pathlib import Path

from orchid.providers.adapters import ProviderBackend, build_provider_bundle
from orchid.research.contracts import build_synthetic_failure_then_refine_scenario
from orchid.research.graph import build_initial_graph_state, build_research_graph
from orchid.writer.markdown import SimpleMarkdownWriter, build_writer_input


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
    assert "## Open Gaps" in report.body
    assert "## Evaluation Summary" in report.body
    assert "## References" in report.body
    assert "add mitigation details and concrete resolution evidence" in report.body
    assert "The refined evidence explains both the bottleneck and the mitigation path." in report.body
    assert "Available evidence supports: identify the bottleneck." in report.body
    assert "ev-1: Synthetic bottleneck mitigation." in report.body
    assert "ev-0" not in report.body
