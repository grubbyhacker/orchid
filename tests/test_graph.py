from pathlib import Path

from orchid.providers.adapters import ProviderBackend, build_provider_bundle
from orchid.research.contracts import EvaluationStatus, build_synthetic_failure_then_refine_scenario
from orchid.research.graph import build_initial_graph_state, build_research_graph


def test_langgraph_flow_refines_once_then_succeeds() -> None:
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

    assert result["finalized"] is True
    assert result["iteration"] == 1
    assert len(result["evaluations"]) == 2
    assert result["evaluations"][0].status is EvaluationStatus.REFINE
    assert result["evaluations"][1].status is EvaluationStatus.PASS
    assert result["refinement_history"] == [
        "add mitigation details and concrete resolution evidence"
    ]
    assert result["evidence"][0].evidence_id == "ev-1"
