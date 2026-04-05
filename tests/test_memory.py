from pathlib import Path

from orchid.providers.adapters import ProviderBackend, build_provider_bundle
from orchid.research.contracts import (
    SearchRequest,
    build_synthetic_failure_then_refine_scenario,
)
from orchid.research.graph import build_initial_graph_state, build_research_graph
from orchid.research.memory import ChromaEvidenceStore


def test_chroma_store_persists_evidence_across_fresh_instances(tmp_path: Path) -> None:
    scenario = build_synthetic_failure_then_refine_scenario()
    bundle = build_provider_bundle(
        backend=ProviderBackend.SYNTHETIC,
        cassette_library_dir=Path("data/cassettes"),
    )
    evidence = bundle.search.search(
        SearchRequest(
            scenario_id=scenario.scenario_id,
            objective=scenario.objective,
            query_text=scenario.initial_query,
            constraints=scenario.base_constraints,
            iteration=0,
        )
    )
    store_path = tmp_path / "chroma-store"
    store = ChromaEvidenceStore(path=store_path)
    store.store_search_results(
        scenario_id=scenario.scenario_id,
        iteration=0,
        query_text=scenario.initial_query,
        evidence=evidence,
    )

    reopened = ChromaEvidenceStore(path=store_path)
    persisted = reopened.list_evidence(scenario_id=scenario.scenario_id)
    matches = reopened.query_evidence(
        scenario_id=scenario.scenario_id,
        query_text="synthetic pipeline bottleneck mitigation",
        n_results=1,
    )

    assert [item.evidence_id for item in persisted] == ["ev-0"]
    assert persisted[0].summary == (
        "The first search result identifies a bottleneck but does not include mitigation detail."
    )
    assert matches[0].evidence_id == "ev-0"
    assert matches[0].metadata["iteration"] == 0
    recalled = reopened.recall_relevant_evidence(
        scenario_id=scenario.scenario_id,
        query_text="synthetic pipeline bottleneck mitigation",
        active_constraints=("identify the bottleneck",),
        iteration=1,
    )
    assert recalled[0].evidence.evidence_id == "ev-0"
    assert recalled[0].source_iteration == 0


def test_langgraph_persists_both_search_iterations_to_chroma(tmp_path: Path) -> None:
    scenario = build_synthetic_failure_then_refine_scenario()
    bundle = build_provider_bundle(
        backend=ProviderBackend.SYNTHETIC,
        cassette_library_dir=Path("data/cassettes"),
    )
    store_path = tmp_path / "graph-chroma-store"
    graph = build_research_graph(
        search_provider=bundle.search,
        evaluate_provider=bundle.evaluate,
        evidence_store=ChromaEvidenceStore(path=store_path),
    )

    result = graph.invoke(build_initial_graph_state(scenario))
    reopened = ChromaEvidenceStore(path=store_path)
    persisted = reopened.list_evidence(scenario_id=scenario.scenario_id)
    matches = reopened.query_evidence(
        scenario_id=scenario.scenario_id,
        query_text="resolution path and mitigation details",
        n_results=1,
    )

    assert result["finalized"] is True
    assert {item.evidence_id for item in persisted} == {"ev-0", "ev-1"}
    assert matches[0].evidence_id == "ev-1"


def test_langgraph_recalls_prior_memory_on_follow_up_run(tmp_path: Path) -> None:
    scenario = build_synthetic_failure_then_refine_scenario()
    bundle = build_provider_bundle(
        backend=ProviderBackend.SYNTHETIC,
        cassette_library_dir=Path("data/cassettes"),
    )
    store_path = tmp_path / "memory-aware-store"
    store = ChromaEvidenceStore(path=store_path)
    graph = build_research_graph(
        search_provider=bundle.search,
        evaluate_provider=bundle.evaluate,
        evidence_store=store,
    )

    first_result = graph.invoke(build_initial_graph_state(scenario))
    second_result = graph.invoke(build_initial_graph_state(scenario))

    assert first_result["finalized"] is True
    assert second_result["recalled_memory"]
    assert second_result["recalled_memory"][0].evidence.evidence_id in {"ev-0", "ev-1"}
