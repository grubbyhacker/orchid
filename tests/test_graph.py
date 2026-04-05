from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from pathlib import Path

from orchid.providers.adapters import ProviderBackend, build_provider_bundle
from orchid.research.contracts import (
    EvaluationStatus,
    EvidenceRecord,
    MemoryHit,
    build_synthetic_failure_then_refine_scenario,
)
from orchid.research.checkpointing import FileCheckpointSaver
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
    assert result["evaluations"][0].supported_findings[0].citations[0].evidence_id == "ev-0"
    assert result["evaluations"][0].unresolved_gaps[0].constraint == (
        "include mitigation details and concrete resolution evidence"
    )
    assert result["evaluations"][1].supported_findings[0].citations[0].evidence_id == "ev-1"
    assert result["evaluations"][1].unresolved_gaps == ()


def test_langgraph_checkpoint_resume_persists_and_completes(tmp_path: Path) -> None:
    cassette_dir = Path("data/cassettes")
    scenario = build_synthetic_failure_then_refine_scenario()
    bundle = build_provider_bundle(
        backend=ProviderBackend.SYNTHETIC,
        cassette_library_dir=cassette_dir,
    )
    checkpoint_path = tmp_path / "checkpoints.pkl"
    config = {"configurable": {"thread_id": "synthetic-thread"}}

    first_graph = build_research_graph(
        search_provider=bundle.search,
        evaluate_provider=bundle.evaluate,
        checkpointer=FileCheckpointSaver(checkpoint_path),
    )
    interrupted = first_graph.invoke(
        build_initial_graph_state(scenario),
        config=config,
        interrupt_after=["evaluate"],
    )
    snapshot = first_graph.get_state(config)

    assert interrupted["finalized"] is False
    assert len(interrupted["evaluations"]) == 1
    assert interrupted["evaluations"][0].status is EvaluationStatus.REFINE
    assert snapshot.next == ("refine",)
    assert checkpoint_path.exists()
    assert checkpoint_path.stat().st_size > 0

    resumed_graph = build_research_graph(
        search_provider=bundle.search,
        evaluate_provider=bundle.evaluate,
        checkpointer=FileCheckpointSaver(checkpoint_path),
    )
    result = resumed_graph.invoke(None, config=config)

    assert result["finalized"] is True
    assert result["iteration"] == 1
    assert len(result["evaluations"]) == 2
    assert result["evaluations"][1].status is EvaluationStatus.PASS
    assert result["evaluations"][1].supported_findings


def test_file_checkpoint_saver_restores_memory_hits_on_resume(tmp_path: Path) -> None:
    class MemoryState(TypedDict):
        recalled_memory: list[MemoryHit]
        resumed_evidence_id: str

    def remember_node(_state: MemoryState) -> dict[str, object]:
        return {
            "recalled_memory": [
                MemoryHit(
                    evidence=EvidenceRecord(
                        evidence_id="memory-0",
                        title="Saved evidence",
                        summary="Checkpointed recalled memory.",
                        source_uri="https://allowed.source.test/memory-0",
                        supports_constraints=("constraint-a",),
                        quality_score=0.9,
                    ),
                    distance=0.1,
                    source_iteration=0,
                    source_query="checkpoint query",
                )
            ]
        }

    def consume_node(state: MemoryState) -> dict[str, object]:
        return {"resumed_evidence_id": state["recalled_memory"][0].evidence.evidence_id}

    graph = StateGraph(MemoryState)
    graph.add_node("remember", remember_node)
    graph.add_node("consume", consume_node)
    graph.add_edge(START, "remember")
    graph.add_edge("remember", "consume")
    graph.add_edge("consume", END)

    checkpoint_path = tmp_path / "memory-checkpoints.pkl"
    compiled = graph.compile(checkpointer=FileCheckpointSaver(checkpoint_path))
    config = {"configurable": {"thread_id": "memory-thread"}}

    interrupted = compiled.invoke(
        {"recalled_memory": [], "resumed_evidence_id": ""},
        config=config,
        interrupt_after=["remember"],
    )

    assert interrupted["recalled_memory"][0].evidence.evidence_id == "memory-0"

    resumed = graph.compile(checkpointer=FileCheckpointSaver(checkpoint_path)).invoke(
        None,
        config=config,
    )

    assert resumed["resumed_evidence_id"] == "memory-0"
