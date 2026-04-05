from __future__ import annotations

from typing import TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from orchid.providers.contracts import EvaluateProvider, SearchProvider
from orchid.research.contracts import (
    EvaluationStatus,
    EvidenceRecord,
    EvaluationResult,
    ResearchScenario,
    SearchRequest,
)
from orchid.research.memory import ChromaEvidenceStore


class ResearchGraphState(TypedDict):
    scenario: ResearchScenario
    active_query: str
    active_constraints: tuple[str, ...]
    iteration: int
    evidence: list[EvidenceRecord]
    evaluations: list[EvaluationResult]
    refinement_history: list[str]
    finalized: bool


def build_initial_graph_state(scenario: ResearchScenario) -> ResearchGraphState:
    return {
        "scenario": scenario,
        "active_query": scenario.initial_query,
        "active_constraints": scenario.base_constraints,
        "iteration": 0,
        "evidence": [],
        "evaluations": [],
        "refinement_history": [],
        "finalized": False,
    }


def build_research_graph(
    *,
    search_provider: SearchProvider,
    evaluate_provider: EvaluateProvider,
    checkpointer: BaseCheckpointSaver | None = None,
    evidence_store: ChromaEvidenceStore | None = None,
):
    graph = StateGraph(ResearchGraphState)

    def search_node(state: ResearchGraphState) -> dict[str, object]:
        scenario = state["scenario"]
        evidence = search_provider.search(
            SearchRequest(
                scenario_id=scenario.scenario_id,
                objective=scenario.objective,
                query_text=state["active_query"],
                constraints=state["active_constraints"],
                iteration=state["iteration"],
                seed_urls=scenario.seed_urls,
            )
        )
        if evidence_store is not None:
            evidence_store.store_search_results(
                scenario_id=scenario.scenario_id,
                iteration=state["iteration"],
                query_text=state["active_query"],
                evidence=evidence,
            )
        return {"evidence": evidence}

    def evaluate_node(state: ResearchGraphState) -> dict[str, object]:
        scenario = state["scenario"]
        evaluation = evaluate_provider.evaluate(
            scenario_id=scenario.scenario_id,
            objective=scenario.objective,
            evidence=state["evidence"],
            active_constraints=state["active_constraints"],
            iteration=state["iteration"],
        )
        return {"evaluations": [*state["evaluations"], evaluation]}

    def refine_node(state: ResearchGraphState) -> dict[str, object]:
        latest = state["evaluations"][-1]
        refinement_hint = latest.next_query_hint or state["scenario"].expected_refinement
        merged_constraints = tuple(
            dict.fromkeys(
                [*state["active_constraints"], *latest.missing_constraints]
            )
        )
        return {
            "active_query": f"{state['active_query']} | {refinement_hint}",
            "active_constraints": merged_constraints,
            "iteration": state["iteration"] + 1,
            "refinement_history": [*state["refinement_history"], refinement_hint],
        }

    def finalize_node(_state: ResearchGraphState) -> dict[str, object]:
        return {"finalized": True}

    def route_after_evaluation(state: ResearchGraphState) -> str:
        latest = state["evaluations"][-1]
        if latest.status is EvaluationStatus.REFINE:
            return "refine"
        return "finalize"

    graph.add_node("search", search_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("refine", refine_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "search")
    graph.add_edge("search", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        route_after_evaluation,
        {
            "refine": "refine",
            "finalize": "finalize",
        },
    )
    graph.add_edge("refine", "search")
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer)
