from __future__ import annotations

from dataclasses import dataclass

from orchid.providers.contracts import WriterProvider
from orchid.research.graph import ResearchGraphState
from orchid.writer.contracts import MarkdownReport, WriterInput


def build_writer_input(state: ResearchGraphState) -> WriterInput:
    final_evaluation = state["evaluations"][-1]
    return WriterInput(
        scenario_id=state["scenario"].scenario_id,
        objective=state["scenario"].objective,
        final_query=state["active_query"],
        refinement_history=tuple(state["refinement_history"]),
        evidence=tuple(state["evidence"]),
        final_evaluation=final_evaluation,
    )


@dataclass(frozen=True, slots=True)
class SimpleMarkdownWriter(WriterProvider):
    """Narrow typed writer boundary for milestone 1."""

    def write_report(self, writer_input: WriterInput) -> MarkdownReport:
        evidence_lines = "\n".join(
            f"- {item.title}: {item.summary} ({item.source_uri})"
            for item in writer_input.evidence
        )
        refinement_lines = "\n".join(
            f"- {item}" for item in writer_input.refinement_history
        ) or "- none"

        body = "\n".join(
            [
                f"# Report: {writer_input.scenario_id}",
                "",
                "## Objective",
                writer_input.objective,
                "",
                "## Final Query",
                writer_input.final_query,
                "",
                "## Refinement History",
                refinement_lines,
                "",
                "## Evidence",
                evidence_lines,
                "",
                "## Narrow Pipe Analysis",
                writer_input.final_evaluation.rationale,
                "",
                f"Final score: {writer_input.final_evaluation.score:.2f}",
            ]
        )
        return MarkdownReport(
            title=f"Report: {writer_input.scenario_id}",
            body=body,
        )
