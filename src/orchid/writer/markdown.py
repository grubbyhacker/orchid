from __future__ import annotations

from dataclasses import dataclass

from orchid.providers.contracts import WriterProvider
from orchid.research.graph import ResearchGraphState
from orchid.writer.contracts import MarkdownReport, WriterInput


def build_writer_input(state: ResearchGraphState) -> WriterInput:
    if not state["evaluations"]:
        raise ValueError("Cannot build writer input without at least one evaluation.")
    final_evaluation = state["evaluations"][-1]
    return WriterInput(
        scenario_id=state["scenario"].scenario_id,
        objective=state["scenario"].objective,
        final_query=state["active_query"],
        refinement_history=tuple(state["refinement_history"]),
        evidence=tuple(state["evidence"]),
        memory_hits=tuple(state["recalled_memory"]),
        final_evaluation=final_evaluation,
    )


@dataclass(frozen=True, slots=True)
class SimpleMarkdownWriter(WriterProvider):
    """Deterministic provenance-aware Markdown writer."""

    def write_report(self, writer_input: WriterInput) -> MarkdownReport:
        refinement_lines = "\n".join(
            f"- {item}" for item in writer_input.refinement_history
        ) or "- none"
        supported_lines = self._format_findings(writer_input, use_low_confidence=False)
        low_confidence_lines = self._format_findings(writer_input, use_low_confidence=True)
        memory_lines = self._format_memory_findings(writer_input)
        memory_summary = writer_input.final_evaluation.memory_summary or "- none"
        gap_lines = "\n".join(
            f"- {item.constraint}: {item.explanation}"
            for item in writer_input.final_evaluation.unresolved_gaps
        ) or "- none"
        open_question_lines = "\n".join(
            f"- {item}" for item in writer_input.final_evaluation.open_questions
        ) or "- none"
        conflict_lines = "\n".join(
            f"- {item.summary} [{', '.join(item.evidence_ids)}]"
            for item in writer_input.final_evaluation.conflicts
        ) or "- none"
        memory_conflict_lines = "\n".join(
            f"- {item.summary} [{', '.join(item.evidence_ids)}]"
            for item in writer_input.final_evaluation.memory_conflicts
        ) or "- none"
        reference_lines = self._format_references(writer_input)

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
                "## Supported Conclusions",
                supported_lines,
                "",
                "## Low-Confidence Findings",
                low_confidence_lines,
                "",
                "## Memory Context",
                memory_summary,
                "",
                "## Memory-Supported Findings",
                memory_lines,
                "",
                "## Open Gaps",
                gap_lines,
                "",
                "## Open Questions",
                open_question_lines,
                "",
                "## Conflicting Evidence",
                conflict_lines,
                "",
                "## Memory Conflicts",
                memory_conflict_lines,
                "",
                "## Evaluation Summary",
                writer_input.final_evaluation.rationale,
                "",
                f"Final score: {writer_input.final_evaluation.score:.2f}",
                "",
                "## References",
                reference_lines,
            ]
        )
        return MarkdownReport(
            title=f"Report: {writer_input.scenario_id}",
            body=body,
        )

    def _format_findings(
        self,
        writer_input: WriterInput,
        *,
        use_low_confidence: bool,
    ) -> str:
        findings = (
            writer_input.final_evaluation.low_confidence_findings
            if use_low_confidence
            else writer_input.final_evaluation.supported_findings
        )
        if not findings:
            return "- none"

        lines: list[str] = []
        for finding in findings:
            citation_labels = ", ".join(
                f"{citation.evidence_id}: {citation.note}" for citation in finding.citations
            )
            lines.append(
                "- "
                f"{finding.statement} "
                f"(confidence={finding.confidence_score:.2f}; citations=[{citation_labels}])"
            )
        return "\n".join(lines)

    def _format_references(self, writer_input: WriterInput) -> str:
        cited_ids = {
            citation.evidence_id
            for finding in (
                *writer_input.final_evaluation.supported_findings,
                *writer_input.final_evaluation.low_confidence_findings,
                *writer_input.final_evaluation.memory_findings,
            )
            for citation in finding.citations
        }
        cited_ids.update(
            evidence_id
            for conflict in writer_input.final_evaluation.conflicts
            for evidence_id in conflict.evidence_ids
        )
        cited_ids.update(
            evidence_id
            for conflict in writer_input.final_evaluation.memory_conflicts
            for evidence_id in conflict.evidence_ids
        )
        referenced_evidence = {
            item.evidence_id: ("current", item)
            for item in writer_input.evidence
            if item.evidence_id in cited_ids
        }
        for hit in writer_input.memory_hits:
            if hit.evidence.evidence_id not in cited_ids:
                continue
            referenced_evidence.setdefault(hit.evidence.evidence_id, ("memory", hit.evidence))
        if not referenced_evidence:
            return "- none"

        lines: list[str] = []
        for source_kind, item in referenced_evidence.values():
            domain = item.source_domain or "n/a"
            retrieved_at = item.retrieved_at or "n/a"
            lines.append(
                "- "
                f"{item.evidence_id}: {item.title}. "
                f"Source={item.source_uri}. Domain={domain}. Retrieved={retrieved_at}. "
                f"Origin={source_kind}."
            )
        return "\n".join(lines)

    def _format_memory_findings(self, writer_input: WriterInput) -> str:
        findings = writer_input.final_evaluation.memory_findings
        if not findings:
            return "- none"

        lines: list[str] = []
        for finding in findings:
            citation_labels = ", ".join(
                f"{citation.evidence_id}: {citation.note}" for citation in finding.citations
            )
            lines.append(
                "- "
                f"{finding.statement} "
                f"(confidence={finding.confidence_score:.2f}; citations=[{citation_labels}])"
            )
        return "\n".join(lines)
