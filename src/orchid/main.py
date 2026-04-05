from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from orchid.config import AppRuntimeConfig
from orchid.providers.adapters import build_provider_bundle
from orchid.research.checkpointing import FileCheckpointSaver
from orchid.research.contracts import (
    EvidenceRecord,
    ResearchScenario,
    build_synthetic_failure_then_refine_scenario,
)
from orchid.research.graph import build_initial_graph_state, build_research_graph
from orchid.research.memory import ChromaEvidenceStore
from orchid.writer.contracts import MarkdownReport
from orchid.writer.markdown import SimpleMarkdownWriter, build_writer_input


@dataclass(frozen=True, slots=True)
class PipelineRunResult:
    report: MarkdownReport
    report_path: Path
    final_state: dict[str, object]


def run_pipeline(
    *,
    runtime_config: AppRuntimeConfig,
    scenario: ResearchScenario | None = None,
) -> PipelineRunResult:
    active_scenario = scenario or build_synthetic_failure_then_refine_scenario()
    bundle = build_provider_bundle(runtime_config=runtime_config)

    checkpointer = None
    if runtime_config.execution.enable_checkpoints:
        checkpointer = FileCheckpointSaver(runtime_config.storage.checkpoint_path)

    evidence_store = None
    if runtime_config.execution.enable_chroma:
        evidence_store = ChromaEvidenceStore(path=runtime_config.storage.chroma_dir)

    graph = build_research_graph(
        search_provider=bundle.search,
        evaluate_provider=bundle.evaluate,
        checkpointer=checkpointer,
        evidence_store=evidence_store,
    )
    invoke_config = None
    if checkpointer is not None:
        invoke_config = {
            "configurable": {
                "thread_id": f"{active_scenario.scenario_id}-runtime",
            }
        }
    final_state = graph.invoke(
        build_initial_graph_state(active_scenario),
        config=invoke_config,
    )

    report = SimpleMarkdownWriter().write_report(build_writer_input(final_state))
    report_path = write_report(
        output_dir=runtime_config.storage.output_dir,
        scenario_id=active_scenario.scenario_id,
        report=report,
    )

    return PipelineRunResult(
        report=report,
        report_path=report_path,
        final_state=final_state,
    )


def write_report(
    *,
    output_dir: Path,
    scenario_id: str,
    report: MarkdownReport,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{scenario_id}.md"
    report_path.write_text(report.body, encoding="utf-8")
    return report_path


def load_scenario(path: Path) -> ResearchScenario:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ResearchScenario(
        scenario_id=str(payload["scenario_id"]),
        objective=str(payload["objective"]),
        initial_query=str(payload["initial_query"]),
        base_constraints=tuple(payload["base_constraints"]),
        expected_refinement=str(payload["expected_refinement"]),
        success_threshold=float(payload["success_threshold"]),
        seed_urls=tuple(payload.get("seed_urls", ())),
    )


def format_evidence_ledger(evidence: list[EvidenceRecord]) -> str:
    if not evidence:
        return "Evidence ledger: none"

    lines = ["Evidence ledger:"]
    for item in evidence:
        retrieved_at = item.retrieved_at or "n/a"
        domain = item.source_domain or "n/a"
        lines.append(
            " - "
            f"{item.evidence_id} | domain={domain} | retrieved_at={retrieved_at} | "
            f"url={item.source_uri}"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Orchid research pipeline.")
    parser.add_argument(
        "--scenario-file",
        type=Path,
        help="Path to a JSON file describing the research scenario.",
    )
    parser.add_argument(
        "--show-evidence-ledger",
        action="store_true",
        help="Print the final evidence ledger to stdout after the run.",
    )
    parser.add_argument(
        "--verbose-retrieval",
        action="store_true",
        help="Enable retrieval transport logs for live and replay fetches.",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.verbose_retrieval:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    scenario = load_scenario(args.scenario_file) if args.scenario_file else None
    result = run_pipeline(
        runtime_config=AppRuntimeConfig.from_env(),
        scenario=scenario,
    )
    print(result.report_path)
    if args.show_evidence_ledger:
        print(format_evidence_ledger(result.final_state["evidence"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
