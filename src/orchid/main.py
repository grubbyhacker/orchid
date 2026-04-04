from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from orchid.config import AppRuntimeConfig
from orchid.providers.adapters import build_provider_bundle
from orchid.research.checkpointing import FileCheckpointSaver
from orchid.research.contracts import ResearchScenario, build_synthetic_failure_then_refine_scenario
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


def main() -> int:
    result = run_pipeline(runtime_config=AppRuntimeConfig.from_env())
    print(result.report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
