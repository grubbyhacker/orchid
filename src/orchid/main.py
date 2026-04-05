from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from orchid.config import AppRuntimeConfig
from orchid.providers.adapters import (
    OpenRouterConfigurationError,
    OpenRouterResponseError,
    RetrievalPolicyError,
    RetrievalResponseError,
    build_provider_bundle,
)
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
        evidence_store = ChromaEvidenceStore(
            path=runtime_config.storage.chroma_dir,
            memory_recall_limit=runtime_config.execution.memory_recall_limit,
            memory_similarity_threshold=runtime_config.execution.memory_similarity_threshold,
        )

    graph = build_research_graph(
        search_provider=bundle.search,
        evaluate_provider=bundle.evaluate,
        checkpointer=checkpointer,
        evidence_store=evidence_store,
        enable_memory_recall=runtime_config.execution.enable_memory_recall,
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


def build_inline_scenario(
    *,
    objective: str,
    constraints: tuple[str, ...],
    scenario_id: str | None = None,
    initial_query: str | None = None,
    expected_refinement: str | None = None,
    success_threshold: float = 0.8,
    seed_urls: tuple[str, ...] = (),
) -> ResearchScenario:
    normalized_objective = objective.strip()
    normalized_constraints = tuple(item.strip() for item in constraints if item.strip())
    if not normalized_objective:
        raise ValueError("Inline scenario objective must be non-empty.")
    if not normalized_constraints:
        raise ValueError("Inline scenario must include at least one constraint.")

    resolved_scenario_id = scenario_id.strip() if scenario_id else _slugify(normalized_objective)
    resolved_initial_query = (initial_query or normalized_objective).strip()
    resolved_expected_refinement = (
        expected_refinement or "add corroborating grounded evidence"
    ).strip()

    return ResearchScenario(
        scenario_id=resolved_scenario_id,
        objective=normalized_objective,
        initial_query=resolved_initial_query,
        base_constraints=normalized_constraints,
        expected_refinement=resolved_expected_refinement,
        success_threshold=success_threshold,
        seed_urls=tuple(item.strip() for item in seed_urls if item.strip()),
    )


def resolve_scenario_from_args(args: argparse.Namespace) -> ResearchScenario | None:
    has_inline_args = any(
        (
            args.objective,
            args.scenario_id,
            args.initial_query,
            args.constraint,
            args.expected_refinement,
            args.seed_url,
            args.success_threshold != 0.8,
        )
    )

    if args.scenario_file:
        if has_inline_args:
            raise ValueError(
                "Use either --scenario-file or inline scenario arguments, not both."
            )
        return load_scenario(args.scenario_file)

    if not has_inline_args:
        return None

    if not args.objective:
        raise ValueError("Inline scenario execution requires --objective.")

    return build_inline_scenario(
        scenario_id=args.scenario_id,
        objective=args.objective,
        initial_query=args.initial_query,
        constraints=tuple(args.constraint or ()),
        expected_refinement=args.expected_refinement,
        success_threshold=args.success_threshold,
        seed_urls=tuple(args.seed_url or ()),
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


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug[:80] or "orchid-scenario"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Orchid research pipeline.")
    parser.add_argument(
        "--scenario-file",
        type=Path,
        help="Path to a JSON file describing the research scenario.",
    )
    parser.add_argument(
        "--objective",
        help="Inline scenario objective for operator-driven runs.",
    )
    parser.add_argument(
        "--scenario-id",
        help="Inline scenario identifier. Defaults to a slug of the objective.",
    )
    parser.add_argument(
        "--initial-query",
        help="Initial query text for the inline scenario. Defaults to the objective.",
    )
    parser.add_argument(
        "--constraint",
        action="append",
        default=[],
        help="Constraint for the inline scenario. Repeat for multiple constraints.",
    )
    parser.add_argument(
        "--expected-refinement",
        help=(
            "Expected refinement hint for the inline scenario. "
            "Defaults to 'add corroborating grounded evidence'."
        ),
    )
    parser.add_argument(
        "--success-threshold",
        type=float,
        default=0.8,
        help="Success threshold for the inline scenario. Defaults to 0.8.",
    )
    parser.add_argument(
        "--seed-url",
        action="append",
        default=[],
        help="Seed URL for retrieval runs. Repeat for multiple URLs.",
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
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.verbose_retrieval:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        scenario = resolve_scenario_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        result = run_pipeline(
            runtime_config=AppRuntimeConfig.from_env(),
            scenario=scenario,
        )
    except (
        RetrievalPolicyError,
        RetrievalResponseError,
        OpenRouterConfigurationError,
        OpenRouterResponseError,
    ) as exc:
        print(f"orchid runtime error: {exc}", file=sys.stderr, flush=True)
        return 2
    print(result.report_path)
    if args.show_evidence_ledger:
        print(format_evidence_ledger(result.final_state["evidence"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
