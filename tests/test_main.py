import json
import os
from argparse import Namespace
from pathlib import Path
import subprocess
import sys

from orchid.config import AppRuntimeConfig, ExecutionRuntimeConfig, ProviderRuntimeConfig, StorageRuntimeConfig
from orchid.main import (
    build_inline_scenario,
    format_evidence_ledger,
    load_scenario,
    resolve_scenario_from_args,
    run_pipeline,
)
from orchid.research.contracts import EvidenceRecord


def test_run_pipeline_bootstraps_from_runtime_config_and_writes_artifacts(
    tmp_path: Path,
) -> None:
    runtime_config = AppRuntimeConfig(
        provider=ProviderRuntimeConfig(),
        execution=ExecutionRuntimeConfig(
            enable_checkpoints=True,
            enable_chroma=True,
        ),
        storage=StorageRuntimeConfig(
            cassette_library_dir=Path("data/cassettes"),
            checkpoint_path=tmp_path / "checkpoints" / "state.pkl",
            chroma_dir=tmp_path / "chroma",
            output_dir=tmp_path / "outputs",
        ),
    )

    result = run_pipeline(runtime_config=runtime_config)

    assert result.report_path == tmp_path / "outputs" / "synthetic-narrow-pipe.md"
    assert result.report_path.exists()
    assert "## Supported Conclusions" in result.report.body
    assert "## References" in result.report.body
    assert result.final_state["finalized"] is True
    assert runtime_config.storage.checkpoint_path.exists()
    assert runtime_config.storage.chroma_dir.exists()


def test_load_scenario_reads_seed_urls(tmp_path: Path) -> None:
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(
        json.dumps(
            {
                "scenario_id": "demo-topic",
                "objective": "Research a recent event.",
                "initial_query": "Find grounded evidence about the event.",
                "base_constraints": ["identify the event", "confirm the date"],
                "expected_refinement": "add corroborating evidence",
                "success_threshold": 0.8,
                "seed_urls": ["https://allowed.source.test/page-one"],
            }
        ),
        encoding="utf-8",
    )

    scenario = load_scenario(scenario_path)

    assert scenario.scenario_id == "demo-topic"
    assert scenario.seed_urls == ("https://allowed.source.test/page-one",)


def test_format_evidence_ledger_includes_url_and_timestamp() -> None:
    ledger = format_evidence_ledger(
        [
            EvidenceRecord(
                evidence_id="retrieval-0-0",
                title="Recent topic",
                summary="Grounded evidence.",
                source_uri="https://allowed.source.test/page-one",
                supports_constraints=("identify the event",),
                quality_score=0.9,
                source_domain="allowed.source.test",
                retrieved_at="2026-04-04T22:00:00+00:00",
            )
        ]
    )

    assert "retrieval-0-0" in ledger
    assert "allowed.source.test" in ledger
    assert "2026-04-04T22:00:00+00:00" in ledger


def test_build_inline_scenario_defaults_operator_facing_fields() -> None:
    scenario = build_inline_scenario(
        objective="Explain the release notes for a grounded retrieval demo.",
        constraints=("release date", "supported feature"),
    )

    assert scenario.scenario_id == "explain-the-release-notes-for-a-grounded-retrieval-demo"
    assert scenario.initial_query == scenario.objective
    assert scenario.expected_refinement == "add corroborating grounded evidence"
    assert scenario.success_threshold == 0.8


def test_resolve_scenario_from_args_rejects_mixed_file_and_inline_modes(tmp_path: Path) -> None:
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(
        json.dumps(
            {
                "scenario_id": "demo-topic",
                "objective": "Research a recent event.",
                "initial_query": "Find grounded evidence about the event.",
                "base_constraints": ["identify the event"],
                "expected_refinement": "add corroborating evidence",
                "success_threshold": 0.8,
            }
        ),
        encoding="utf-8",
    )

    args = Namespace(
        scenario_file=scenario_path,
        objective="Inline objective",
        scenario_id=None,
        initial_query=None,
        constraint=[],
        expected_refinement=None,
        seed_url=[],
        success_threshold=0.8,
    )

    try:
        resolve_scenario_from_args(args)
    except ValueError as exc:
        assert "either --scenario-file or inline scenario arguments" in str(exc)
    else:  # pragma: no cover - defensive guard
        raise AssertionError("Expected mixed scenario modes to be rejected.")


def test_cli_entrypoint_runs_end_to_end_as_external_process(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(repo_root / "src"),
            "ORCHID_PROVIDER_BACKEND": "synthetic",
            "ORCHID_CASSETTE_DIR": str(repo_root / "data" / "cassettes"),
            "ORCHID_OUTPUT_DIR": str(tmp_path / "outputs"),
            "ORCHID_CHECKPOINT_PATH": str(tmp_path / "checkpoints" / "state.pkl"),
            "ORCHID_CHROMA_DIR": str(tmp_path / "chroma"),
            "ORCHID_ENABLE_CHECKPOINTS": "false",
            "ORCHID_ENABLE_CHROMA": "false",
        }
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "orchid.main",
            "--show-evidence-ledger",
        ],
        cwd=repo_root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr

    stdout_lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert stdout_lines

    report_path = Path(stdout_lines[0])
    assert report_path == tmp_path / "outputs" / "synthetic-narrow-pipe.md"
    assert report_path.exists()
    assert "Evidence ledger:" in result.stdout
    assert "ev-1" in result.stdout

    report_body = report_path.read_text(encoding="utf-8")
    assert "## Supported Conclusions" in report_body
    assert "## References" in report_body
    assert "ev-1: Synthetic bottleneck mitigation." in report_body


def test_cli_entrypoint_runs_retrieval_demo_from_inline_args(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(repo_root / "src"),
            "ORCHID_PROVIDER_BACKEND": "retrieval",
            "ORCHID_CASSETTE_DIR": str(repo_root / "data" / "cassettes"),
            "ORCHID_OUTPUT_DIR": str(tmp_path / "outputs"),
            "ORCHID_CHECKPOINT_PATH": str(tmp_path / "checkpoints" / "state.pkl"),
            "ORCHID_CHROMA_DIR": str(tmp_path / "chroma"),
            "ORCHID_ENABLE_CHECKPOINTS": "false",
            "ORCHID_ENABLE_CHROMA": "false",
            "ORCHID_ALLOW_LIVE_RETRIEVAL": "false",
            "ORCHID_RECORD_RETRIEVAL": "false",
            "ORCHID_RETRIEVAL_ALLOWED_DOMAINS": "github.blog,docs.github.com",
            "ORCHID_RETRIEVAL_MAX_REQUESTS_PER_DOMAIN": "2",
            "ORCHID_RETRIEVAL_MAX_PAGES_PER_RUN": "3",
            "ORCHID_RETRIEVAL_MAX_BYTES_PER_PAGE": "600000",
            "ORCHID_RETRIEVAL_MIN_INTERVAL_SECONDS": "0.0",
        }
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "orchid.main",
            "--scenario-id",
            "github-copilot-cloud-agent-controls-2026-04-03",
            "--objective",
            (
                "Explain what GitHub changed for Copilot cloud agent organization "
                "controls on April 3, 2026 and why the changes matter operationally."
            ),
            "--initial-query",
            (
                "Find grounded evidence about GitHub Copilot cloud agent organization "
                "controls released on April 3, 2026."
            ),
            "--constraint",
            "April 3 2026",
            "--constraint",
            "organization runner controls",
            "--constraint",
            "organization firewall settings",
            "--constraint",
            "configure runner for coding agent",
            "--expected-refinement",
            "add corroborating details from GitHub Docs",
            "--seed-url",
            "https://github.blog/changelog/2026-04-03-organization-runner-controls-for-copilot-cloud-agent",
            "--seed-url",
            "https://github.blog/changelog/2026-04-03-organization-firewall-settings-for-copilot-cloud-agent",
            "--seed-url",
            "https://docs.github.com/copilot/how-tos/administer-copilot/manage-for-organization/configure-runner-for-coding-agent",
            "--show-evidence-ledger",
        ],
        cwd=repo_root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr

    stdout_lines = [line for line in result.stdout.splitlines() if line.strip()]
    report_path = Path(stdout_lines[0])

    assert report_path == (
        tmp_path / "outputs" / "github-copilot-cloud-agent-controls-2026-04-03.md"
    )
    assert report_path.exists()
    assert "github.blog" in result.stdout
    assert "docs.github.com" in result.stdout

    report_body = report_path.read_text(encoding="utf-8")
    assert "organization runner controls" in report_body
    assert "organization firewall settings" in report_body
    assert "## References" in report_body


def test_run_demo_script_runs_replay_demo_from_scenario_file(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "run_demo.sh"
    output_dir = tmp_path / "outputs"
    checkpoint_path = tmp_path / "checkpoints" / "state.pkl"
    chroma_dir = tmp_path / "chroma"

    result = subprocess.run(
        [
            str(script_path),
            "--scenario-file",
            "demo/github-copilot-cloud-agent-controls-2026-04-03.json",
            "--output-dir",
            str(output_dir),
            "--checkpoint-path",
            str(checkpoint_path),
            "--chroma-dir",
            str(chroma_dir),
            "--show-evidence-ledger",
        ],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "orchid demo mode=replay" in result.stdout
    assert "allowed_domains=github.blog,docs.github.com" in result.stdout
    assert "max_requests=2" in result.stdout
    assert "Evidence ledger:" in result.stdout

    report_path = output_dir / "github-copilot-cloud-agent-controls-2026-04-03.md"
    assert report_path.exists()
    report_body = report_path.read_text(encoding="utf-8")
    assert "## Memory Context" in report_body
    assert "## References" in report_body


def test_cli_entrypoint_reports_runtime_errors_without_traceback(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(repo_root / "src"),
            "ORCHID_PROVIDER_BACKEND": "retrieval",
            "ORCHID_CASSETTE_DIR": str(repo_root / "data" / "cassettes"),
            "ORCHID_OUTPUT_DIR": str(tmp_path / "outputs"),
            "ORCHID_CHECKPOINT_PATH": str(tmp_path / "checkpoints" / "state.pkl"),
            "ORCHID_CHROMA_DIR": str(tmp_path / "chroma"),
            "ORCHID_ENABLE_CHECKPOINTS": "false",
            "ORCHID_ENABLE_CHROMA": "false",
            "ORCHID_ALLOW_LIVE_RETRIEVAL": "false",
            "ORCHID_RECORD_RETRIEVAL": "false",
            "ORCHID_RETRIEVAL_ALLOWED_DOMAINS": "allowed.source.test",
            "ORCHID_RETRIEVAL_MAX_REQUESTS_PER_DOMAIN": "1",
            "ORCHID_RETRIEVAL_MAX_PAGES_PER_RUN": "2",
            "ORCHID_RETRIEVAL_MIN_INTERVAL_SECONDS": "0.0",
        }
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "orchid.main",
            "--scenario-file",
            "demo/github-copilot-cloud-agent-controls-2026-04-03.json",
        ],
        cwd=repo_root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "orchid runtime error:" in result.stderr
    assert "Traceback" not in result.stderr
