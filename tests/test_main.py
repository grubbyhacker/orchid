import json
from pathlib import Path

from orchid.config import AppRuntimeConfig, ExecutionRuntimeConfig, ProviderRuntimeConfig, StorageRuntimeConfig
from orchid.main import format_evidence_ledger, load_scenario, run_pipeline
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
    assert "## Evidence" in result.report.body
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
