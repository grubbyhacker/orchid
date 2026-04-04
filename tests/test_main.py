from pathlib import Path

from orchid.config import AppRuntimeConfig, ExecutionRuntimeConfig, ProviderRuntimeConfig, StorageRuntimeConfig
from orchid.main import run_pipeline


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
