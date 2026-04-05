from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Sequence

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import CheckpointTuple
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

CHECKPOINT_ALLOWLIST = (
    ("orchid.research.contracts", "ResearchScenario"),
    ("orchid.research.contracts", "EvidenceRecord"),
    ("orchid.research.contracts", "MemoryHit"),
    ("orchid.research.contracts", "EvidenceCitation"),
    ("orchid.research.contracts", "ProvenanceFinding"),
    ("orchid.research.contracts", "UnresolvedGap"),
    ("orchid.research.contracts", "EvidenceConflict"),
    ("orchid.research.contracts", "EvaluationStatus"),
    ("orchid.research.contracts", "EvaluationResult"),
)


class FileCheckpointSaver(InMemorySaver):
    """Persist LangGraph checkpoints to a repository-local pickle file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        super().__init__(
            serde=JsonPlusSerializer(
                allowed_msgpack_modules=CHECKPOINT_ALLOWLIST,
            )
        )
        self._restore()

    def put(
        self,
        config: RunnableConfig,
        checkpoint: dict[str, Any],
        metadata: dict[str, Any],
        new_versions: dict[str, str],
    ) -> RunnableConfig:
        next_config = super().put(config, checkpoint, metadata, new_versions)
        self._flush()
        return next_config

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        super().put_writes(config, writes, task_id, task_path)
        self._flush()

    def delete_thread(self, thread_id: str) -> None:
        super().delete_thread(thread_id)
        self._flush()

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        yield from super().list(
            config,
            filter=filter,
            before=before,
            limit=limit,
        )

    def _restore(self) -> None:
        if not self.path.exists():
            return

        with self.path.open("rb") as handle:
            data = pickle.load(handle)

        self.storage = defaultdict(lambda: defaultdict(dict))
        for thread_id, namespaces in data["storage"].items():
            checkpoint_namespaces: defaultdict[
                str, dict[str, tuple[Any, Any, str | None]]
            ] = defaultdict(dict)
            for checkpoint_ns, checkpoints in namespaces.items():
                checkpoint_namespaces[checkpoint_ns] = dict(checkpoints)
            self.storage[thread_id] = checkpoint_namespaces

        self.writes = defaultdict(dict)
        for key, value in data["writes"].items():
            self.writes[key] = dict(value)

        self.blobs = dict(data["blobs"])

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "storage": {
                thread_id: {
                    checkpoint_ns: dict(checkpoints)
                    for checkpoint_ns, checkpoints in namespaces.items()
                }
                for thread_id, namespaces in self.storage.items()
            },
            "writes": {key: dict(value) for key, value in self.writes.items()},
            "blobs": dict(self.blobs),
        }
        with self.path.open("wb") as handle:
            pickle.dump(payload, handle)
