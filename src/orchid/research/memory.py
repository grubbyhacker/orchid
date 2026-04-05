from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings

from orchid.research.contracts import EvidenceRecord, MemoryHit


COLLECTION_NAME = "orchid_evidence"


@dataclass(frozen=True, slots=True)
class EvidenceMatch:
    evidence_id: str
    document: str
    metadata: dict[str, str | int | float]
    distance: float


@dataclass(frozen=True, slots=True)
class MemoryQuery:
    scenario_id: str
    query_text: str
    active_constraints: tuple[str, ...]
    iteration: int
    limit: int = 3


class DeterministicEmbeddingFunction(EmbeddingFunction[Documents]):
    """Small deterministic embedding function for local replayable tests."""

    def __init__(self, dimensions: int = 16) -> None:
        self.dimensions = dimensions

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_text(text) for text in input]

    @staticmethod
    def name() -> str:
        return "deterministic-local"

    @staticmethod
    def build_from_config(config: dict[str, int]) -> "DeterministicEmbeddingFunction":
        return DeterministicEmbeddingFunction(
            dimensions=int(config.get("dimensions", 16))
        )

    def get_config(self) -> dict[str, int]:
        return {"dimensions": self.dimensions}

    def _embed_text(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = text.lower().split() or ["<empty>"]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for index in range(self.dimensions):
                vector[index] += digest[index] / 255.0

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]


class ChromaEvidenceStore:
    """Persists normalized evidence records to a local Chroma collection."""

    def __init__(
        self,
        *,
        path: str | Path,
        collection_name: str = COLLECTION_NAME,
        embedding_function: EmbeddingFunction[Documents] | None = None,
        memory_recall_limit: int = 3,
        memory_similarity_threshold: float = 0.3,
    ) -> None:
        self.path = Path(path)
        self.embedding_function = embedding_function or DeterministicEmbeddingFunction()
        self.memory_recall_limit = memory_recall_limit
        self.memory_similarity_threshold = memory_similarity_threshold
        self.client = chromadb.PersistentClient(
            path=str(self.path),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
        )

    def store_search_results(
        self,
        *,
        scenario_id: str,
        iteration: int,
        query_text: str,
        evidence: Sequence[EvidenceRecord],
    ) -> None:
        if not evidence:
            return

        self.collection.upsert(
            ids=[item.evidence_id for item in evidence],
            documents=[self._build_document(query_text=query_text, evidence=item) for item in evidence],
            metadatas=[
                {
                    "scenario_id": scenario_id,
                    "iteration": iteration,
                    "query_text": query_text,
                    "evidence_id": item.evidence_id,
                    "title": item.title,
                    "source_uri": item.source_uri,
                    "source_domain": item.source_domain or "",
                    "retrieved_at": item.retrieved_at or "",
                    "stored_at": "stored-via-graph",
                    "quality_score": item.quality_score,
                    "supports_constraints": ", ".join(item.supports_constraints),
                }
                for item in evidence
            ],
        )

    def list_evidence(self, *, scenario_id: str) -> list[EvidenceRecord]:
        result = self.collection.get(
            where={"scenario_id": scenario_id},
            include=["metadatas", "documents"],
        )
        metadatas = result["metadatas"] or []
        documents = result["documents"] or []

        records = [
            EvidenceRecord(
                evidence_id=str(metadata["evidence_id"]),
                title=str(metadata["title"]),
                summary=self._extract_summary(document),
                source_uri=str(metadata["source_uri"]),
                supports_constraints=self._split_constraints(
                    str(metadata["supports_constraints"])
                ),
                quality_score=float(metadata["quality_score"]),
                source_domain=self._optional_str(metadata.get("source_domain")),
                retrieved_at=self._optional_str(metadata.get("retrieved_at")),
            )
            for metadata, document in zip(metadatas, documents)
        ]
        return sorted(records, key=lambda item: item.evidence_id)

    def query_evidence(
        self,
        *,
        scenario_id: str,
        query_text: str,
        n_results: int = 3,
    ) -> list[EvidenceMatch]:
        result = self.collection.query(
            query_texts=[query_text],
            where={"scenario_id": scenario_id},
            n_results=n_results,
            include=["metadatas", "documents", "distances"],
        )
        metadatas = result["metadatas"][0] if result["metadatas"] else []
        documents = result["documents"][0] if result["documents"] else []
        distances = result["distances"][0] if result["distances"] else []

        return [
            EvidenceMatch(
                evidence_id=str(metadata["evidence_id"]),
                document=document,
                metadata=dict(metadata),
                distance=float(distance),
            )
            for metadata, document, distance in zip(metadatas, documents, distances)
        ]

    def has_evidence(self, *, scenario_id: str) -> bool:
        result = self.collection.get(
            where={"scenario_id": scenario_id},
            limit=1,
            include=[],
        )
        return bool(result["ids"])

    def recall_relevant_evidence(
        self,
        *,
        scenario_id: str,
        query_text: str,
        active_constraints: tuple[str, ...],
        iteration: int,
        limit: int | None = None,
        exclude_evidence_ids: tuple[str, ...] = (),
    ) -> list[MemoryHit]:
        del iteration
        query = MemoryQuery(
            scenario_id=scenario_id,
            query_text=query_text,
            active_constraints=active_constraints,
            iteration=0,
            limit=limit or self.memory_recall_limit,
        )
        matches = self.query_evidence(
            scenario_id=query.scenario_id,
            query_text=self._build_memory_query_text(query),
            n_results=query.limit + len(exclude_evidence_ids),
        )

        hits: list[MemoryHit] = []
        excluded = set(exclude_evidence_ids)
        for match in matches:
            if match.evidence_id in excluded:
                continue
            if match.distance > self.memory_similarity_threshold:
                continue
            hits.append(
                MemoryHit(
                    evidence=EvidenceRecord(
                        evidence_id=match.evidence_id,
                        title=str(match.metadata["title"]),
                        summary=self._extract_summary(match.document),
                        source_uri=str(match.metadata["source_uri"]),
                        supports_constraints=self._split_constraints(
                            str(match.metadata["supports_constraints"])
                        ),
                        quality_score=float(match.metadata["quality_score"]),
                        source_domain=self._optional_str(match.metadata.get("source_domain")),
                        retrieved_at=self._optional_str(match.metadata.get("retrieved_at")),
                    ),
                    distance=match.distance,
                    source_iteration=int(match.metadata["iteration"]),
                    source_query=str(match.metadata["query_text"]),
                )
            )
            if len(hits) >= query.limit:
                break
        return hits

    def _build_document(self, *, query_text: str, evidence: EvidenceRecord) -> str:
        supported = ", ".join(evidence.supports_constraints)
        return (
            f"query: {query_text}\n"
            f"title: {evidence.title}\n"
            f"summary: {evidence.summary}\n"
            f"supports: {supported}"
        )

    def _extract_summary(self, document: str) -> str:
        for line in document.splitlines():
            if line.startswith("summary: "):
                return line.removeprefix("summary: ")
        return document

    def _split_constraints(self, encoded: str) -> tuple[str, ...]:
        if not encoded:
            return ()
        return tuple(part.strip() for part in encoded.split(",") if part.strip())

    def _build_memory_query_text(self, query: MemoryQuery) -> str:
        constraint_text = ", ".join(query.active_constraints)
        return f"{query.query_text}\nconstraints: {constraint_text}"

    def _optional_str(self, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None
