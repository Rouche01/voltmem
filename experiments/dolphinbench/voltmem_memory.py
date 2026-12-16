"""Per-persona VoltMem stores for DolphinBench (durable, freezeable, read-only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from voltmem import Memory, create_memory
from voltmem import __version__ as VOLTMEM_VERSION


class ReadOnlyMemoryError(RuntimeError):
    """Raised when a write is attempted after freeze / during evaluation."""


class PersonaMemoryStore:
    """One SQLite-backed VoltMem tenant per DolphinBench persona."""

    def __init__(
        self,
        root: Path,
        *,
        embeddings: bool = False,
        top_k: int = 8,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.embeddings = embeddings
        self.top_k = top_k
        self._memories: dict[str, Memory] = {}
        self._read_only: set[str] = set()
        self._meta_path = self.root / "store_meta.json"
        self._meta = self._load_meta()

    def _load_meta(self) -> dict[str, Any]:
        if self._meta_path.is_file():
            return json.loads(self._meta_path.read_text())
        return {"personas": {}, "costs_usd": {"ingestion": 0.0, "tests": 0.0}}

    def _save_meta(self) -> None:
        self._meta_path.write_text(json.dumps(self._meta, indent=2, sort_keys=True) + "\n")

    def db_path(self, persona: str) -> Path:
        return self.root / f"{persona}.db"

    def _open(self, persona: str) -> Memory:
        if persona in self._memories:
            return self._memories[persona]
        path = self.db_path(persona)
        mem = create_memory(
            db_path=str(path),
            user_id=persona,
            embeddings=self.embeddings,
            verbose=False,
        )
        self._memories[persona] = mem
        return mem

    def remember(self, persona: str, text: str, *, source: str = "explicit_statement") -> dict[str, Any]:
        if persona in self._read_only:
            raise ReadOnlyMemoryError(f"memory for {persona!r} is frozen/read-only")
        mem = self._open(persona)
        return mem.add(text, source=source)  # type: ignore[return-value]

    def search(self, persona: str, query: str, *, limit: int | None = None) -> list[dict[str, Any]]:
        mem = self._open(persona)
        return mem.search(query, limit=limit or self.top_k)

    def format_context(self, persona: str, query: str, *, limit: int | None = None) -> str:
        hits = self.search(persona, query, limit=limit)
        if not hits:
            return "(no memories retrieved)"
        lines = []
        for hit in hits:
            content = hit.get("memory") or hit.get("content") or hit.get("text") or str(hit)
            score = hit.get("score")
            prefix = f"[{score:.3f}] " if isinstance(score, (int, float)) else ""
            lines.append(f"- {prefix}{content}")
        return "\n".join(lines)

    def item_count(self, persona: str) -> int:
        mem = self._open(persona)
        return len(mem.get_all())

    def _file_sha256(self, path: Path) -> str | None:
        if not path.is_file():
            return None
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def freeze(self, persona: str) -> dict[str, Any]:
        """Flush, mark read-only, and return a durable checkpoint identity."""
        mem = self._open(persona)
        try:
            mem.layer._store._conn.execute("PRAGMA wal_checkpoint(FULL)")  # type: ignore[attr-defined]
        except Exception:
            pass
        item_count = len(mem.get_all())
        mem.close()
        self._memories.pop(persona, None)
        self._read_only.add(persona)

        db = self.db_path(persona)
        checkpoint = {
            "persona": persona,
            "voltmem_version": VOLTMEM_VERSION,
            "embeddings": self.embeddings,
            "db_path": str(db.name),
            "db_sha256": self._file_sha256(db),
            "item_count": item_count,
        }
        self._meta["personas"][persona] = checkpoint
        self._save_meta()
        return checkpoint

    def verify_checkpoint(self, persona: str, checkpoint: dict[str, Any]) -> None:
        db = self.db_path(persona)
        if not db.is_file():
            raise ValueError(f"missing memory db for {persona}: {db}")
        current = self._file_sha256(db)
        expected = checkpoint.get("db_sha256")
        if not expected or current != expected:
            raise ValueError(
                f"memory checkpoint mismatch for {persona}: "
                f"expected {expected}, got {current}"
            )
        self._read_only.add(persona)
        # Soft-check item count if present (hash is authoritative).
        expected_count = checkpoint.get("item_count")
        if expected_count is not None:
            mem = self._open(persona)
            count = len(mem.get_all())
            mem.close()
            self._memories.pop(persona, None)
            self._read_only.add(persona)
            if count != expected_count:
                raise ValueError(
                    f"memory item_count mismatch for {persona}: "
                    f"expected {expected_count}, got {count}"
                )

    def add_cost(self, phase: str, amount_usd: float) -> None:
        costs = self._meta.setdefault("costs_usd", {"ingestion": 0.0, "tests": 0.0})
        costs[phase] = float(costs.get(phase, 0.0)) + float(amount_usd)
        self._save_meta()

    def total_cost_usd(self, phase: str) -> float:
        costs = self._meta.get("costs_usd") or {}
        if phase not in costs:
            # Durable zero is valid when the phase made no billable calls.
            return 0.0
        return float(costs[phase])

    def close(self) -> None:
        for mem in list(self._memories.values()):
            mem.close()
        self._memories.clear()
