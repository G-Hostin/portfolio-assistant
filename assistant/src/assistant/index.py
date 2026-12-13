"""Versioned index: build (embed with a fingerprint cache, FAISS), load, promote, rollback.

Layout:
    indexes/<version>/index.faiss       inner-product index over L2-normalised vectors (= cosine)
    indexes/<version>/chunks.jsonl      passages and their metadata, in index order
    indexes/<version>/manifest.json     corpus fingerprint, models, counts, cost, eval summary
    indexes/<version>/eval/             evaluation reports (written by `assistant eval`)
    indexes/ACTIVE                      name of the version in service
    indexes/history.jsonl               append-only log of builds, promotions and rollbacks
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from .corpus import Chunk, Corpus, chunk_corpus
from .pricing import PRICES_SOURCE, cost_eur

ACTIVE_FILE = "ACTIVE"
HISTORY_FILE = "history.jsonl"


# --------------------------------------------------------------------------- embedding cache


class EmbeddingCache:
    """SQLite cache keyed by (model, sha256(passage)). Unchanged passages are never paid twice."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (model TEXT, fingerprint TEXT, dim INTEGER,"
            " vector BLOB, created_at TEXT, PRIMARY KEY (model, fingerprint))"
        )

    def get_many(self, model: str, fingerprints: list[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        for i in range(0, len(fingerprints), 500):
            part = fingerprints[i : i + 500]
            marks = ",".join("?" * len(part))
            rows = self.conn.execute(
                f"SELECT fingerprint, vector FROM embeddings WHERE model=? AND fingerprint IN ({marks})",
                [model, *part],
            )
            for fp, blob in rows:
                found[fp] = np.frombuffer(blob, dtype="float32")
        return found

    def put_many(self, model: str, items: dict[str, np.ndarray]) -> None:
        now = datetime.now(UTC).isoformat()
        self.conn.executemany(
            "INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?,?)",
            [(model, fp, int(v.shape[0]), v.astype("float32").tobytes(), now) for fp, v in items.items()],
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


# --------------------------------------------------------------------------- versions


def new_version_name(corpus_fp: str) -> str:
    return f"v{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{corpus_fp[:8]}"


def list_versions(indexes_dir: Path) -> list[str]:
    if not indexes_dir.is_dir():
        return []
    return sorted(p.name for p in indexes_dir.iterdir() if (p / "manifest.json").is_file())


def read_manifest(indexes_dir: Path, version: str) -> dict[str, Any]:
    return json.loads((indexes_dir / version / "manifest.json").read_text())


def write_manifest(indexes_dir: Path, version: str, manifest: dict[str, Any]) -> None:
    _atomic_write(indexes_dir / version / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))


def active_version(indexes_dir: Path) -> str | None:
    path = indexes_dir / ACTIVE_FILE
    if not path.is_file():
        return None
    name = path.read_text().strip()
    return name or None


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def append_history(indexes_dir: Path, event: str, **data: Any) -> None:
    indexes_dir.mkdir(parents=True, exist_ok=True)
    record = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "event": event, **data}
    with (indexes_dir / HISTORY_FILE).open("a") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_history(indexes_dir: Path) -> list[dict[str, Any]]:
    path = indexes_dir / HISTORY_FILE
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def set_active(indexes_dir: Path, version: str, event: str, **data: Any) -> str | None:
    previous = active_version(indexes_dir)
    _atomic_write(indexes_dir / ACTIVE_FILE, version + "\n")
    append_history(indexes_dir, event, version=version, previous=previous, **data)
    return previous


class PromotionError(RuntimeError):
    pass


def promote(indexes_dir: Path, version: str, force: bool = False) -> str | None:
    """Point ACTIVE to `version`, only if its evaluation passed (unless forced, which is logged)."""
    if version not in list_versions(indexes_dir):
        raise PromotionError(f"unknown version {version}")
    manifest = read_manifest(indexes_dir, version)
    evaluation = manifest.get("evaluation")
    if not force:
        if not evaluation:
            raise PromotionError(f"{version} has not been evaluated: run `assistant eval {version}` first")
        if not evaluation.get("passed"):
            failed = ", ".join(evaluation.get("failed_checks", [])) or "see report"
            raise PromotionError(f"{version} failed the evaluation gate ({failed})")
        if evaluation.get("corpus_fingerprint") not in (None, manifest.get("corpus_fingerprint")):
            raise PromotionError("evaluation does not match this index")
    return set_active(indexes_dir, version, "promote", forced=force)


def rollback(indexes_dir: Path, to: str | None = None) -> tuple[str | None, str]:
    """Go back to the previously promoted version (or to `to`). Rollback skips the gate on purpose:
    the target was already in service, restoring it must be fast."""
    current = active_version(indexes_dir)
    if to is None:
        promoted = [h["version"] for h in read_history(indexes_dir) if h["event"] in {"promote", "rollback"}]
        # walk back the service history, skipping the current version
        candidates = [v for v in reversed(promoted) if v != current and v in list_versions(indexes_dir)]
        if not candidates:
            raise PromotionError("no previous version to roll back to")
        to = candidates[0]
    if to not in list_versions(indexes_dir):
        raise PromotionError(f"unknown version {to}")
    set_active(indexes_dir, to, "rollback")
    return current, to


# --------------------------------------------------------------------------- build


def _git_commit(path: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


@dataclass
class BuildResult:
    version: str
    manifest: dict[str, Any]
    reused: bool = False


def build_index(
    corpus: Corpus,
    indexes_dir: Path,
    cache: EmbeddingCache,
    llm,
    embed_model: str,
    note: str | None = None,
) -> BuildResult:
    """Embed the corpus (paying only for new passages) and write an immutable version."""
    if corpus.errors:
        raise ValueError(f"corpus has {len(corpus.errors)} error(s); run `assistant validate`")
    chunks = chunk_corpus(corpus)
    if not chunks:
        raise ValueError("no passage to index")

    # Same corpus + same model as an existing version: nothing to do.
    for existing in reversed(list_versions(indexes_dir)):
        m = read_manifest(indexes_dir, existing)
        if (
            m.get("corpus_fingerprint") == corpus.fingerprint
            and m.get("embed_model") == embed_model
            and m.get("chunker_version") == CHUNKER_VERSION
        ):
            return BuildResult(existing, m, reused=True)

    fingerprints = [c.fingerprint for c in chunks]
    cached = cache.get_many(embed_model, list(set(fingerprints)))
    missing = sorted({fp for fp in fingerprints if fp not in cached})
    texts = {c.fingerprint: c.text for c in chunks}
    new_tokens = 0
    if missing:
        vectors, new_tokens = llm.embed([texts[fp] for fp in missing], embed_model)
        fresh = dict(zip(missing, vectors, strict=True))
        cache.put_many(embed_model, fresh)
        cached.update(fresh)

    matrix = np.stack([cached[fp] for fp in fingerprints]).astype("float32")
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    version = new_version_name(corpus.fingerprint)
    target = indexes_dir / version
    target.mkdir(parents=True, exist_ok=False)
    faiss.write_index(index, str(target / "index.faiss"))
    with (target / "chunks.jsonl").open("w") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

    build_cost = cost_eur(embed_model, new_tokens)
    manifest = {
        "version": version,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "corpus_dir": str(corpus.root),
        "corpus_fingerprint": corpus.fingerprint,
        "corpus_git_commit": _git_commit(corpus.root),
        "files": corpus.file_hashes,
        "documents": len(corpus.documents),
        "documents_by_type": _count(d.type for d in corpus.documents),
        "chunks": len(chunks),
        "chunker_version": CHUNKER_VERSION,
        "embed_model": embed_model,
        "dimension": int(matrix.shape[1]),
        "faiss_index": "IndexFlatIP (cosine on L2-normalised vectors)",
        "embedded_now": len(missing),
        "reused_from_cache": sum(1 for fp in set(fingerprints) if fp not in set(missing)),
        "embedding_tokens_paid": new_tokens,
        "build_cost_eur": round(build_cost, 6),
        "prices_source": PRICES_SOURCE,
        "warnings": [str(w) for w in corpus.warnings],
        "note": note,
        "evaluation": None,
    }
    write_manifest(indexes_dir, version, manifest)
    append_history(indexes_dir, "build", version=version, chunks=len(chunks), cost_eur=round(build_cost, 6))
    return BuildResult(version, manifest)


CHUNKER_VERSION = "sections-v2"  # v2: lead-ins kept with their list, site routes, localized titles


def _count(items) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        out[item] = out.get(item, 0) + 1
    return out


# --------------------------------------------------------------------------- load + search


@dataclass
class Hit:
    chunk: dict[str, Any]
    score: float


class LoadedIndex:
    def __init__(self, indexes_dir: Path, version: str):
        self.version = version
        self.dir = indexes_dir / version
        self.manifest = read_manifest(indexes_dir, version)
        self.index = faiss.read_index(str(self.dir / "index.faiss"))
        self.chunks = [json.loads(line) for line in (self.dir / "chunks.jsonl").read_text().splitlines() if line]
        if self.index.ntotal != len(self.chunks):
            raise ValueError(f"index {version} is corrupted: {self.index.ntotal} vectors, {len(self.chunks)} chunks")
        self.embed_model = self.manifest["embed_model"]
        self.docs = {}
        for c in self.chunks:
            self.docs.setdefault(
                c["doc_id"],
                {
                    "id": c["doc_id"],
                    "title": c["title"],
                    "type": c["doc_type"],
                    "urls": c["urls"],
                    "titles": c.get("titles") or {},
                    "demo": c.get("demo"),
                },
            )

    def search(self, query_vec: np.ndarray, k: int) -> list[Hit]:
        q = np.asarray(query_vec, dtype="float32").reshape(1, -1).copy()
        faiss.normalize_L2(q)
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [Hit(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0], strict=True) if i >= 0]


def chunks_for(corpus: Corpus) -> list[Chunk]:
    return chunk_corpus(corpus)
