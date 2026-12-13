import json

import numpy as np
import pytest

from assistant.corpus import load_corpus
from assistant.index import (
    EmbeddingCache,
    LoadedIndex,
    PromotionError,
    active_version,
    build_index,
    list_versions,
    promote,
    read_history,
    read_manifest,
    rollback,
    write_manifest,
)
from assistant.llm import FakeLLM


def _build(settings, llm, note=None):
    cache = EmbeddingCache(settings.embed_cache_path)
    try:
        return build_index(load_corpus(settings.corpus_dir), settings.indexes_dir, cache, llm, "mistral-embed", note)
    finally:
        cache.close()


def _pass(settings, version, passed=True):
    m = read_manifest(settings.indexes_dir, version)
    m["evaluation"] = {
        "passed": passed,
        "failed_checks": [] if passed else ["faithfulness"],
        "corpus_fingerprint": m["corpus_fingerprint"],
    }
    write_manifest(settings.indexes_dir, version, m)


def test_build_writes_an_immutable_version(settings):
    llm = FakeLLM()
    res = _build(settings, llm)
    folder = settings.indexes_dir / res.version
    assert {p.name for p in folder.iterdir()} == {"index.faiss", "chunks.jsonl", "manifest.json"}
    m = res.manifest
    assert m["chunks"] == len((folder / "chunks.jsonl").read_text().splitlines())
    assert m["embed_model"] == "mistral-embed"
    assert m["embedded_now"] == m["chunks"] and m["reused_from_cache"] == 0
    assert m["build_cost_eur"] > 0
    assert len(m["corpus_fingerprint"]) == 64
    assert read_history(settings.indexes_dir)[-1]["event"] == "build"


def test_unchanged_corpus_reuses_the_version_and_pays_nothing(settings):
    llm = FakeLLM()
    first = _build(settings, llm)
    calls = llm.embed_calls
    second = _build(settings, llm)
    assert second.reused and second.version == first.version
    assert llm.embed_calls == calls
    assert list_versions(settings.indexes_dir) == [first.version]


def test_cache_only_embeds_changed_passages(settings):
    llm = FakeLLM()
    first = _build(settings, llm)
    path = settings.corpus_dir / "projects" / "lunar-lander.en.md"
    path.write_text(path.read_text().replace("average score of 258", "average score of 258 (std 24)"))
    second = _build(settings, llm)
    assert second.version != first.version
    assert second.manifest["embedded_now"] == 1  # only the edited "Results" passage
    assert second.manifest["reused_from_cache"] == second.manifest["chunks"] - 1
    assert second.manifest["build_cost_eur"] < first.manifest["build_cost_eur"]


def test_build_refuses_an_invalid_corpus(settings):
    path = settings.corpus_dir / "projects" / "lunar-lander.en.md"
    path.write_text(path.read_text().replace("A company", "Eagle-1"))
    with pytest.raises(ValueError, match="corpus has"):
        _build(settings, FakeLLM())


def test_search_returns_the_relevant_project(settings):
    llm = FakeLLM()
    res = _build(settings, llm)
    idx = LoadedIndex(settings.indexes_dir, res.version)
    vec, _ = llm.embed(["lunar module landing reinforcement learning PPO"], "mistral-embed")
    hits = idx.search(vec[0], 3)
    assert hits[0].chunk["doc_id"] == "lunar-lander"
    assert hits[0].score >= hits[-1].score
    assert idx.docs["lunar-lander"]["demo"] == "lunar-lander"


def test_corrupted_index_is_detected(settings):
    res = _build(settings, FakeLLM())
    chunks = settings.indexes_dir / res.version / "chunks.jsonl"
    chunks.write_text("\n".join(chunks.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="corrupted"):
        LoadedIndex(settings.indexes_dir, res.version)


def test_promote_requires_a_passing_evaluation(settings):
    res = _build(settings, FakeLLM())
    with pytest.raises(PromotionError, match="not been evaluated"):
        promote(settings.indexes_dir, res.version)
    _pass(settings, res.version, passed=False)
    with pytest.raises(PromotionError, match="failed the evaluation gate"):
        promote(settings.indexes_dir, res.version)
    assert active_version(settings.indexes_dir) is None
    _pass(settings, res.version, passed=True)
    promote(settings.indexes_dir, res.version)
    assert active_version(settings.indexes_dir) == res.version


def test_forced_promotion_is_logged(settings):
    res = _build(settings, FakeLLM())
    promote(settings.indexes_dir, res.version, force=True)
    last = read_history(settings.indexes_dir)[-1]
    assert last["event"] == "promote" and last["forced"] is True


def test_rollback_restores_the_previous_version(settings):
    llm = FakeLLM()
    v1 = _build(settings, llm).version
    _pass(settings, v1)
    promote(settings.indexes_dir, v1)
    path = settings.corpus_dir / "projects" / "credit-scoring.en.md"
    path.write_text(path.read_text().replace("AUC 0.78", "AUC 0.785"))
    v2 = _build(settings, llm).version
    _pass(settings, v2)
    promote(settings.indexes_dir, v2)
    assert active_version(settings.indexes_dir) == v2
    current, target = rollback(settings.indexes_dir)
    assert (current, target) == (v2, v1)
    assert active_version(settings.indexes_dir) == v1
    events = [h["event"] for h in read_history(settings.indexes_dir)]
    assert events.count("rollback") == 1


def test_rollback_without_history_fails(settings):
    with pytest.raises(PromotionError):
        rollback(settings.indexes_dir)


def test_embedding_cache_roundtrip(tmp_path):
    cache = EmbeddingCache(tmp_path / "c.sqlite")
    cache.put_many("m", {"a": np.ones(4, dtype="float32")})
    got = cache.get_many("m", ["a", "b"])
    assert list(got) == ["a"] and got["a"].tolist() == [1, 1, 1, 1]
    assert cache.get_many("other-model", ["a"]) == {}
    cache.close()


def test_manifest_is_json(settings):
    res = _build(settings, FakeLLM())
    json.loads((settings.indexes_dir / res.version / "manifest.json").read_text())
