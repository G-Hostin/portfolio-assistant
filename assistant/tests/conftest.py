"""Shared fixtures: a tiny corpus, a fake Mistral, isolated folders. No network call in the test suite."""

from __future__ import annotations

import os
import textwrap
from dataclasses import replace
from pathlib import Path

import pytest

os.environ.setdefault("ASSISTANT_ENV_FILE", "/nonexistent")  # never read the real .env in tests

from assistant.config import load_settings
from assistant.corpus import load_corpus
from assistant.index import EmbeddingCache, build_index
from assistant.llm import FakeLLM

PROJECT = """---
slug: {slug}
lang: {lang}
title: {title}
domain: {domain}
order: 1
status: done
context: {context}
one_liner: "{one_liner}"
summary: "{summary}"
demo:
  kind: browser
  cta: "Try it"
  what_you_see: ["a", "b", "c"]
metrics:
  - value: "0.78"
    label: "AUC"
    plain: "ranking quality"
    source: "notebook.ipynb"
stack: [Python]
skills: [{skill}]
links:
  github: https://github.com/G-Hostin/{slug}
updated: 2026-10-06
---

## {h1}

{problem}

## {h2}

The demo shows the model.

## {h3}

{results}

## {h4}

Python and FastAPI.

## {h5}

More tests.
"""

EN_H = ["The problem", "What the demo does", "Results", "How it's built", "Next steps"]
FR_H = ["Le problème", "Ce que fait la démo", "Résultats", "Comment c'est construit", "Pour aller plus loin"]


def write_project(
    root: Path,
    slug: str,
    title: str,
    domain: str,
    problem: str,
    results: str,
    skill: str,
    lang: str = "en",
    **overrides,
) -> Path:
    heads = EN_H if lang == "en" else FR_H
    fields = dict(
        slug=slug,
        lang=lang,
        title=title,
        domain=domain,
        context="A company",
        one_liner=f"{title} in one line",
        summary=f"{title} summary",
        skill=skill,
        problem=problem,
        results=results,
        h1=heads[0],
        h2=heads[1],
        h3=heads[2],
        h4=heads[3],
        h5=heads[4],
    )
    fields.update(overrides)
    path = root / "projects" / f"{slug}.{lang}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PROJECT.format(**fields))
    return path


def make_corpus(root: Path) -> Path:
    write_project(
        root,
        "credit-scoring",
        "Credit Risk Scoring",
        "ml-mlops",
        "A lender must decide on loans; a missed default costs ten times a refused client.",
        "Threshold 0.53 chosen on the business cost; AUC 0.78.",
        "mlops",
    )
    write_project(
        root,
        "credit-scoring",
        "Scoring de crédit",
        "ml-mlops",
        "Un prêteur doit décider.",
        "Seuil 0,53.",
        "mlops",
        lang="fr",
    )
    write_project(
        root,
        "lunar-lander",
        "AI Lunar Lander",
        "reinforcement-learning",
        "An agent learns to land a lunar module by reinforcement learning.",
        "PPO lands 99 times out of 100 with an average score of 258.",
        "rl",
    )
    write_project(
        root,
        "lunar-lander",
        "Alunissage",
        "reinforcement-learning",
        "Un agent apprend.",
        "99 sur 100.",
        "rl",
        lang="fr",
    )
    (root / "profile").mkdir(parents=True, exist_ok=True)
    (root / "profile" / "profile.en.md").write_text(
        textwrap.dedent("""\
        ---
        lang: en
        name: Gregory Hostin
        title: AI Engineer
        availability: "January 2027"
        email: contact@gregoryhostin.com
        languages:
          - name: French
            level: Native
        updated: 2026-10-06
        ---

        ## About

        Gregory turns AI ideas into production systems. Available from January 2027 for remote work.
        """)
    )
    (root / "profile" / "profile.fr.md").write_text(
        (root / "profile" / "profile.en.md").read_text().replace("lang: en", "lang: fr")
    )
    (root / "profile" / "skills.yaml").write_text(
        textwrap.dedent("""\
        - id: mlops
          name: MLOps
          category: mlops
          level: 3
          evidence: [credit-scoring, work-cf2i]
          note_en: "CI/CD and drift monitoring."
        - id: rl
          name: Reinforcement learning
          category: ai-frameworks
          level: 2
          evidence: [lunar-lander]
        """)
    )
    return root


@pytest.fixture()
def corpus_dir(tmp_path: Path) -> Path:
    return make_corpus(tmp_path / "content")


@pytest.fixture()
def settings(tmp_path: Path, corpus_dir: Path):
    base = load_settings()
    return replace(
        base,
        mistral_api_key="test",
        indexes_dir=tmp_path / "indexes",
        data_dir=tmp_path / "data",
        corpus_dir=corpus_dir,
        chat_model="ministral-14b-latest",
        chat_fallback_model="ministral-8b-latest",
        judge_model="ministral-14b-latest",
        admin_token="secret-admin",
        ip_hash_salt="salt",
        rate_per_minute=5,
        rate_per_day=8,
        daily_budget_eur=1.0,
        low_score_threshold=0.3,
    )


@pytest.fixture()
def fake_llm() -> FakeLLM:
    return FakeLLM(reply="Gregory built a credit risk model [credit-scoring]. Try the demo.")


@pytest.fixture()
def built(settings, fake_llm):
    """A built and promoted index on the tiny corpus."""
    from assistant.index import promote

    corpus = load_corpus(settings.corpus_dir)
    assert not corpus.errors, corpus.errors
    cache = EmbeddingCache(settings.embed_cache_path)
    res = build_index(corpus, settings.indexes_dir, cache, fake_llm, "mistral-embed")
    cache.close()
    promote(settings.indexes_dir, res.version, force=True)
    return res


@pytest.fixture(autouse=True)
def _isolated_eval_reports(tmp_path: Path, monkeypatch):
    """Tests must never write into the tracked eval/reports/ folder."""
    from assistant import evaluate

    monkeypatch.setattr(evaluate, "TRACKED_REPORTS_DIR", tmp_path / "tracked-reports")
