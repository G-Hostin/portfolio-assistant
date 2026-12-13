from pathlib import Path

from assistant.corpus import chunk_corpus, find_forbidden, load_corpus, page_url, split_sections

from .conftest import write_project


def test_valid_corpus_has_no_error(corpus_dir: Path):
    corpus = load_corpus(corpus_dir)
    assert corpus.errors == []
    types = sorted({d.type for d in corpus.documents})
    assert types == ["profile", "project", "skills"]
    # only the English versions are indexed, the French ones give the page URL
    assert {d.lang for d in corpus.documents} == {"en"}
    credit = next(d for d in corpus.documents if d.id == "credit-scoring")
    # site routes: trailing slash (Next.js trailingSlash: true)
    assert credit.urls == {"en": "/en/projects/credit-scoring/", "fr": "/fr/projects/credit-scoring/"}
    assert credit.titles == {"en": "Credit Risk Scoring", "fr": "Scoring de crédit"}
    assert credit.demo == "credit-scoring"


def test_page_urls_match_site_routes():
    from assistant.corpus import page_url

    assert page_url("skills", "skills", "fr") == "/fr/about/#skills"
    assert page_url("faq", "faq", "en", "https://gregoryhostin.com") == "https://gregoryhostin.com/en/about/#faq"
    assert page_url("profile", "journey", "en") == "/en/about/#journey"
    assert page_url("profile", "profile", "fr") == "/fr/about/"


def test_documents_not_on_the_site_are_validated_but_not_indexed(corpus_dir: Path):
    (corpus_dir / "profile" / "market.en.md").write_text(
        "---\nlang: en\ntitle: Market\nupdated: 2026-10-06\n---\n\n## What the market asks for\n\nAgents.\n"
    )
    corpus = load_corpus(corpus_dir)
    assert "market" not in {d.id for d in corpus.documents}
    assert any("not published on the site" in str(w) for w in corpus.warnings)


def test_urls_in_parentheses_leave_no_empty_brackets():
    from assistant.corpus import strip_links

    text = "He is on LinkedIn (https://www.linkedin.com/in/x/) and GitHub\n(https://github.com/x). No link."
    assert strip_links(text) == "He is on LinkedIn and GitHub. No link."


def test_fingerprint_changes_with_content(corpus_dir: Path):
    before = load_corpus(corpus_dir).fingerprint
    assert load_corpus(corpus_dir).fingerprint == before  # deterministic
    path = corpus_dir / "projects" / "lunar-lander.en.md"
    path.write_text(path.read_text().replace("258", "259"))
    assert load_corpus(corpus_dir).fingerprint != before


def test_missing_field_and_bad_domain_are_errors(corpus_dir: Path):
    path = corpus_dir / "projects" / "lunar-lander.en.md"
    path.write_text(
        path.read_text()
        .replace("domain: reinforcement-learning", "domain: robotics")
        .replace("updated: 2026-10-06\n", "")
    )
    messages = [str(e) for e in load_corpus(corpus_dir).errors]
    assert any("unknown domain 'robotics'" in m for m in messages)
    assert any("missing field 'updated'" in m for m in messages)


def test_slug_must_match_file_name(corpus_dir: Path):
    path = corpus_dir / "projects" / "lunar-lander.en.md"
    path.write_text(path.read_text().replace("slug: lunar-lander", "slug: lander"))
    assert any("does not match file name" in str(e) for e in load_corpus(corpus_dir).errors)


def test_discretion_terms_block_the_build(corpus_dir: Path):
    write_project(
        corpus_dir,
        "attrition",
        "Attrition",
        "ml-mlops",
        "Built for TechNova HR.",
        "Recall 0.68.",
        "mlops",
    )
    errors = [str(e) for e in load_corpus(corpus_dir).errors]
    assert any("fictitious OpenClassrooms company" in e and "TechNova" in e for e in errors)


def test_private_email_and_phone_are_rejected(corpus_dir: Path):
    path = corpus_dir / "profile" / "profile.en.md"
    path.write_text(path.read_text() + "\nWrite to someone.private@example.org or call 06 12 34 56 78.\n")
    errors = [str(e) for e in load_corpus(corpus_dir).errors]
    assert any("non-public e-mail" in e for e in errors)
    assert any("phone number" in e for e in errors)


def test_extra_forbidden_terms_from_env(monkeypatch, corpus_dir: Path):
    monkeypatch.setenv("FORBIDDEN_TERMS_EXTRA", "Secret Street")
    path = corpus_dir / "profile" / "profile.en.md"
    path.write_text(path.read_text() + "\nHe lives on Secret Street.\n")
    errors = [str(e) for e in load_corpus(corpus_dir).errors]
    assert any("extra forbidden term" in e and "Secret" not in e for e in errors)  # value never echoed


def test_public_email_and_repo_urls_are_allowed():
    assert find_forbidden("Write to contact@gregoryhostin.com") == []
    # repository names contain fictitious company names: links are stripped before the check
    assert find_forbidden("Code: https://github.com/G-Hostin/puls-events-rag") == []
    assert find_forbidden("[the code](https://github.com/G-Hostin/eagle1-pilote-automatique)") == []
    assert find_forbidden("the Puls Events platform") != []


def test_unknown_skill_evidence_is_an_error(corpus_dir: Path):
    path = corpus_dir / "profile" / "skills.yaml"
    path.write_text(path.read_text().replace("[lunar-lander]", "[lunar-lander, chess-agent]"))
    assert any("unknown evidence project 'chess-agent'" in str(e) for e in load_corpus(corpus_dir).errors)


def test_broken_internal_link_is_an_error(corpus_dir: Path):
    path = corpus_dir / "projects" / "lunar-lander.en.md"
    path.write_text(path.read_text() + "\nSee also [credit](/en/projects/credit-scoring) and [x](/en/projects/nope).\n")
    errors = [str(e) for e in load_corpus(corpus_dir).errors]
    assert len([e for e in errors if "unknown project" in e]) == 1


def test_missing_english_version_is_an_error(corpus_dir: Path):
    write_project(corpus_dir, "attrition", "Attrition", "ml-mlops", "p", "r", "mlops", lang="fr")
    assert any("English version missing" in str(e) for e in load_corpus(corpus_dir).errors)


def test_chunks_follow_sections(corpus_dir: Path):
    chunks = chunk_corpus(load_corpus(corpus_dir))
    ids = [c.id for c in chunks]
    assert "credit-scoring#card" in ids
    assert "credit-scoring#results" in ids
    assert any(c.id.startswith("skills#") for c in chunks)
    results = next(c for c in chunks if c.id == "credit-scoring#results")
    assert results.text.startswith("Project: Credit Risk Scoring\nSection: Results\n")
    assert "0.53" in results.text
    assert len(set(ids)) == len(ids)
    # links are not part of the indexed text
    assert all("github.com" not in c.text for c in chunks)


def test_long_sections_are_split():
    body = "## Results\n\n" + "\n\n".join(f"Sentence number {i} is here. " * 8 for i in range(12))
    sections = split_sections(body)
    assert sections[0][0] == "Results"
    from assistant.corpus import _split_long

    parts = _split_long(sections[0][1])
    assert len(parts) > 1
    assert all(len(p) <= 1400 for p in parts)


def test_split_keeps_lead_ins_and_merges_fragments():
    from assistant.corpus import _clean, _split_long

    steps = "\n".join(
        f"{i}. Step {i} explained in a sentence that is long enough to matter here." * 3 for i in range(1, 8)
    )
    bullets = "\n".join(f"- Point {i} about the production side, described in some detail." * 3 for i in range(1, 6))
    body = (
        "```mermaid\nflowchart LR\n  A --> B\n```\n\nThe analysis, step by step:\n\n"
        + steps
        + "\n\nThe production side:\n\n"
        + bullets
        + "\n\nCode: analysis and API."
    )
    parts = _split_long(_clean(body))
    assert len(parts) > 1
    assert all(len(p) >= 200 for p in parts)
    assert not any(p.rstrip().endswith(":") for p in parts)  # a lead-in never ends a passage
    assert "flowchart" not in "".join(parts)
    assert any("The production side:\n- Point 1" in p for p in parts)


def test_assistant_only_notes_are_indexed_without_a_page(corpus_dir: Path):
    """content/assistant/*.md (D17): read by the assistant only, cited without a link."""
    notes = corpus_dir / "assistant"
    notes.mkdir()
    for lang, head in (("en", "Why I moved to AI"), ("fr", "Pourquoi je suis passé à l'IA")):
        (notes / f"notes.{lang}.md").write_text(
            f"---\nlang: {lang}\ntitle: Notes\n---\n\n## {head}\n\nI wanted to go further.\n", encoding="utf-8"
        )
    corpus = load_corpus(corpus_dir)
    assert not [i for i in corpus.issues if i.level == "error"]
    doc = next(d for d in corpus.documents if d.id == "notes")
    assert doc.type == "notes" and doc.urls == {"en": "", "fr": ""} and doc.demo is None
    assert any(c.doc_id == "notes" for c in chunk_corpus(corpus))
    assert page_url("notes", "notes", "en") == ""


def test_assistant_only_notes_follow_the_discretion_rules(corpus_dir: Path):
    notes = corpus_dir / "assistant"
    notes.mkdir()
    (notes / "notes.en.md").write_text(
        "---\nlang: en\ntitle: Notes\n---\n\n## Clients\n\nI built it for TechNova.\n", encoding="utf-8"
    )
    corpus = load_corpus(corpus_dir)
    assert any(i.level == "error" and "forbidden" in i.message for i in corpus.issues)


def test_the_assistant_project_offers_no_demo_button(corpus_dir: Path):
    path = next((corpus_dir / "projects").glob("*.en.md"))
    path.write_text(path.read_text(encoding="utf-8").replace("kind: browser", "kind: assistant"), encoding="utf-8")
    corpus = load_corpus(corpus_dir)
    slug = path.name.split(".")[0]
    assert next(d for d in corpus.documents if d.id == slug).demo is None


def test_brain_scans_in_plain_english_are_allowed():
    """Only the fictitious company name is forbidden, not the ordinary words (false refusal, 2026-10-07)."""
    assert find_forbidden("It spreads doctor labels across similar brain scans.") == []
    assert find_forbidden("A demo for BrainScan AI") != []
    assert find_forbidden("the brain scan ai startup") != []
