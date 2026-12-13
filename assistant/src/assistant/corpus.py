"""Corpus loading, validation and chunking.

The corpus is the shared `content/` folder (schema checked below): Markdown files with
a YAML front matter, one English (`.en.md`) and one French (`.fr.md`) version, plus `skills.yaml`.
Only the English version is embedded (one language = one embedding space, half the cost); the
French version only provides the French page URL and is validated with the same rules.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

DOMAINS = {"llm-rag-agents", "ml-mlops", "computer-vision", "reinforcement-learning", "data-engineering"}
DEMO_KINDS = {"browser", "api", "static", "assistant"}  # assistant = this chat window (D17)
STATUSES = {"done", "upcoming"}
SKILL_CATEGORIES = {
    "ai-frameworks",
    "llm-rag",
    "mlops",
    "data-engineering",
    "cloud-deploy",
    "containers",
    "languages-tools",
}
# Levels stay in skills.yaml (mind map, ordering) but are never quoted as a score ("2/4" reads as
# "does not know" to a recruiter, decision of 2026-10-07): the assistant gets the plain meaning.
SKILL_LEVELS = {
    1: "not used in a project yet, next on his learning list",
    2: "used in one project",
    3: "used in several projects or in production",
    4: "used daily in production at work",
}
PROJECT_SECTIONS = {
    "en": ["The problem", "What the demo does", "Results", "How it's built", "Next steps"],
    "fr": ["Le problème", "Ce que fait la démo", "Résultats", "Comment c'est construit", "Pour aller plus loin"],
}
PUBLIC_EMAIL = "contact@gregoryhostin.com"
# Documents of content/ that the site does not publish: validated (discretion rules) but not indexed,
# so that every source the assistant cites can be checked by the visitor on the site (decisions D4).
NOT_ON_SITE = {("profile", "market")}
# Non-project evidence ids allowed in skills.yaml (documented in its header).
EXTRA_EVIDENCE = {
    "work-cf2i": "professional experience at CF2i",
    "work-webrio": "professional experience at Webrio",
    "work-foussier": "professional experience at Foussier",
    "profile": "stated in the profile",
}

# Discretion rules (brief §4). Matching is case-insensitive, on prose only (URLs are stripped first:
# real GitHub repository names such as `puls-events-rag` are reported as warnings, not errors).
# Only generic rules live in the code. Private topics are never written in the repository: they are
# supplied as plain terms by the FORBIDDEN_TERMS_EXTRA environment variable (a CI secret), see
# extra_forbidden_terms() below.
FORBIDDEN_TERMS: dict[str, list[str]] = {
    "fictitious OpenClassrooms company": [
        r"puls[\s-]?events?",
        r"eagle[\s-]?1",
        r"pr[êe]t[\s-]à[\s-]d[ée]penser",
        r"pret a depenser",
        # the company name only: "brain scans" is ordinary English in the MRI case study
        r"brainscan(?:\s?ai)?",
        r"brain\s?scan\s?ai",
        r"curelytics\w*",
        r"check\s?it\.?ai",
        r"technova",
        r"futurisys",
        r"mode[\s-]?trends",
    ],
}
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+33\s?|\b0)[1-9](?:[\s.-]?\d{2}){4}\b")
URL_RE = re.compile(r"https?://\S+")
PAREN_URL_RE = re.compile(r"\s*\(\s*https?://[^\s)]+\s*\)")
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]*)\)")
MERMAID_RE = re.compile(r"```mermaid.*?```", re.DOTALL)
FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.DOTALL)

CHUNK_MAX_CHARS = 1400
CHUNK_TARGET_CHARS = 1000
CHUNK_MIN_CHARS = 200  # below this, a fragment ("Code: analysis and API.") joins its neighbour


@dataclass
class Document:
    id: str
    type: str  # project | profile | skills | faq | notes (assistant only, D17)
    title: str
    lang: str
    path: str
    meta: dict[str, Any]
    body: str
    demo: str | None = None
    status: str = "done"
    urls: dict[str, str] = field(default_factory=dict)
    updated: str | None = None
    titles: dict[str, str] = field(default_factory=dict)  # page title per site language (source labels)


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_type: str
    title: str
    section: str
    text: str
    urls: dict[str, str]
    demo: str | None
    related: list[str] = field(default_factory=list)
    titles: dict[str, str] = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["fingerprint"] = self.fingerprint
        return data


@dataclass
class Issue:
    level: str  # error | warning
    path: str
    message: str

    def __str__(self) -> str:
        return f"[{self.level.upper()}] {self.path}: {self.message}"


@dataclass
class Corpus:
    root: Path
    documents: list[Document]
    issues: list[Issue]
    file_hashes: dict[str, str]

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.file_hashes, sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------- site URLs


def page_url(doc_type: str, name: str, lang: str, base: str = "") -> str:
    """Public page for a document, aligned with the site routes (site/src/app/[lang]/..., trailing slash,
    section anchors of the About page). See docs/decisions.md D11. Assistant-only notes have no page (D17):
    their source is listed without a link."""
    if doc_type == "notes":
        return ""
    if doc_type == "project":
        return f"{base}/{lang}/projects/{name}/"
    if doc_type == "skills":
        return f"{base}/{lang}/about/#skills"
    if doc_type == "faq":
        return f"{base}/{lang}/about/#faq"
    if name in {"journey", "soft-skills"}:
        return f"{base}/{lang}/about/#{name}"
    return f"{base}/{lang}/about/"


# --------------------------------------------------------------------------- parsing


def parse_markdown(text: str) -> tuple[dict[str, Any], str]:
    match = FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    meta = yaml.safe_load(match.group(1)) or {}
    if not isinstance(meta, dict):
        raise ValueError("front matter is not a mapping")
    return meta, match.group(2)


def _stringify(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _stringify(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_stringify(v) for v in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _prose(value: Any) -> str:
    """Flatten a front-matter value to text, for discretion checks."""
    if isinstance(value, dict):
        return "\n".join(_prose(v) for k, v in value.items() if k not in {"links", "source"})
    if isinstance(value, list):
        return "\n".join(_prose(v) for v in value)
    return "" if value is None else str(value)


def strip_links(text: str) -> str:
    text = MD_LINK_RE.sub(lambda m: m.group(1), text)
    text = PAREN_URL_RE.sub("", text)  # "LinkedIn (https://...)" -> "LinkedIn", no empty "( " left
    return URL_RE.sub("", text)


def extra_forbidden_terms() -> list[str]:
    """Extra terms kept out of the repository (e.g. a personal address), from an env variable."""
    raw = os.environ.get("FORBIDDEN_TERMS_EXTRA", "")
    return [t.strip() for t in raw.split(",") if t.strip()]


def find_forbidden(text: str) -> list[tuple[str, str]]:
    """Return (rule, matched text) pairs found in prose (links stripped)."""
    prose = strip_links(text)
    hits: list[tuple[str, str]] = []
    for rule, patterns in FORBIDDEN_TERMS.items():
        for pattern in patterns:
            for m in re.finditer(pattern, prose, flags=re.IGNORECASE):
                hits.append((rule, m.group(0)))
    for email in EMAIL_RE.findall(prose):
        if email.lower() != PUBLIC_EMAIL:
            hits.append(("non-public e-mail address", email))
    for phone in PHONE_RE.findall(prose):
        hits.append(("phone number", phone))
    for term in extra_forbidden_terms():
        if term.lower() in prose.lower():
            hits.append(("extra forbidden term", "<redacted>"))
    return hits


def _url_mentions(text: str) -> list[str]:
    urls = URL_RE.findall(text) + [m.group(2) for m in MD_LINK_RE.finditer(text)]
    found = []
    for url in urls:
        for patterns in FORBIDDEN_TERMS.values():
            if any(re.search(p, url, flags=re.IGNORECASE) for p in patterns):
                found.append(url)
                break
    return found


# --------------------------------------------------------------------------- loading


def rel_en(by_key: dict, kind: str, name: str, root: Path) -> str:
    versions = by_key[(kind, name)]
    return str((versions.get("en") or next(iter(versions.values()))).relative_to(root))


def _file_lang(path: Path) -> str | None:
    parts = path.name.split(".")
    return parts[-2] if len(parts) >= 3 and parts[-2] in {"en", "fr"} else None


def load_corpus(root: Path, base_url: str = "") -> Corpus:
    root = Path(root)
    issues: list[Issue] = []
    hashes: dict[str, str] = {}
    documents: list[Document] = []
    if not root.is_dir():
        return Corpus(root, [], [Issue("error", str(root), "corpus directory not found")], {})

    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix in {".md", ".yaml", ".yml"} and not p.name.startswith(".")
    )
    for path in files:
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()

    md_files = [p for p in files if p.suffix == ".md" and _file_lang(p)]
    by_key: dict[tuple[str, str], dict[str, Path]] = {}
    for path in md_files:
        rel = path.relative_to(root)
        lang = _file_lang(path)
        stem = path.name.rsplit(".", 2)[0]
        if rel.parts[0] == "projects":
            key = ("project", stem)
        elif rel.parts[0] == "profile":
            key = ("profile", stem)
        elif stem == "faq":
            key = ("faq", "faq")
        elif rel.parts[0] == "assistant":
            # content/assistant/*.md: answers Gregory wrote for the assistant only; the site never reads
            # this folder (decision D17)
            key = ("notes", stem)
        else:
            issues.append(Issue("warning", str(rel), "unknown document location, ignored"))
            continue
        by_key.setdefault(key, {})[lang] = path

    parsed: dict[tuple[str, str], dict[str, tuple[dict, str]]] = {}
    for key, versions in by_key.items():
        for lang, path in versions.items():
            rel = str(path.relative_to(root))
            try:
                meta, body = parse_markdown(path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001 - report any YAML problem as a corpus error
                issues.append(Issue("error", rel, f"invalid front matter: {exc}"))
                continue
            meta = _stringify(meta)
            parsed.setdefault(key, {})[lang] = (meta, body)
            issues.extend(_validate_common(rel, meta, body, lang))
            if key[0] == "project":
                issues.extend(_validate_project(rel, key[1], meta, body, lang))
            elif key[0] == "profile" and key[1] == "profile":
                issues.extend(_validate_profile(rel, meta))

    project_slugs = {name for (kind, name) in parsed if kind == "project"}

    for (kind, name), versions in sorted(parsed.items()):
        if "en" not in versions:
            rel = str(next(iter(by_key[(kind, name)].values())).relative_to(root))
            issues.append(Issue("error", rel, "English version missing (the index is built from English)"))
            continue
        if "fr" not in versions:
            issues.append(Issue("warning", f"{kind}/{name}", "French version missing"))
        meta, body = versions["en"]
        doc_id = name if kind != "faq" else "faq"
        if kind == "notes" and name in project_slugs:
            issues.append(
                Issue("error", rel_en(by_key, kind, name, root), f"notes id '{name}' collides with a project")
            )
        title = _doc_title(kind, name, meta, "en")
        titles = {lang: _doc_title(kind, name, versions[lang][0], lang) for lang in versions}
        urls = {lang: page_url(kind, name, lang, base_url) for lang in ("en", "fr")}
        demo_meta = meta.get("demo") if isinstance(meta.get("demo"), dict) else {}
        # no "open the demo" button for the Portfolio Assistant: the visitor is already using it
        demo = (
            name
            if kind == "project"
            and demo_meta
            and meta.get("status", "done") == "done"
            and demo_meta.get("kind") != "assistant"
            else None
        )
        if (kind, name) in NOT_ON_SITE:
            issues.append(Issue("warning", f"{kind}/{name}", "not published on the site: validated, not indexed"))
        else:
            documents.append(
                Document(
                    id=doc_id,
                    type=kind,
                    title=title,
                    lang="en",
                    path=str(by_key[(kind, name)]["en"].relative_to(root)),
                    meta=meta,
                    body=body,
                    demo=demo,
                    status=str(meta.get("status", "done")),
                    urls=urls,
                    updated=str(meta.get("updated")) if meta.get("updated") else None,
                    titles=titles,
                )
            )
        # internal links of both languages
        for lang, (_m, b) in versions.items():
            rel = str(by_key[(kind, name)][lang].relative_to(root))
            for target in re.findall(r"\]\((/[^)]*)\)", b):
                link = re.match(r"^/(?:en/|fr/)?projects/([a-z0-9-]+)", target)
                if link and link.group(1) not in project_slugs:
                    issues.append(Issue("error", rel, f"internal link to unknown project: {target}"))

    skills_path = root / "profile" / "skills.yaml"
    if skills_path.is_file():
        doc, skill_issues = _load_skills(skills_path, root, project_slugs, base_url)
        issues.extend(skill_issues)
        if doc:
            documents.append(doc)
    else:
        issues.append(Issue("warning", "profile/skills.yaml", "skills file missing"))

    if not any(d.type == "project" for d in documents):
        issues.append(Issue("error", str(root), "no project document found"))
    return Corpus(root, documents, issues, hashes)


def _doc_title(kind: str, name: str, meta: dict, lang: str) -> str:
    """Title shown as a source label. The profile page is "About Gregory Hostin", not its job title."""
    if kind == "profile" and name == "profile":
        person = meta.get("name") or "Gregory Hostin"
        return f"À propos de {person}" if lang == "fr" else f"About {person}"
    return str(meta.get("title") or meta.get("name") or name.replace("-", " ").title())


def _validate_common(rel: str, meta: dict, body: str, lang: str) -> list[Issue]:
    issues = []
    if meta.get("lang") and meta.get("lang") != lang:
        issues.append(Issue("error", rel, f"lang field '{meta.get('lang')}' does not match file name"))
    for rule, match in find_forbidden(_prose(meta) + "\n" + body):
        issues.append(Issue("error", rel, f"forbidden content ({rule}): '{match}'"))
    for url in _url_mentions(_prose(meta.get("links", {})) + "\n" + body):
        issues.append(
            Issue(
                "warning",
                rel,
                f"URL contains a fictitious company name (kept out of the index text): {url}",
            )
        )
    return issues


def _validate_project(rel: str, slug: str, meta: dict, body: str, lang: str) -> list[Issue]:
    issues = []
    required = ["slug", "lang", "title", "domain", "status", "summary", "one_liner", "skills", "updated"]
    for key in required:
        if meta.get(key) in (None, "", []):
            issues.append(Issue("error", rel, f"missing field '{key}'"))
    if meta.get("slug") and meta["slug"] != slug:
        issues.append(Issue("error", rel, f"slug '{meta['slug']}' does not match file name '{slug}'"))
    if meta.get("domain") and meta["domain"] not in DOMAINS:
        issues.append(Issue("error", rel, f"unknown domain '{meta['domain']}'"))
    status = meta.get("status", "done")
    if status not in STATUSES:
        issues.append(Issue("error", rel, f"unknown status '{status}'"))
    demo = meta.get("demo")
    if status == "done":
        if not isinstance(demo, dict):
            issues.append(Issue("error", rel, "missing 'demo' block"))
        elif demo.get("kind") not in DEMO_KINDS:
            issues.append(Issue("error", rel, f"demo.kind must be one of {sorted(DEMO_KINDS)}"))
    metrics = meta.get("metrics") or []
    if not isinstance(metrics, list):
        issues.append(Issue("error", rel, "'metrics' must be a list"))
    else:
        for i, metric in enumerate(metrics):
            if not isinstance(metric, dict) or not {"value", "label"} <= set(metric):
                issues.append(Issue("error", rel, f"metrics[{i}] needs 'value' and 'label'"))
            elif not metric.get("source"):
                issues.append(Issue("warning", rel, f"metrics[{i}] has no 'source' (traceability)"))
    headings = [h.strip() for h in re.findall(r"^##\s+(.+)$", body, flags=re.MULTILINE)]
    expected = PROJECT_SECTIONS.get(lang, [])
    missing = [h for h in expected if h not in headings]
    if missing:
        issues.append(Issue("warning", rel, f"missing sections: {missing}"))
    return issues


def _validate_profile(rel: str, meta: dict) -> list[Issue]:
    issues = []
    for key in ["name", "title", "email"]:
        if not meta.get(key):
            issues.append(Issue("error", rel, f"missing field '{key}'"))
    if meta.get("email") and str(meta["email"]).lower() != PUBLIC_EMAIL:
        issues.append(Issue("error", rel, f"email must be {PUBLIC_EMAIL}"))
    return issues


def _load_skills(path: Path, root: Path, project_slugs: set[str], base_url: str):
    rel = str(path.relative_to(root))
    issues: list[Issue] = []
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return None, [Issue("error", rel, f"invalid YAML: {exc}")]
    skills = data.get("skills") if isinstance(data, dict) else data
    if not isinstance(skills, list):
        return None, [Issue("error", rel, "expected a list of skills")]
    seen = set()
    for i, skill in enumerate(skills):
        if not isinstance(skill, dict):
            issues.append(Issue("error", rel, f"skills[{i}] is not a mapping"))
            continue
        for key in ["id", "name", "category", "level"]:
            if skill.get(key) in (None, ""):
                issues.append(Issue("error", rel, f"skills[{i}] missing '{key}'"))
        if skill.get("id") in seen:
            issues.append(Issue("error", rel, f"duplicate skill id '{skill.get('id')}'"))
        seen.add(skill.get("id"))
        if skill.get("category") and skill["category"] not in SKILL_CATEGORIES:
            issues.append(Issue("warning", rel, f"skill '{skill.get('id')}': unknown category '{skill['category']}'"))
        if skill.get("level") not in SKILL_LEVELS:
            issues.append(Issue("error", rel, f"skill '{skill.get('id')}': level must be 1-4"))
        for slug in skill.get("evidence") or []:
            if slug not in project_slugs and slug not in EXTRA_EVIDENCE:
                issues.append(Issue("error", rel, f"skill '{skill.get('id')}': unknown evidence project '{slug}'"))
        for rule, match in find_forbidden(_prose({k: v for k, v in skill.items()})):
            issues.append(Issue("error", rel, f"forbidden content ({rule}): '{match}'"))
    doc = Document(
        id="skills",
        type="skills",
        title="Skills",
        lang="en",
        path=rel,
        meta={"skills": _stringify(skills)},
        body="",
        urls={lang: page_url("skills", "skills", lang, base_url) for lang in ("en", "fr")},
        titles={"en": "Skills", "fr": "Compétences"},
    )
    return doc, issues


# --------------------------------------------------------------------------- chunking


def _clean(text: str) -> str:
    text = MERMAID_RE.sub("", text)
    text = strip_links(text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split Markdown on level-2 headings (level-3 headings stay inside their section)."""
    sections: list[tuple[str, str]] = []
    current, buf = "Introduction", []
    for line in body.splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            if "\n".join(buf).strip():
                sections.append((current, "\n".join(buf).strip()))
            current, buf = m.group(1), []
        else:
            buf.append(line)
    if "\n".join(buf).strip():
        sections.append((current, "\n".join(buf).strip()))
    return sections


def _glue_lead_ins(paragraphs: list[str]) -> list[str]:
    """A short paragraph ending with ':' introduces the next one (list, steps): keep them together."""
    out: list[str] = []
    pending = ""
    for para in paragraphs:
        para = f"{pending}\n{para}" if pending else para
        pending = ""
        if para.rstrip().endswith(":") and len(para) <= CHUNK_MIN_CHARS:
            pending = para
        else:
            out.append(para)
    if pending:
        out.append(pending)
    return out


def _merge_small(parts: list[str], min_chars: int = CHUNK_MIN_CHARS) -> list[str]:
    """A fragment too short to stand alone ('Code: analysis and API.') joins its neighbour."""
    merged: list[str] = []
    for part in parts:
        if merged and (len(part) < min_chars or len(merged[-1]) < min_chars):
            merged[-1] = f"{merged[-1]}\n\n{part}"
        else:
            merged.append(part)
    return merged


def _split_long(text: str, max_chars: int = CHUNK_MAX_CHARS, target: int = CHUNK_TARGET_CHARS) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    paragraphs = _glue_lead_ins([p for p in re.split(r"\n\s*\n", text) if p.strip()])
    parts, buf = [], ""
    for para in paragraphs:
        while len(para) > max_chars:  # very long paragraph: cut on sentence boundaries
            cut = para.rfind(". ", 0, target)
            cut = cut + 1 if cut > 0 else target
            parts.append((buf + "\n\n" + para[:cut]).strip() if buf else para[:cut].strip())
            buf, para = "", para[cut:].strip()
        if buf and len(buf) + len(para) + 2 > target:
            parts.append(buf.strip())
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf.strip():
        parts.append(buf.strip())
    return _merge_small(parts)


def _project_card(doc: Document) -> str:
    m = doc.meta
    lines = [f"Project: {doc.title}"]
    if m.get("status") == "upcoming":
        lines.append("Status: upcoming (not finished yet)")
    for key, label in [
        ("domain", "Domain"),
        ("context", "Context"),
        ("one_liner", "In one sentence"),
        ("summary", "Summary"),
    ]:
        if m.get(key):
            lines.append(f"{label}: {m[key]}")
    demo = m.get("demo") or {}
    if isinstance(demo, dict) and demo:
        where = {
            "browser": "runs in the visitor's browser",
            "api": "runs on a server API",
            "static": "precomputed, static data",
            "assistant": "this chat window: the visitor is already using it",
        }.get(demo.get("kind"), demo.get("kind"))
        lines.append(f"Live demo ({where}): {demo.get('cta', '')}".rstrip(": "))
        for item in demo.get("what_you_see") or []:
            lines.append(f"- {item}")
    for metric in m.get("metrics") or []:
        if isinstance(metric, dict):
            plain = f" ({metric['plain']})" if metric.get("plain") else ""
            lines.append(f"Result: {metric.get('label')} = {metric.get('value')}{plain}")
    if m.get("stack"):
        lines.append("Stack: " + ", ".join(map(str, m["stack"])))
    if m.get("skills"):
        lines.append("Skills shown: " + ", ".join(map(str, m["skills"])))
    return _clean("\n".join(lines))


def _profile_card(doc: Document) -> str:
    m = doc.meta
    lines = [f"Profile: {m.get('name', 'Gregory Hostin')}"]
    for key, label in [
        ("title", "Role"),
        ("tagline", "Tagline"),
        ("availability", "Availability"),
        ("location", "Location"),
        ("email", "Contact e-mail"),
        ("linkedin", "LinkedIn"),
        ("github", "GitHub"),
    ]:
        if m.get(key):
            lines.append(f"{label}: {m[key]}")
    langs = m.get("languages") or []
    if langs:
        lines.append(
            "Languages: "
            + ", ".join(f"{x.get('name')} ({x.get('level')})" if isinstance(x, dict) else str(x) for x in langs)
        )
    # keep LinkedIn/GitHub/e-mail visible: they are public contact points, not prose links
    return "\n".join(lines)


def _skills_chunks(doc: Document, titles: dict[str, str]) -> list[Chunk]:
    by_cat: dict[str, list[dict]] = {}
    for skill in doc.meta.get("skills", []):
        if isinstance(skill, dict):
            by_cat.setdefault(str(skill.get("category", "other")), []).append(skill)
    chunks = []
    for cat, skills in sorted(by_cat.items()):
        lines = [f"Gregory's skills, category {cat}:"]
        related: list[str] = []
        for s in skills:
            level = s.get("level")
            evidence = [
                EXTRA_EVIDENCE[e] if e in EXTRA_EVIDENCE else f"{titles.get(e, e)} ({e})"
                for e in s.get("evidence") or []
            ]
            related += [e for e in s.get("evidence") or [] if e in titles]
            line = f"- {s.get('name')}: {SKILL_LEVELS.get(level, '?')}"
            if evidence:
                line += ". Shown in: " + ", ".join(evidence)
            if s.get("note_en"):
                line += f". {s['note_en']}"
            lines.append(line)
        for i, part in enumerate(_split_long("\n".join(lines))):
            chunks.append(
                Chunk(
                    id=f"skills#{cat}" + (f"-{i}" if i else ""),
                    doc_id="skills",
                    doc_type="skills",
                    title="Skills",
                    section=cat,
                    text=_clean(part),
                    urls=doc.urls,
                    demo=None,
                    related=sorted(set(related)),
                    titles=doc.titles,
                )
            )
    return chunks


def chunk_corpus(corpus: Corpus) -> list[Chunk]:
    titles = {d.id: d.title for d in corpus.documents if d.type == "project"}
    chunks: list[Chunk] = []
    for doc in corpus.documents:
        if doc.type == "skills":
            chunks.extend(_skills_chunks(doc, titles))
            continue
        header_label = {
            "project": "Project",
            "faq": "FAQ about Gregory (his own answers, first person)",
            "profile": "About Gregory",
            "notes": "Gregory's own answers about his work (first person)",
        }[doc.type]
        if doc.type == "project":
            chunks.append(
                Chunk(
                    f"{doc.id}#card",
                    doc.id,
                    doc.type,
                    doc.title,
                    "Overview",
                    _project_card(doc),
                    doc.urls,
                    doc.demo,
                    titles=doc.titles,
                )
            )
        elif doc.type == "profile" and doc.id == "profile":
            chunks.append(
                Chunk(
                    f"{doc.id}#card",
                    doc.id,
                    doc.type,
                    doc.title,
                    "Overview",
                    _profile_card(doc),
                    doc.urls,
                    None,
                    titles=doc.titles,
                )
            )
        used: dict[str, int] = {}
        for heading, text in split_sections(doc.body):
            cleaned = _clean(text)
            if not cleaned:
                continue
            base_id = f"{doc.id}#{_slugify(heading)}"
            for part in _split_long(cleaned):
                n = used.get(base_id, 0)
                used[base_id] = n + 1
                chunk_id = base_id if n == 0 else f"{base_id}-{n}"
                prefix = f"{header_label}: {doc.title}\nSection: {heading}\n"
                chunks.append(
                    Chunk(
                        chunk_id,
                        doc.id,
                        doc.type,
                        doc.title,
                        heading,
                        prefix + part,
                        doc.urls,
                        doc.demo,
                        titles=doc.titles,
                    )
                )
    return chunks
