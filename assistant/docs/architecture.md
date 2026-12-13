# Architecture

## Vue d'ensemble

```mermaid
flowchart LR
    subgraph Data["Données (gestion des nouvelles données)"]
        C["content/*.md + skills.yaml<br/>(source unique, site + assistant)"]
    end

    subgraph Pipeline["Pipeline d'indexation (assistant build)"]
        V["validate<br/>schéma YAML, termes interdits,<br/>liens internes"] --> K["chunk<br/>sections ##, fiche projet"]
        K --> E["embed mistral-embed<br/>cache par empreinte SHA-256"]
        E --> F["FAISS IndexFlatIP"]
        F --> X[("indexes/&lt;version&gt;/<br/>index.faiss, chunks.jsonl,<br/>manifest.json")]
    end

    subgraph Gate["Barrière d'évaluation (assistant eval)"]
        G["golden.jsonl<br/>questions EN/FR"] --> J["service réel + juge LLM<br/>hit@5, fidélité, pertinence,<br/>refus, langue, discrétion, latence, coût"]
        J --> T{"thresholds.yaml"}
    end

    subgraph Serving["Service (FastAPI, Docker 512 Mo, VPS derrière Caddy)"]
        A["ACTIVE (pointeur)"]
        S["/v1/ask, /v1/ask/stream (SSE)<br/>garde-fous → retrieve → generate → contrôle de sortie"]
        L[("SQLite<br/>interactions, feedback, judgements")]
        M["/metrics, /v1/stats, /admin"]
    end

    W["Site Next.js (Vercel)<br/>widget de chat"] -->|HTTPS + CORS| S
    C --> V
    X --> J
    T -->|"pass → promote"| A
    T -->|"fail → refus"| R["version non servie"]
    A --> S
    S --> L --> M
    S -->|"embed + chat"| MI["API Mistral"]
```

## Chemin d'une question

```mermaid
sequenceDiagram
    participant V as Visiteur (widget)
    participant API as FastAPI
    participant DB as SQLite
    participant M as Mistral
    V->>API: POST /v1/ask/stream {question, lang}
    API->>API: longueur ≤ 500, limite 10/min (mémoire)
    API->>DB: limite 60/jour, budget du jour
    alt injection flagrante / budget épuisé / pas d'index
        API-->>V: message fixe (aucun appel LLM)
    else question normale
        API->>API: cache (même question, même version) ?
        API->>M: embedding de la question (délai 5 s)
        API->>API: FAISS top-5 (cosinus)
        API->>M: chat en flux, ministral-14b (délai 15 s, repli 8b)
        M-->>API: jetons
        API-->>V: event: delta (texte, citations [n])
        API->>API: contrôle des termes interdits, sources, bouton démo, mise en forme
        API-->>V: event: replace (si la mise en forme a changé le texte)
        API-->>V: event: done {sources, actions, interaction_id}
    end
    API->>DB: interaction (IP hachée, version, jetons, coût, latence, scores)
    V->>API: POST /v1/feedback 👍/👎
```

## Arborescence

```
assistant/
├── src/assistant/
│   ├── config.py      réglages (variables d'environnement, .env en dev)
│   ├── corpus.py      chargement, validation, découpage du corpus
│   ├── index.py       versions, cache d'embeddings, FAISS, promote / rollback
│   ├── llm.py         client Mistral (SDK direct) + faux client des tests
│   ├── prompts.py     prompt système, messages fixes, filtre d'injection
│   ├── service.py     garde-fous → récupération → génération en flux → contrôle → journal
│   ├── store.py       SQLite, purge 90 jours, agrégats du tableau de bord
│   ├── evaluate.py    barrière d'évaluation, juge LLM, rapports JSON + Markdown
│   ├── api.py         FastAPI : /v1/ask(/stream), /v1/feedback, /v1/health, /v1/stats, /metrics, /admin
│   ├── dashboard.py   page /admin (HTML rendu côté serveur, sans JavaScript)
│   ├── metrics.py     métriques Prometheus
│   ├── pricing.py     tarifs Mistral et calcul des coûts
│   ├── lang.py        détection EN/FR déterministe
│   └── cli.py         `assistant validate|build|eval|promote|rollback|versions|serve|purge|judge-logs|ask|info`
├── eval/              golden.jsonl, thresholds.yaml (les rapports restent dans le dépôt de travail)
├── tests/             tests pytest, Mistral simulé (aucun réseau)
├── prototype/         widget HTML minimal (SSE, sources, bouton démo, avis) ; le vrai panneau est dans le site
├── scripts/           live_check.py (garde-fous d'un serveur réel), measure.py (latence, coût, RAM),
│                      site_e2e.mjs (panneau du site + API, Playwright)
├── docs/              ce dossier
├── Dockerfile, docker-compose.yml, .env.example
├── indexes/           (non versionné) versions d'index + ACTIVE + history.jsonl
└── data/              (non versionné) assistant.sqlite, embed_cache.sqlite
```

## Version en service (2026-10-06)

| | |
|---|---|
| Version active | `v20261006-091852-88105c8f` (corpus `content/`, empreinte `88105c8f83bf`) |
| Documents indexés | 13 en anglais : 8 projets, profil, parcours, soft skills, FAQ, compétences (une page validée mais non indexée, car absente du site) |
| Passages | 113 (médiane 834 caractères, max 2 008), découpeur `sections-v2` |
| Embeddings | `mistral-embed`, 1 024 dimensions, FAISS `IndexFlatIP` (cosinus), top-5 |
| Génération | `ministral-14b-latest`, repli `ministral-8b-latest`, ≤ 350 jetons, température 0,2 |
| Barrière | PASSED (5 évaluations complètes sur cette version, les 2 dernières avec le code final) |
| Mémoire du serveur | 93 Mo au démarrage, 101 Mo après 14 questions (RSS, Mac) ; plafond Docker 512 Mo |

## Données journalisées (RGPD)

Table `interactions` : id, horodatage, jour, hachage salé de l'IP (sel + jour + IP), identifiant de
session (aléatoire, généré par le navigateur), langue, question, réponse, ids des sources, ids et scores
des passages, meilleur score, version d'index, modèle, jetons (entrée, sortie, embedding), coût en €,
latence totale et jusqu'au premier mot, refus, garde-fou déclenché, statut, cache, flux, démo proposée,
erreur. Tables `feedback` (avis 👍/👎 + commentaire) et `judgements` (ré-évaluations hebdomadaires).
Pas d'IP en clair, pas de cookie. Purge automatique au-delà de 90 jours (au démarrage puis toutes les
6 h, et `assistant purge`). Une mention doit être ajoutée sur le site (texte proposé dans le widget).

## Métriques Prometheus

`assistant_questions_total{status,lang,refused,stream}`, `assistant_latency_seconds`,
`assistant_time_to_first_token_seconds`, `assistant_cost_eur_total`, `assistant_tokens_total{direction}`,
`assistant_retrieval_top_score`, `assistant_rate_limited_total{scope}`, `assistant_llm_errors_total{model}`,
`assistant_feedback_total{rating}`, `assistant_active_index_info{version}`,
`assistant_daily_budget_left_eur`.
