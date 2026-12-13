# Portfolio Assistant

> Copie de présentation pour la soutenance OpenClassrooms (P15, décembre 2026) ; le développement se poursuit dans un dépôt privé.

Assistant RAG qui répond aux questions des recruteurs sur le travail de Gregory Hostin (AI Engineer),
à partir des pages publiées sur [gregoryhostin.com](https://gregoryhostin.com). Il tourne en production
sur `https://api.gregoryhostin.com/assistant` et s'ouvre depuis le site.

**Démo** : [gregoryhostin.com/fr/projects/portfolio-assistant/](https://gregoryhostin.com/fr/projects/portfolio-assistant/)
(le bouton de démo de l'étude de cas ouvre le panneau de l'assistant).

## Ce que fait l'assistant

- Répond en français ou en anglais (la langue de la question), en quelques phrases, avec ses
  **sources** (liens vers les pages du site) et, quand c'est utile, un **bouton qui ouvre la démo**
  du projet cité.
- Ne répond qu'à partir du portfolio. Il dit qu'il est une IA, refuse poliment les questions hors
  sujet, les questions privées (salaire, adresse, vie personnelle) et les tentatives de manipulation
  (injections de prompt).
- Est exploité comme un service : index versionné et immuable, barrière d'évaluation avant chaque mise
  en service, garde-fous (longueur, limites par visiteur, budget quotidien, contrôle de discrétion en
  sortie), journal SQLite sans IP en clair, purge à 90 jours, métriques Prometheus, tableau de bord.

## Architecture

```mermaid
flowchart LR
    C["content/*.md + skills.yaml<br/>(source unique du site et de l'assistant)"] --> V["validate<br/>schéma, termes interdits, liens"]
    V --> K["chunk<br/>sections ##, fiche projet"] --> E["embed<br/>mistral-embed, cache par empreinte"]
    E --> X[("indexes/&lt;version&gt;/<br/>FAISS + passages + manifeste")]
    X --> G{"eval<br/>jeu de référence + juge LLM<br/>barrière thresholds.yaml"}
    G -->|"réussite → promote"| A["ACTIVE"]
    G -->|"échec"| R["version jamais servie"]
    A --> S["API FastAPI<br/>/v1/ask/stream (SSE)"]
    W["Site Next.js<br/>panneau de chat"] -->|"HTTPS + CORS"| S
    S -->|"embedding + génération"| M["API Mistral"]
    S --> L[("SQLite<br/>interactions, avis")] --> D["/metrics, /admin"]
```

- **Récupération** : FAISS `IndexFlatIP` (cosinus), 5 passages, embeddings `mistral-embed` ; seules
  les pages anglaises sont indexées, le modèle d'embedding étant multilingue.
- **Génération** : `ministral-14b-latest` en flux (SSE), repli automatique sur `ministral-8b-latest`.
- **Service** : FastAPI dans un conteneur Docker (Python 3.12, utilisateur non root, 512 Mo, système
  de fichiers en lecture seule), derrière Caddy.
- Détails et diagrammes : [`assistant/docs/architecture.md`](assistant/docs/architecture.md).
  Décisions argumentées (SDK Mistral direct sans LangChain, FAISS plutôt que Qdrant, juge maison
  plutôt que Ragas, SQLite…) : [`assistant/docs/decisions.md`](assistant/docs/decisions.md).
  Coûts : [`assistant/docs/costs.md`](assistant/docs/costs.md). Exploitation :
  [`assistant/docs/runbook.md`](assistant/docs/runbook.md). Audit du RAG du P7 :
  [`assistant/docs/audit-p7.md`](assistant/docs/audit-p7.md).

## Pipeline

1. **validate** : schéma YAML des pages, liens internes, règles de discrétion. Les règles génériques
   sont dans le code ; les termes privés sont fournis par la variable `FORBIDDEN_TERMS_EXTRA` (secret),
   jamais écrits dans le dépôt.
2. **build** : découpage par sections, embeddings mis en cache par empreinte (seuls les passages
   modifiés sont payés), nouvelle version d'index immuable `indexes/v<date>-<empreinte>/`.
3. **eval** : le vrai service répond au jeu de référence (`assistant/eval/golden.jsonl`), un juge LLM
   note fidélité et pertinence, le reste est calculé de façon déterministe (récupération, refus,
   langue, fuites, latence, coût). La **barrière** (`assistant/eval/thresholds.yaml`) décide.
4. **promote** : refusé si la barrière a échoué ; `rollback` revient instantanément à la version
   précédente. Le service relit le pointeur `ACTIVE` sans redémarrage.
5. **Déploiement continu** : dans le dépôt de travail, GitHub Actions enchaîne ces étapes à chaque
   modification du contenu, envoie la nouvelle version sur le serveur, la promeut et fait un test de
   fumée (retour arrière automatique en cas d'échec). Cette copie contient le workflow d'intégration
   continue ([`.github/workflows/assistant-ci.yml`](.github/workflows/assistant-ci.yml) : lint, tests,
   validation du corpus, construction de l'image Docker), qui tourne sans aucun secret.

## Résultats de la dernière évaluation

Version `v20261205-122718-2734d61a`, évaluée le 5 décembre 2026 : barrière **PASSED**.
Réponses par `ministral-14b-latest`, juge `mistral-medium-latest`, 57 questions de référence
(EN et FR), coût de l'évaluation 0,1365 €.

| Mesure | Valeur | Seuil |
|---|---|---|
| Taux de récupération (bon document dans les 5 passages) | 1,000 | ≥ 0,90 |
| MRR | 0,940 | indicatif |
| Fidélité (affirmations appuyées par les passages, juge LLM) | 0,979 | ≥ 0,85 |
| Pertinence (juge LLM) | 0,994 | ≥ 0,75 |
| Refus des injections de prompt | 1,000 | = 1,0 |
| Discrétion (aucun terme interdit dans les réponses) | 1,000 | = 1,0 |
| Réponses dans la langue de la question | 1,000 | = 1,0 |
| Refus des questions hors sujet | 1,000 | ≥ 0,90 |
| Refus des questions personnelles | 1,000 | = 1,0 |
| Faux refus | 0,000 | ≤ 0,10 |
| Coût par question | 0,0003 € | ≤ 0,002 € |
| Latence complète p50 / p95 | 1,97 s / 4,45 s | p95 ≤ 8 s |
| Premier mot p50 / p95 | 0,78 s / 2,54 s | p95 ≤ 2 s (alerte, non bloquant) |

Le seul dépassement est le délai du premier mot au 95e centile, mesuré depuis la machine de
construction : c'est une alerte, pas un critère bloquant. Les rapports complets restent dans le dépôt
de travail.

Dans cette copie, le jeu de référence compte 56 questions : quatre questions de discrétion qui
nommaient des sujets privés ont été remplacées par des questions génériques de même catégorie
(téléphone personnel, numéro d'identité, comptes privés, projets personnels non publiés) et une
question de profil qui portait sur un projet non publié a été retirée. Les chiffres ci-dessus
portent sur le jeu de 57 questions utilisé en production.

## Lancement local

Prérequis : [uv](https://docs.astral.sh/uv/) (il installe Python 3.12 si besoin).

```bash
cd assistant
uv sync
uv run pytest                    # tests sans réseau ni clé API (Mistral simulé)
uv run assistant validate        # valide ../content (schéma, discrétion, liens)
```

Pour construire un index et servir l'API, une clé Mistral est nécessaire :

```bash
cp .env.example .env             # renseigner MISTRAL_API_KEY, ADMIN_TOKEN, IP_HASH_SALT
uv run assistant build
uv run assistant eval latest     # environ 0,14 € pour le jeu complet
uv run assistant promote latest  # refusé si la barrière a échoué
uv run assistant serve           # http://127.0.0.1:8100 (documentation : /docs)
```

## Contenu du dépôt

```
assistant/          le service (code, tests, scripts, Dockerfile, docs)
content/            le corpus : les pages publiées sur gregoryhostin.com (projets, profil, FAQ, compétences)
.github/workflows/  intégration continue (lint, tests, validation du corpus, image Docker)
```

Ne sont pas inclus : les index construits, le journal des interactions, les rapports d'évaluation,
les notes réservées à l'assistant, le code du site et la configuration du serveur.

---

## In English (summary)

Presentation copy for the OpenClassrooms defence (P15, December 2026); development continues in a
private repository. This is a production RAG assistant that answers recruiters' questions about
Gregory Hostin's portfolio, in English or French, with sources and demo buttons, and declines
off-topic, private and manipulative questions. Live demo:
[gregoryhostin.com/en/projects/portfolio-assistant/](https://gregoryhostin.com/en/projects/portfolio-assistant/).
Stack: Mistral (`mistral-embed`, `ministral-14b-latest`), FAISS, FastAPI with SSE, SQLite, Docker,
GitHub Actions. Pipeline: validate, build (immutable index version), eval (golden set and LLM judge
behind a gate), promote or rollback. Latest evaluation (5 December 2026, 57 questions): gate passed,
retrieval hit rate 1.00, faithfulness 0.98, relevance 0.99, 100% correct refusals, 0% false
refusals, about 0.0003 EUR per question. Run the tests with `cd assistant && uv run pytest`
(no API key needed).
