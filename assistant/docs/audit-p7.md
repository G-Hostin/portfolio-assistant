# Audit de la solution existante : le RAG du P7

La « solution existante » du rapport P15 est l'assistant RAG du P7 (recommandation d'événements culturels) :
le dépôt du projet (code, commit `b38277c`) et sa copie locale complète (même code, avec les données,
l'index et les résultats d'évaluation). Audit fait le 2026-10-06, **sans redéployer** le projet, dans
une copie de travail temporaire. Les originaux n'ont pas été modifiés.

Chaque chiffre ci-dessous vient d'une mesure refaite le 2026-10-06 ; la commande ou le fichier source
est indiqué. Le nom de l'entreprise fictive du scénario n'est pas utilisé ici (règle de discrétion).

## 1. Ce qui marche (à garder)

| Élément | Constat | Source |
|---|---|---|
| Récupération FAISS + `mistral-embed` | Index chargé en 0,32 s, réponses pertinentes sur les 3 questions rejouées | mesure `measure.py` (copie de travail) |
| Découpage + métadonnées | 7 063 événements → 10 551 passages, métadonnées propagées (titre, ville, URL) | `data/index/index.pkl` relu : 10 551 passages, 6,23 M caractères |
| Prompt « réponds uniquement à partir des événements » | La question hors zone (« concerts à Paris ») est refusée sans invention | `data/eval/results.json` |
| Évaluation Ragas | Fidélité 0,830, pertinence 0,830, précision du contexte 0,820 sur 10 questions | `data/eval/results.json` (`summary`) |
| API FastAPI, Docker, uv | `/health`, `/ask`, `/rebuild`, image Docker, dépendances verrouillées | `src/api/app.py`, `Dockerfile`, `uv.lock` |
| Tests | 41 fonctions de test dans 6 fichiers | `grep -c '^def test_' tests/*.py` |

## 2. Ce qui manque pour la production (mesuré)

### 2.1 Données figées

`data/events.jsonl` (16,0 Mo) contient 7 063 événements. Au 2026-10-06, **6 616 sont terminés
(93,7 %)** (`lastdate_end` antérieur à la date du jour) ; 447 sont en cours ou à venir, dont 345 se
terminent plus de 30 jours après. Les dates de début vont du 2026-04-22 au 2032-01-01 (41 événements
datés du 2032-01-01 : vraisemblablement une date de remplissage de la source, à vérifier). La collecte
date d'un seul instantané (dernier commit de données : 2026-06-14). Rien ne relance la collecte.

Conséquence observée : à la question « Que faire à Limoges ce mois-ci ? », le système répond
qu'« aucun événement n'est prévu en octobre 2026 » (mesure du 2026-10-06), alors que la question
avait une bonne réponse en juin.

### 2.2 Modèle indisponible, aucun repli

Le P7 est configuré sur `mistral-small-latest`. Avec la clé actuelle, ce modèle répond **429
« Rate limit exceeded »** à chaque appel ; l'en-tête `x-ratelimit-limit-req-minute: 0` montre que le
niveau d'abonnement de la clé ne donne plus accès à ce modèle (même constat pour
`mistral-medium-latest` ; `mistral-large-latest` répond 403). **Le P7 tel qu'il est configuré ne
répond donc plus aujourd'hui.** L'API renvoie alors une erreur 500 contenant le texte de l'exception
(`detail=f"Erreur lors de la generation : {e}"`, `src/api/app.py`) : pas de modèle de repli, pas de
message utile pour le visiteur, et une fuite de détails internes. Pour mesurer les latences, il a
fallu forcer `MISTRAL_CHAT_MODEL=ministral-14b-latest`.

### 2.3 Aucune journalisation, aucun monitoring

- Seuls 3 messages de démarrage sont journalisés (`logger.info/warning` dans `src/api/app.py`).
  Aucune question, réponse, source, latence, consommation de jetons ni coût n'est enregistré.
- Pas d'endpoint de métriques, pas de tableau de bord, pas de retour utilisateur (👍/👎).
- On ne peut donc répondre à aucune de ces questions : combien de visiteurs ? Quelles questions
  échouent ? Combien ça coûte ? Est-ce que la qualité baisse ?

### 2.4 Pas de versionnement de l'index

- L'index est écrit en place dans `data/index/` (`FAISS.save_local`) : chaque reconstruction
  écrase la précédente, sans manifeste (empreinte des données, modèle, date, scores) ni retour
  arrière possible.
- `POST /rebuild` télécharge les données et recalcule **tous** les embeddings pendant la requête HTTP,
  puis remplace l'index en service, sans évaluation préalable.
- Coût d'une reconstruction complète, sans cache : 6,23 M caractères ; un échantillon de 64 passages
  envoyé à `mistral-embed` donne 2,97 caractères par jeton, soit **≈ 2,10 M jetons ≈ 0,21 $ ≈ 0,19 €**
  à chaque reconstruction (`count.py`, tarif `mistral-embed` 0,10 $/M). Une actualisation
  hebdomadaire repaierait tout chaque semaine (≈ 0,8 €/mois), même pour les événements inchangés.
- L'index est stocké en `pickle` (`index.pkl`, 11 Mo) et rechargé avec
  `allow_dangerous_deserialization=True` (`src/vectorstore/indexing.py`) : un fichier d'index
  modifié pourrait exécuter du code au chargement.

### 2.5 Évaluation manuelle et ponctuelle

- 10 questions, toutes en français, toutes dans le domaine sauf une hors zone
  (`data/eval/questions.jsonl`). Aucune question d'injection de prompt, de langue, de discrétion.
- Lancée une fois à la main (`scripts/evaluate_rag.py`), sans seuil : rien n'empêche de mettre en
  service un index moins bon.
- Le juge Ragas est `mistral-small`, le même modèle que celui qui répond.
- Ragas pénalise les refus : la question hors zone, correctement refusée, reçoit 0 en fidélité et
  fait baisser la moyenne (constat du README du P7).
- Le script a besoin d'une rustine : importer `ragas` dans l'environnement du projet échoue
  (`ModuleNotFoundError: No module named 'langchain_community.chat_models.vertexai'`, mesuré),
  d'où le faux module injecté au début de `scripts/evaluate_rag.py`.

### 2.6 Aucun garde-fou d'usage

- Pas de limite de longueur (seule la question vide est refusée), pas de limite par visiteur, pas de
  plafond de dépense, pas de cache des questions fréquentes.
- Pas de configuration CORS : un site sur un autre domaine ne peut pas appeler l'API depuis le
  navigateur (il faudrait l'ajouter), et rien ne la restreint quand on l'ajoute.
- Pas de défense contre les injections de prompt.

### 2.7 Tests qui dépendent du réseau

3 modules sur 6 (`test_api.py`, `test_rag.py`, une partie de `test_vectorstore.py`) sont **sautés**
sans index construit et sans clé Mistral (`pytest.mark.skipif`) : il n'y a pas de Mistral simulé. En
intégration continue, la partie API et RAG ne serait donc pas testée.

### 2.8 Poids et déploiement

| Mesure | P7 | Portfolio Assistant (P15) | Commande |
|---|---|---|---|
| Paquets installés (sans dev) | 86 | 43 | `uv sync --frozen --no-dev` |
| Taille de l'environnement | 306 Mo (Python 3.13) | 79 Mo (Python 3.12) | `du -sh .venv` |
| Plus gros paquets | pyarrow 121 Mo, pandas 40 Mo, numpy 21 Mo, faiss 17 Mo | faiss, numpy | `du -sh site-packages/*` |
| Mémoire après chargement + 3 questions | 211 Mo (pic) | 78 Mo (pic, app + index) | `resource.getrusage` |
| Taille de l'index | 54 Mo (43 + 11) | 0,9 Mo (113 passages, corpus réel `content/`) | `du -sh` |
| Mémoire du serveur en service | non mesuré (jamais déployé) | 93 Mo au démarrage, 101 Mo après 14 questions | `ps -o rss` |
| Lignes de code | 812 (src + scripts) | 3 964 (src) + 1 162 (tests) | `wc -l` |

`ragas` et `datasets` (qui tire `pyarrow`, 121 Mo) sont dans les dépendances **de production** du P7 :
ils partent dans l'image Docker alors qu'ils ne servent qu'à l'évaluation. Le Dockerfile utilise
l'image `uv:latest` (non figée), tourne en root, sans healthcheck ni plafond mémoire. Le projet n'a
jamais été mis en ligne.

### 2.9 Latence (mesurée avec `ministral-14b-latest`, voir 2.2)

| Question | Temps de réponse complet |
|---|---|
| Quels concerts de jazz à Bordeaux ? | 3,92 s |
| Un atelier pour enfants à Bordeaux ? | 2,23 s |
| Que faire à Limoges ce mois-ci ? | 0,69 s |

Pas de flux : le visiteur attend la réponse entière (jusqu'à ~4 s) avant de voir le premier mot.
Avec le P15 (flux SSE, même modèle), le premier mot arrive en 0,81 s en médiane et 1,86 s au
95e centile ; la réponse complète en 1,84 s en médiane (14 questions réelles,
`docs/measure-20261006.json`).

## 3. Bilan : adéquation aux besoins de mise en production

| Besoin (spécification P15) | P7 | Ce que fait le P15 |
|---|---|---|
| Gestion des nouvelles données | Non (instantané, 93,7 % périmé) | Reconstruction à chaque changement de `content/` (CD), cache d'embeddings par empreinte |
| Versionnement | Non (écrasement, pickle) | Versions immuables + manifeste, pointeur `ACTIVE`, `promote` / `rollback` |
| Barrière d'évaluation | Non (10 questions, manuel, sans seuil) | 45 questions EN/FR, 8 catégories, 10 seuils bloquants + 2 indicatifs, `promote` refuse un échec ; sur le vrai corpus : récupération 1,0, fidélité 0,96, 100 % de refus corrects |
| Journalisation | Non | SQLite : chaque échange, coût, latence, version, avis ; IP hachée, purge 90 jours |
| Monitoring | Non | `/metrics` Prometheus, `/v1/stats`, tableau de bord `/admin`, trous du corpus |
| Garde-fous | Non | 500 caractères, 10/min et 60/jour par IP, budget quotidien, CORS, injections, discrétion |
| Résilience | 500 si Mistral échoue | Modèle de repli, message d'excuse, délais bornés |
| CI/CD | Non | ci.yml (lint, tests simulés, corpus), cd.yml (index, éval, GHCR, SSH, test de fumée, rollback) |

On garde ce qui marchait (FAISS, `mistral-embed`, découpage, prompt fondé sur les sources, idée d'une
évaluation par juge LLM) et on industrialise le reste.
