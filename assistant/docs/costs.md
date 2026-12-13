# Coûts

Tous les chiffres ci-dessous ont été mesurés le 2026-10-06 sur le vrai corpus (`content/`, version
d'index `v20261006-091852-88105c8f`), sauf mention contraire. Sources : manifeste de la version,
rapports d'évaluation (`eval/reports/`), journal SQLite (`data/assistant.sqlite`) et
`docs/measure-20261006.json` (script `scripts/measure.py`).

## Tarifs utilisés

Relevés le 2026-10-06 sur https://docs.mistral.ai/inference/pricing et sur les pages des modèles
(`mistral-embed` : https://docs.mistral.ai/models/mistral-embed-23-12). Conversion en euros au cours de
référence de la BCE du 2026-10-05 : 1 € = 1,1204 $. Les mêmes valeurs sont dans
`src/assistant/pricing.py` : le service s'en sert pour calculer le coût de chaque question.

| Modèle | Rôle ici | Entrée ($/M jetons) | Sortie ($/M jetons) | Accès avec la clé (revérifié le 06/10 vers 11 h) |
|---|---|---|---|---|
| `mistral-embed` | embeddings (index + question) | 0,10 | – | oui |
| `ministral-14b-latest` | réponses, juge | 0,20 | 0,20 | oui |
| `ministral-8b-latest` | repli des réponses | 0,15 | 0,15 | oui |
| `mistral-small-latest` (Small 4) | prévu par la spec | 0,15 | 0,60 | non : 429 « Rate limit exceeded » |
| `mistral-medium-latest` (Medium 3.5) | juge idéal | 1,50 | 7,50 | non : 429 à chaque sonde (5 évaluations sur 5) |
| `mistral-large-latest` | – | – | – | non : 403 (pas dans l'offre) |

Un modèle inconnu est compté au tarif le plus cher (1,50 / 7,50 $), pour que le budget reste prudent.

## Coût de construction de l'index (mesuré)

| Version | Corpus | Documents | Passages | Jetons payés | Coût |
|---|---|---|---|---|---|
| `v20261006-003741-2b230e83` | dev-corpus (temporaire, ancien) | 12 | 63 | 5 669 | 0,000506 € |
| **`v20261006-091852-88105c8f`** | **`content/` (réel)** | **13** | **113** | **25 527** | **0,002278 €** |
| reconstruction du même corpus | inchangé | – | – | 0 | 0 € (version réutilisée) |
| une section modifiée | 1 passage changé | – | 1 | ≈ 230 | ≈ 0,00002 € (test `test_cache_only_embeds_changed_passages`) |

Le corpus réel indexé fait 94 560 caractères, soit 3,70 caractères par jeton. Taille de la version
sur disque : 0,9 Mo (`index.faiss` 463 Ko, `chunks.jsonl` 149 Ko, `manifest.json` 7 Ko).

Le cache par empreinte (SHA-256 du texte du passage, par modèle) garantit qu'un passage inchangé
n'est jamais payé deux fois. Au P7, à titre de comparaison, chaque reconstruction complète coûte
≈ 0,19 € (≈ 2,10 M jetons mesurés, docs/audit-p7.md §2.4).

## Coût par question (mesuré)

| Mesure | Évaluation finale (45 questions) | Serveur réel (14 questions, `measure.py`) |
|---|---|---|
| Jetons d'entrée par réponse générée (moyenne / max) | 1 619 / 2 245 | 1 647 |
| Jetons de sortie par réponse générée (moyenne / max) | 97 / 248 | 106 |
| **Coût par réponse générée** | **0,000308 €** | **0,000314 €** |
| Coût moyen par question (refus déterministes et cache compris) | 0,000294 € | 0,000269 € (2 questions sur 14 servies par le cache) |
| Coût d'une évaluation complète (45 réponses + 30 notes du juge) | 0,0223 € (0,0132 € de réponses + 0,0091 € de juge) | – |

Calcul de contrôle : (1 619 + 97) × 0,20 $ / 1 M = 0,000343 $ = 0,000306 €. Il faut y ajouter
l'embedding de la question (≈ 12 jetons, négligeable). Une question coûte plus cher que sur le corpus
temporaire (0,000190 €) parce que les passages réels sont plus longs (médiane 834 caractères) :
1 619 jetons d'entrée au lieu de 1 031. Avec Mistral Small 4, le coût serait proche
(1 619 × 0,15 + 97 × 0,60 = 0,000301 $ = 0,000269 €).

## Projection mensuelle

Hypothèses : 0,00031 € par question générée. Les questions suggérées par le site sortent du cache et
ne coûtent rien ; elles ne sont pas déduites ici, donc la projection est pessimiste.

| Scénario | Questions / jour | Questions / mois | Coût Mistral / mois |
|---|---|---|---|
| Calme (recherche d'emploi, quelques visites) | 10 | 300 | 0,09 € |
| Normal (candidatures actives, partages LinkedIn) | 50 | 1 500 | 0,47 € |
| Pic (post viral) | 300 | 9 000 | 2,79 € |
| **Plafond dur** (budget quotidien atteint chaque jour) | ≈ 480 | ≈ 14 500 | **4,50 €** |

Coûts annexes :

| Poste | Fréquence | Coût / mois |
|---|---|---|
| Barrière d'évaluation en CD (45 questions + juge, 0,0223 €) | à chaque changement de `content/`, ~8 / mois | ≈ 0,18 € |
| Reconstruction de l'index (passages modifiés seulement) | idem | < 0,01 € |
| Ré-évaluation hebdomadaire de 20 vraies questions par le juge (`judge-logs`, 0,0003 € par note) | 4 / mois | ≈ 0,03 € |
| Hébergement (conteneur sur le VPS déjà payé, plafonné à 512 Mo, ≈ 100 Mo utilisés) | – | 0 € |

**Total attendu en usage normal : ≈ 0,7 € par mois. Plafond absolu : ≈ 4,7 € par mois**, sous
l'objectif de la spécification (< 5 €/mois). Ce plafond vient du budget quotidien
(`DAILY_BUDGET_EUR=0,15`, soit ≈ 480 réponses par jour au coût mesuré). Une fois le budget atteint,
l'assistant n'appelle plus Mistral et renvoie vers le formulaire de contact. Vérifié en réel :
`status: "budget"`, réponse en 0 ms, jauge `assistant_daily_budget_left_eur` à 0.

## Alternative « long contexte » (pour le rapport)

Mettre tout le corpus réel dans chaque prompt représente 94 560 caractères, soit ≈ 25 500 jetons
d'entrée par question (ratio mesuré à la construction) et ≈ 0,0046 € par question avec
`ministral-14b`. C'est **≈ 15 fois plus cher** que le RAG (1 619 jetons) et plus lent. On perd aussi
le score de récupération, qui sert à repérer les trous du corpus, et la citation vérifiable.

## Dépenses réelles du développement initial (2026-10-06)

| Poste | Coût | Source |
|---|---|---|
| 2 constructions d'index | 0,0028 € | `indexes/history.jsonl` |
| 7 évaluations (1 essai court et 6 complètes, dont 5 sur l'index réel) | 0,1250 € | rapports `indexes/*/eval/` |
| Questions servies par l'API locale (50 interactions journalisées) | 0,0093 € | `data/assistant.sqlite` |
| **Total journalisé** | **≈ 0,14 €** | |

Non journalisés : les sondes d'accès aux modèles (une réponse de 3 jetons par modèle) et les mesures
de l'audit du P7 (échantillon de 64 passages, 3 questions). Ils représentent de l'ordre du millième
d'euro.
