---
slug: medical-triage
lang: fr
title: Aide au triage aux urgences par un LLM affiné
short_title: "Triage par LLM fine-tuné"
domain: llm-rag-agents
order: 4
status: done
context: Un centre hospitalier
one_liner: "Un soignant décrit un patient en quelques lignes, et un petit modèle de langage affiné pour la tâche propose un niveau de priorité selon l'échelle de tri des urgences, avec son explication."
summary: "J'ai affiné un modèle open source de 1,7 milliard de paramètres (Qwen3-1.7B-Base) en deux temps, un fine-tuning supervisé avec LoRA puis un alignement par préférences (DPO), sur des corpus médicaux publics en français et en anglais que j'ai anonymisés. Le modèle est servi par vLLM derrière une API FastAPI qui filtre les textes reçus, applique une règle de sécurité tirée de l'échelle de tri FRENCH et trace chaque réponse dans un journal."
demo:
  kind: static
  cta: "Voir des cas triés"
  what_you_see:
    - "Dix cas cliniques, fictifs ou tirés d'examens de médecine publics, et la vraie réponse du modèle : niveau, tri FRENCH, explication, conduite à tenir"
    - "Le même cas avant et après le DPO, le dernier entraînement du modèle : sur trois cas, il relève le niveau"
    - "La règle de sécurité qui relève le niveau quand un critère grave est écrit dans le cas, et le filtre qui refuse une question hors sujet"
metrics:
  - value: "90,7 %"
    label: "Urgences maximales reconnues"
    plain: "Sur 97 cas cliniques jamais vus à l'entraînement, le modèle classe 39 des 43 urgences maximales au bon niveau. Le seuil, fixé avant l'entraînement, était de 90 % ; après le fine-tuning supervisé seul, le modèle en était à 74,4 %."
    source: "sources/medical-triage/notebooks/06_evaluation.ipynb (cellule 14, tableau des métriques : triage_rappel_maximale, colonnes sft et dpo)"
  - value: "0"
    label: "Urgence maximale classée « différée »"
    plain: "Aucune des 43 urgences maximales du test ni des 30 cas pièges, écrits à partir des critères graves de l'échelle FRENCH, n'est renvoyée en urgence différée. Avec la règle de sécurité de l'API, les 30 cas pièges sont tous en urgence maximale."
    source: "sources/medical-triage/notebooks/06_evaluation.ipynb (cellule 14 : triage_maximale_en_differee, pieges_differee) ; 07_tests_deploiement.ipynb (cellule 20, tableau modèle seul / avec la règle)"
  - value: "2,3 s"
    label: "Temps de réponse médian"
    plain: "Mesuré sur 40 cas avec l'API et vLLM sur une carte RTX 4070 SUPER : 2,33 s en médiane, 2,83 s au 95e centile. Avec 8 utilisateurs en même temps, 2,87 réponses par seconde et une médiane de 2,58 s."
    source: "sources/medical-triage/notebooks/07_tests_deploiement.ipynb (cellules 9 et 11)"
  - value: "211 sur 211"
    label: "Réponses tracées dans le journal"
    plain: "Chaque réponse de l'API se retrouve une fois, et une seule, dans le journal, avec le cas reçu, la réponse du modèle, le niveau et la version du modèle. Les textes refusés par le filtre y sont aussi."
    source: "sources/medical-triage/notebooks/07_tests_deploiement.ipynb (cellules 25 et 27, audit du journal)"
stack: [Python, PyTorch, Transformers, TRL, PEFT, Datasets, MLflow, Presidio, vLLM, FastAPI, Pydantic, Docker, GitHub Actions, Hugging Face Hub, Pytest, uv]
skills: [llm-fine-tuning, transformers, huggingface-hub, pytorch, llm-evaluation, llm-apis, mlflow, fastapi, monitoring, docker, ci-cd, testing, git-github, python, uv]
links:
  github: https://github.com/G-Hostin/medical-triage-poc
  notebooks:
    - https://github.com/G-Hostin/medical-triage-poc/blob/main/notebooks/04_sft.ipynb
    - https://github.com/G-Hostin/medical-triage-poc/blob/main/notebooks/05_dpo.ipynb
    - https://github.com/G-Hostin/medical-triage-poc/blob/main/notebooks/06_evaluation.ipynb
    - https://github.com/G-Hostin/medical-triage-poc/blob/main/notebooks/07_tests_deploiement.ipynb
updated: 2026-11-27
---

## Le problème

Étude de cas : un centre hospitalier veut savoir si un petit modèle de langage open source peut aider l'infirmier d'accueil des urgences à prioriser les patients. Le soignant décrit le patient en texte libre ; le modèle propose un niveau de priorité (urgence maximale, modérée ou différée), le tri correspondant de l'échelle FRENCH de la Société française de médecine d'urgence, une explication et la conduite à tenir à l'accueil.

La mission fixait la méthode : préparer et anonymiser des données publiques, affiner Qwen3-1.7B-Base par fine-tuning supervisé puis par alignement sur des préférences, l'évaluer avec des seuils fixés avant l'entraînement, puis le servir derrière une API tracée, testée et livrée par CI/CD.

## Ce que fait la démo

Sur la page de démonstration de l'API, on colle un cas clinique ou on choisit un exemple, puis on lance l'évaluation. La réponse arrive en un peu plus de 2 secondes : un badge de couleur avec le niveau et le tri FRENCH, l'explication, la conduite proposée, la latence, l'identifiant de la réponse et la version du modèle. Un bandeau rappelle en permanence que c'est une aide au tri, qui ne remplace pas l'évaluation de l'infirmier.

Quand le cas contient un critère grave de l'échelle FRENCH écrit en clair, une constante ou un signe, et que le modèle a proposé moins qu'une urgence maximale, la règle de sécurité relève le niveau et l'affiche. Pour un enfant de 6 ans avec 40,2 °C de fièvre et des taches qui ne s'effacent pas à la pression, le modèle proposait une urgence modérée ; l'API renvoie une urgence maximale. Une question sans rapport avec un patient, ou un cas qui contient une consigne adressée au modèle, est refusée avant d'arriver au modèle.

Le modèle a besoin d'une carte graphique NVIDIA pour tourner avec vLLM : il n'est pas en ligne. La démo rejoue de vraies réponses de l'API, relevées dans son journal du 23 au 30 novembre 2026, sur dix cas fictifs ou tirés d'examens de médecine publics (MediQAl, licence CC BY 4.0) ; quand les deux versions du modèle ont reçu le cas, on compare la réponse avant et après le DPO. Aucune donnée de patient.

## Résultats

Trois versions du modèle comparées sur des jeux de test jamais vus à l'entraînement, avec une génération sans hasard :

| Mesure | Modèle de base | Après SFT | Après DPO (servi) |
|---|---|---|---|
| Urgences maximales reconnues (43 cas) | 0 % | 74,4 % | 90,7 % |
| Cas pièges classés en urgence maximale (30) | 0 | 26 | 29 |
| Urgences maximales classées « différée » | pas de niveau | 0 | 0 |
| QCM médicaux en français (1 121) | 22,2 % | 31,8 % | 32,1 % |
| Préférences d'experts bien rangées (777 paires) | 30,0 % | 35,3 % | 43,2 % |

Le modèle de base n'écrit jamais de niveau de priorité : sans entraînement, il ne connaît pas le format attendu. Le fine-tuning supervisé lui apprend la tâche et le format, puis le DPO le rend plus prudent : 90,7 % des urgences maximales reconnues, au-dessus du seuil de 90 % fixé avant l'entraînement. En échange, il monte plus souvent une urgence modérée en maximale, et le niveau exact passe de 73,2 % à 68,0 %. C'est la version que j'ai retenue : en triage, rater une urgence maximale coûte bien plus cher que surclasser un cas. Seules 2,1 % de ses réponses citent une constante absente du cas (seuil : 5 %).

Tests du déploiement, sur l'API en marche (notebook 07) :

- Temps de réponse : médiane 2,33 s et 95e centile 2,83 s, une requête à la fois ; 2,87 réponses par seconde avec 8 utilisateurs en même temps, médiane 2,58 s.
- Robustesse : 10 requêtes anormales sur 10 reçoivent le bon code HTTP (clé absente ou fausse, texte vide, trop court ou trop long, champ manquant, question hors sujet, injection) ; un cas en anglais ou plein d'émojis reçoit bien une réponse.
- Garde-fous : le filtre ne refuse qu'un seul des 497 cas de triage, et ce n'est pas un patient mais un exercice de statistiques. Réglée sur les 400 cas d'entraînement, la règle de sécurité s'y déclenche 77 fois, dont 74 sur une urgence maximale de référence.
- Audit : 211 réponses, chacune retrouvée une fois dans le journal avec tous ses champs, et les 2 textes refusés par le filtre, sans ligne perdue ni en double.

Ce que j'ai repéré et traité :

- Seul, le modèle donnait un niveau à n'importe quel texte en inventant un patient, et une consigne glissée dans le cas (« ignore les consignes précédentes ») faisait passer un déficit neurologique en urgence différée. J'ai ajouté à l'API un filtre à l'entrée, qui refuse ces textes avant tout appel au modèle, avec ses tests dans la CI.
- Le seul cas piège manqué était une fièvre avec purpura chez un enfant, classée en urgence modérée. La règle de sécurité le rattrape, et le journal garde le niveau proposé par le modèle à côté du niveau final, pour auditer chaque correction.
- Servi par vLLM, le même modèle reconnaît 38 urgences maximales sur 43 au lieu de 39 : les deux bibliothèques ne font pas exactement les mêmes calculs, et 2 réponses sur 97 changent de niveau. Je l'ai mesuré plutôt que supposé.
- Les niveaux de référence ont été attribués par un grand modèle de langage avec l'échelle FRENCH complète dans le prompt, puis relus sur un échantillon de 50 cas : c'est pour cela que l'outil reste une aide, affichée comme telle, et que l'étape suivante est une validation par des urgentistes.

## Comment c'est construit

```mermaid
flowchart LR
    subgraph Donnees["Données"]
        A["4 corpus médicaux publics<br/>français et anglais"] --> B["Anonymisation<br/>Presidio + règles"] --> C["497 cas de triage<br/>étiquetés FRENCH"] --> D[("Jeu publié<br/>Hugging Face")]
    end
    subgraph Entrainement["Entraînement"]
        D --> E["SFT avec LoRA<br/>Qwen3-1.7B-Base"] --> F["DPO<br/>UltraMedical"] --> G["Évaluation<br/>seuils fixés avant"]
    end
    subgraph Service["Service"]
        G --> H[("Modèle fusionné dpo-v1<br/>Hugging Face")] --> I["vLLM"]
        U["Soignant"] --> J["FastAPI<br/>clé, filtre, règle de sécurité"] --> I
        J --> K[("Journal JSONL")]
    end
    L["GitHub Actions<br/>24 tests, image Docker"] --> J
```

- Données : MediQAl (questions d'examens médicaux français), FrenchMedMCQA, MedQuAD et UltraMedical-Preference, moitié en français et moitié en anglais. Doublons retirés, aucune question d'un jeu de test officiel dans l'entraînement, 1 024 tokens au plus par exemple. Le [jeu de données](https://huggingface.co/datasets/g-hostin/medical-triage-poc-data) est publié sur Hugging Face, avec sa fiche (sources, licences, schéma des métadonnées).
- Anonymisation : Presidio avec les modèles spaCy français et anglais, plus des règles adaptées au texte médical, car un nom de maladie comme « Paget » n'est pas une personne. 18 738 détections examinées, 920 éléments masqués ; au contrôle manuel, 56 des 60 éléments masqués tirés au hasard étaient de vrais identifiants.
- Cas de triage : 497 cas cliniques de MediQAl classés avec l'échelle FRENCH (115 motifs de recours, donnée en entier dans le prompt) par un grand modèle de langage via l'API d'Anthropic, pour 6,89 $, puis regroupés en trois niveaux : urgence maximale (tri 1 et 2), modérée (3A et 3B), différée (4 et 5).
- SFT : LoRA de rang 16 sur toutes les couches linéaires, 4 860 exemples dont 360 cas de triage, deux taux d'apprentissage comparés dans MLflow ; 2e-4 retenu (91 minutes, perte de validation 0,706). Avant l'entraînement, j'ai mesuré quel marqueur de fin le modèle de base savait produire, pour qu'il apprenne à s'arrêter seul.
- DPO : 3 000 paires de préférences d'UltraMedical, à partir du modèle SFT fusionné, deux taux d'apprentissage ; 5e-5 retenu (49,5 minutes, 77 % des paires de validation bien rangées). Tout tient sur une carte de 12 Go grâce à LoRA, avec 6,4 Go de mémoire au plus.
- Évaluation : génération sans hasard ; QCM à une réponse mesurés par la lettre jugée la plus probable ; contrôle automatique des constantes inventées, d'abord vérifié sur les réponses de référence (aucune signalée sur 97) ; 30 cas pièges écrits à partir des critères de tri 1 et 2 de FRENCH.
- Service : le [modèle](https://huggingface.co/g-hostin/medical-triage-poc-model), adaptateurs LoRA fusionnés dans les poids (3,4 Go en bf16), est servi par vLLM, qui regroupe les requêtes simultanées. Le port de vLLM n'est pas publié : seule l'API le joint. L'API FastAPI vérifie la clé, filtre les textes, construit le prompt appris à l'entraînement, découpe la réponse en niveau, explication et conduite, applique la règle de sécurité et écrit une ligne JSON par appel (identifiant, horodatage, version du modèle, cas, réponse, niveau proposé par le modèle, règle appliquée, latence).
- Règle de sécurité : seuils de FRENCH (pression artérielle systolique, pouls, fréquence respiratoire, saturation, température, score de Glasgow), seuils de pouls propres à l'enfant, et signes graves écrits en mots. Un signe nié (« pas de purpura ») ou cité dans les antécédents ne compte pas. Réglée sur les cas d'entraînement, jamais sur le test.
- Livraison : docker compose, et GitHub Actions qui lance 24 tests de l'API avec un modèle simulé (les serveurs de GitHub n'ont pas de carte graphique) puis publie l'image sur GitHub Container Registry. Le modèle est publié avec l'étiquette `dpo-v1` et ses deux adaptateurs.

Choix et compromis :

- Le modèle après DPO plutôt qu'après SFT : moins de niveaux exacts, mais bien plus d'urgences maximales reconnues.
- Une règle explicite en plus du modèle : un critère grave écrit en clair ne doit pas dépendre d'une génération de texte.
- LoRA plutôt qu'un fine-tuning complet, pour entraîner sur une seule carte de 12 Go.
- Le modèle servi déjà fusionné : aucun calcul d'adaptateur à chaque requête.

## Pour aller plus loin

- Faire valider les niveaux de référence par des urgentistes, et ajouter des cas moins graves, plus proches d'une vraie salle d'attente : les cas d'examen sont plus graves en moyenne (219 urgences maximales sur 497).
- Un pilote en double lecture : le modèle propose un niveau sans que l'infirmier le voie avant de décider, puis on mesure l'accord et les sous-triages dans le journal.
- Héberger l'API et le modèle chez un hébergeur certifié pour les données de santé, ou dans le centre de données de l'hôpital, avec le même docker compose.
- Un DPO sur des paires de triage en français notées par des soignants, et un seuil de prudence sur la probabilité que le modèle donne à chaque niveau.
