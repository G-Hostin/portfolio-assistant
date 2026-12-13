---
slug: attrition
lang: fr
title: Prédiction des départs de salariés
short_title: "Départs de salariés"
domain: ml-mlops
order: 9
status: done
context: Le service RH d'une entreprise tech
one_liner: "Ce salarié risque-t-il de démissionner, et pourquoi ? Le modèle repère les personnes à risque assez tôt pour que les RH puissent agir, et montre ce qui pèse dans chaque prédiction."
summary: "Deux projets en un : d'abord une analyse des raisons de départ, avec un modèle XGBoost expliqué par SHAP, puis la mise en production de ce modèle derrière une API testée et documentée, avec une base de données et une chaîne CI/CD. Le modèle repère environ 2 départs sur 3 dans un groupe de test qu'il n'avait jamais vu."
demo:
  kind: api
  cta: "Évaluer le risque d'un salarié"
  what_you_see:
    - "Une fiche salarié modifiable (heures supplémentaires, satisfaction, salaire, années depuis la dernière promotion), avec des profils tout prêts pour commencer"
    - "Le risque de départ estimé, la décision au seuil retenu, et les facteurs qui ont fait monter ou baisser ce risque"
    - "Sous le capot : l'API elle-même, sa documentation interactive et la base qui enregistre chaque prédiction"
metrics:
  - value: "2 sur 3"
    label: "Départs repérés (rappel 0,68)"
    plain: "Dans un groupe de test de 294 salariés que le modèle n'a jamais vus pendant l'entraînement, 47 étaient partis. Il en a signalé 32."
    source: "sources/employee-attrition-classification/notebooks/05_optimisation_interpretation.ipynb (cellules 13 et 31) ; sources/futurisys-ml-deployment/docs/model_doc.md"
  - value: "0,46"
    label: "Précision des alertes"
    plain: "70 salariés ont été signalés dans ce groupe de test et 32 sont vraiment partis : environ une alerte sur deux est juste. Pour les RH, une fausse alerte coûte un entretien ; un départ manqué coûte une démission que personne n'a vue venir. Le seuil penche donc du côté des départs à repérer."
    source: "sources/employee-attrition-classification/notebooks/05_optimisation_interpretation.ipynb (cellules 13 et 31) ; le chiffre de 70 vient de 32 / 0,457, recalculé avec sources/futurisys-ml-deployment/model/model_xgb.joblib"
  - value: "97 %"
    label: "Couverture de tests de l'API (18 tests)"
    plain: "18 tests automatiques couvrent la validation des données, la préparation, le modèle et les routes de l'API. Ils tournent à chaque envoi de code, et rien n'arrive en production sans qu'ils passent."
    source: "sources/futurisys-ml-deployment/tests/coverage_report.txt ; sources/futurisys-ml-deployment/README.md ; sources/futurisys-ml-deployment/.github/workflows/ci.yml"
stack: [Python, pandas, scikit-learn, XGBoost, imbalanced-learn, SHAP, FastAPI, Pydantic, SQLAlchemy, PostgreSQL, SQLite, Pytest, GitHub Actions, Docker, Hugging Face Spaces, uv]
skills: [classification, xgboost-lightgbm, shap, scikit-learn, fastapi, sql-postgresql, testing, ci-cd, docker, paas-deployment, huggingface-hub, pandas, git-github, python, uv]
links:
  github: https://github.com/G-Hostin/futurisys-ml-deployment
  notebooks:
    - https://github.com/G-Hostin/employee-attrition-classification/blob/main/notebooks/01_exploration.ipynb
    - https://github.com/G-Hostin/employee-attrition-classification/blob/main/notebooks/04_amelioration_classification.ipynb
    - https://github.com/G-Hostin/employee-attrition-classification/blob/main/notebooks/05_optimisation_interpretation.ipynb
updated: 2026-10-06
---

## Le problème

Étude de cas : le service RH d'une entreprise tech voit partir trop de monde. Il veut comprendre pourquoi, puis repérer les salariés à risque avant qu'ils ne posent leur démission. Les données arrivaient en trois fichiers (le SIRH, les évaluations annuelles et un sondage interne) et couvraient 1 470 salariés, dont 237 (16 %) étaient partis.

Le travail s'est fait en deux temps. D'abord une analyse : qu'est-ce qui distingue ceux qui sont partis de ceux qui sont restés, et un modèle peut-il le prédire ? Ensuite, la mise en production de ce modèle : une API qu'une autre application peut appeler, avec validation des entrées, base de données, tests et déploiement automatique.

## Ce que fait la démo

Vous partez d'un profil tout prêt ou vous modifiez une fiche salarié : âge, salaire, heures supplémentaires, les quatre notes de satisfaction, ancienneté, années depuis la dernière promotion, déplacements, etc. L'API renvoie la probabilité de départ estimée, un niveau de risque (faible sous 0,3, modéré jusqu'à 0,545, élevé au-delà) et la décision au seuil de 0,545.

Sous le résultat, les facteurs qui ont pesé sur cette prédiction précise sont listés en mots simples : ceux qui ont fait monter le risque et ceux qui l'ont fait baisser. Ce sont des valeurs SHAP calculées pour ce salarié.

Pour les visiteurs techniques, la page de documentation de l'API permet d'envoyer ses propres requêtes, et chaque appel est enregistré en base avec son résultat.

## Résultats

Sur les 294 salariés du jeu de test (47 départs), au seuil de 0,545 :

- rappel de 0,68 sur les départs : 32 des 47 partants signalés ;
- précision de 0,46 : 32 vrais partants parmi les 70 personnes signalées ;
- F1 de 0,55.

Je n'ai pas pris l'exactitude (accuracy) comme mesure principale. Avec 84 % de salariés qui restent, un modèle qui répond toujours « reste » obtient 84 % d'exactitude et ne repère personne.

Ce qui pousse au départ, selon trois méthodes qui concordent (l'importance propre à XGBoost, l'importance par permutation et SHAP) :

- les heures supplémentaires, de loin le signal le plus fort, et pire encore avec un salaire sous la médiane ;
- une satisfaction faible, en moyenne sur les quatre notes du sondage ;
- la stagnation de carrière : beaucoup d'années dans l'entreprise ou dans le même poste sans promotion ;
- la participation au plan d'épargne entreprise va de pair avec moins de départs.

Ce sont des corrélations, pas des causes. Les heures supplémentaires peuvent cacher du stress ou un management difficile, que les données ne contiennent pas. La qualité du management ou les offres concurrentes manquent aussi, et le jeu de données est petit (237 départs), ce qui limite ce que n'importe quel modèle peut faire.

Une découverte faite en préparant cette démo : en repassant les 294 salariés de test dans l'API d'origine, deux variables sortaient différentes de celles de l'entraînement. L'indicateur « heures sup et bas salaire » utilisait un seuil fixe de 3 000 au lieu du salaire médian (4 919), et un ratio divisait par l'âge au lieu des années de travail. Avec cette API, le modèle repérait 28 partants sur 47 au lieu de 32. Les 18 tests passaient pourtant, car ils vérifiaient des formats et des bornes, pas que l'API donne les mêmes réponses que le notebook. La version derrière cette démo corrige les deux, et un nouveau test vérifie qu'elle repère bien les mêmes 32 sur 47.

## Comment c'est construit

```mermaid
flowchart LR
    U["Client (formulaire web, script)"] -->|"POST /predict, JSON, 25 champs"| V["Pydantic<br/>types et bornes"]
    V --> P["Préparation<br/>25 champs vers 38 variables"]
    P --> M["XGBoost<br/>seuil 0,545"]
    M --> DB[("PostgreSQL<br/>entrées + sorties")]
    M --> R["Réponse<br/>probabilité, niveau de risque"]
    GH["GitHub Actions"] -->|"lint + 18 tests à chaque push"| GH2["merge sur main"]
    GH2 -->|"déploiement automatique"| HF["Hugging Face Spaces (Docker)"]
```

L'analyse, étape par étape :

1. Joindre les trois fichiers sur l'identifiant du salarié (1 470 lignes, 32 colonnes) et comparer partants et restants, avec des tests statistiques (Mann-Whitney, Kolmogorov-Smirnov).
2. Préparer les données : retirer les colonnes constantes, le genre (écart trop faible pour être exploitable) et une colonne très corrélée à d'autres ; regrouper les postes rares ; créer 6 variables (salaire par année d'expérience, satisfaction moyenne, heures sup avec bas salaire, ancienneté par promotion, temps dans le poste rapporté au temps dans l'entreprise, expériences précédentes par année de travail). 38 variables au final.
3. Comparer un modèle de référence qui prédit toujours « reste », une régression logistique et XGBoost. Sans réglage, XGBoost apprenait le jeu d'entraînement par cœur (F1 de 0,91 à l'entraînement, 0,34 en test). Des arbres peu profonds (profondeur 2), du sous-échantillonnage et des pénalités L1/L2 ont réglé le problème.
4. Traiter le déséquilibre. Donner plus de poids aux partants (`scale_pos_weight` à 5,19) a battu SMOTE en validation croisée à 5 plis : F1 de 0,54 contre 0,47.
5. Choisir le seuil de décision sur la courbe précision-rappel, construite avec des prédictions hors pli pour que les données d'entraînement ne se notent jamais elles-mêmes : 0,545.
6. Optimiser avec GridSearchCV : 2 187 combinaisons, 5 plis répétés 3 fois, avec un score personnalisé qui applique le seuil de 0,545. Le rappel en test est passé de 0,62 à 0,68.

Le volet production :

- FastAPI avec des modèles Pydantic : une requête avec un âge sous 18 ans, une note de satisfaction hors de 1 à 4 ou un champ manquant reçoit une erreur 422 avec la raison. La page de documentation est générée à partir des mêmes déclarations.
- Le modèle (un fichier joblib de 272 Ko) est chargé une seule fois au démarrage. La préparation reproduit les étapes du notebook pour une seule ligne.
- SQLAlchemy avec trois tables : les données d'entraînement, les entrées de chaque appel avec l'heure, et les sorties reliées à leur entrée. PostgreSQL en local ; SQLite en CI et sur Hugging Face Spaces, où PostgreSQL n'est pas disponible. Le même code tourne sur les deux, seule l'URL de connexion change.
- GitHub Actions : ruff et les 18 tests à chaque push et pull request ; au merge sur main, les fichiers partent vers Hugging Face Spaces, qui construit l'image Docker et lance l'API. Branches `feature/*` → `dev` → `main`, versions taguées.
- Un écueil pratique : Hugging Face a refusé le fichier du modèle par `git push`, puis par Git LFS, après son changement de système de stockage. L'envoi avec la commande `hf upload` a fonctionné.

Code : [analyse](https://github.com/G-Hostin/employee-attrition-classification) et [API](https://github.com/G-Hostin/futurisys-ml-deployment).

## Pour aller plus loin

- Écrire la préparation des variables une seule fois, dans un module partagé ou un pipeline scikit-learn sauvegardé avec le modèle, au lieu de la recopier du notebook vers l'API. C'est en la recopiant que les deux variables ont divergé.
- Ajouter dès le départ un test de parité : l'API doit donner les mêmes prédictions que le notebook sur le jeu de test. Il aurait trouvé le problème ci-dessus en quelques secondes.
- Prévoir l'authentification et une limite de requêtes dès le début (l'API d'origine n'avait ni l'une ni l'autre), et suivre les prédictions dans le temps pour voir quand les données reçues commencent à dériver.
- Discuter du seuil avec les RH en termes de coût : combien coûte un départ manqué, comparé à un entretien inutile. Le seuil actuel maximise le F1, un compromis technique et non métier.
