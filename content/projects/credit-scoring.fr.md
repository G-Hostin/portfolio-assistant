---
slug: credit-scoring
lang: fr
title: Scoring du risque de crédit et surveillance en production
short_title: "Scoring du risque de crédit"
domain: ml-mlops
order: 3
status: done
context: Un organisme de crédit
one_liner: "Un organisme de crédit a quelques secondes pour décider d'un prêt : le modèle estime le risque que le demandeur ne rembourse pas et montre ce qui a pesé sur ce score."
summary: "Un modèle de risque de crédit entraîné sur 307 507 vraies demandes de prêt anonymisées et réglé sur ce que coûtent les erreurs au prêteur : un défaut non détecté compte dix fois plus qu'un bon client refusé. Il tourne derrière une API testée et conteneurisée, qui enregistre chaque prédiction et surveille les changements dans les données reçues."
demo:
  kind: browser
  cta: "Tester une demande de crédit"
  what_you_see:
    - "Une demande de crédit courte, avec des curseurs et des profils tout prêts : sûr, limite, risqué"
    - "Le risque de défaut estimé, la décision, et les facteurs qui ont fait monter ou baisser le score"
    - "Un curseur de seuil qui montre ce que coûte chaque réglage au prêteur, et le contrôle de dérive des données côté production"
metrics:
  - value: "0,785"
    label: "AUC sur 61 502 demandes de test"
    plain: "On prend un demandeur qui a fait défaut et un qui a remboursé : dans 78,5 % des cas, le modèle donne le score de risque le plus élevé au premier. 0,5 serait du pile ou face."
    source: "sources/credit_scoring/notebooks/04_optimization.ipynb (métriques finales, seuil 0,53)"
  - value: "2 sur 3"
    label: "Défauts détectés (rappel 0,67)"
    plain: "Au seuil retenu, le modèle repère environ deux demandeurs sur trois qui feront défaut. Le prix : seulement un refus sur cinq environ concerne quelqu'un qui aurait vraiment fait défaut (précision 0,20)."
    source: "sources/credit_scoring/notebooks/04_optimization.ipynb (métriques finales, seuil 0,53)"
  - value: "× 147"
    label: "Prédictions plus rapides avec ONNX"
    plain: "Servir le modèle avec ONNX Runtime plutôt qu'avec le pipeline Python d'origine fait passer le temps de prédiction de 12,7 ms à 0,09 ms, avec les mêmes scores."
    source: "sources/credit_scoring/notebooks/06_optimization.ipynb (mesure ONNX)"
stack: [Python, pandas, scikit-learn, LightGBM, SHAP, MLflow, FastAPI, ONNX Runtime, PostgreSQL, Docker, GitHub Actions, Evidently, Streamlit, Pytest]
skills: [classification, xgboost-lightgbm, scikit-learn, shap, mlflow, fastapi, onnx, docker, ci-cd, monitoring, evidently, sql-postgresql, testing, pandas, paas-deployment, streamlit, git-github, python, uv]
links:
  github: https://github.com/G-Hostin/credit_scoring
  notebooks:
    - https://github.com/G-Hostin/credit_scoring/blob/main/notebooks/04_optimization.ipynb
    - https://github.com/G-Hostin/credit_scoring/blob/main/notebooks/05_monitoring.ipynb
    - https://github.com/G-Hostin/credit_scoring/blob/main/notebooks/06_optimization.ipynb
updated: 2026-10-06
---

## Le problème

Étude de cas : un organisme de crédit prête à des personnes qui ont peu ou pas d'historique bancaire. Il lui faut un modèle qui estime, à partir d'une demande, la probabilité que la personne ne rembourse pas, et qui en tire une décision : accordé ou refusé. Les deux erreurs possibles n'ont pas le même coût. Prêter à quelqu'un qui fait défaut fait perdre le capital ; refuser quelqu'un qui aurait remboursé fait seulement perdre la marge d'intérêts. La mission fixe la première erreur à 10 fois le coût de la seconde.

Le modèle n'est que la moitié du travail. Il doit aussi tourner comme un service : une API, des tests et un déploiement automatisés, et une surveillance qui donne l'alerte quand les demandes reçues ne ressemblent plus à celles sur lesquelles le modèle a appris.

## Ce que fait la démo

Vous remplissez une demande de crédit courte, avec une dizaine de curseurs (montant, revenus, âge, ancienneté dans l'emploi, scores de crédit externes…), ou vous partez d'un profil tout prêt : sûr, limite ou risqué. Le modèle utilise 795 variables ; celles qui ne sont pas affichées prennent une valeur typique (la médiane).

Vous obtenez la probabilité de défaut estimée, la décision, et les facteurs qui ont fait monter ou baisser le score pour cette demande.

Un second curseur déplace le seuil de décision. Vous voyez combien de bons clients sont refusés, combien de défauts passent entre les mailles, et ce que cela coûte au prêteur avec le rapport de 10 pour 1.

Le volet production présente le rapport de dérive en langage courant : quelles variables d'entrée ont changé par rapport aux données d'entraînement.

## Résultats

Les données sont le jeu public Home Credit Default Risk de Kaggle : 307 507 demandes anonymisées, dont 8,1 % ont fini en défaut. J'ai mis 20 % de côté comme jeu de test (61 502 demandes) et réglé tout le reste en validation croisée à 5 plis.

Sur le jeu de test, au seuil de 0,53 :

- AUC 0,785 : le modèle classe les demandeurs risqués au-dessus des demandeurs sûrs bien mieux que le hasard.
- Rappel 0,67 : environ deux tiers des défauts sont repérés.
- Précision 0,20 : environ un refus sur cinq concerne quelqu'un qui aurait vraiment fait défaut. C'est le compromis que produit un rapport de coût de 10 pour 1, puisqu'un défaut raté coûte autant que dix refus.

Le seuil a été choisi en balayant toutes les valeurs de 0,01 à 0,99 et en gardant celle qui donne le coût métier le plus bas. Avec le rapport de 10 pour 1, il gagne moins de 1 % par rapport au seuil par défaut de 0,5, car la pondération des classes à l'entraînement corrige déjà l'essentiel du déséquilibre. Son vrai intérêt apparaît quand la politique change : avec un rapport de 5 pour 1, le meilleur seuil passe à 0,68 ; avec 20 pour 1, à 0,36. Le prêteur s'adapte en une seconde, sans réentraîner.

Limites :

- Une simple régression logistique atteint 0,773 d'AUC, contre 0,785 pour LightGBM. L'essentiel du signal vient des variables construites, et un modèle plus simple serait un choix défendable là où l'explication compte plus que le dernier point d'AUC.
- Le rapport de 10 pour 1 est une hypothèse de la mission, pas un chiffre mesuré.
- Le contrôle de dérive a été testé sur du trafic simulé. J'ai envoyé un lot de demandes avec des revenus baissés de 40 % et des demandeurs rajeunis, pour imiter une récession. La surveillance a signalé exactement ces deux variables (revenus et âge) et laissé tranquilles les 9 autres variables suivies.

## Comment c'est construit

```mermaid
flowchart LR
    subgraph Entrainement["Entraînement"]
        A["7 tables : demandes et historique de crédit"] --> B["795 variables"] --> C["4 modèles, recherche sur grille du coût métier"] --> D["LightGBM + seuil 0,53"] --> E[("Registre MLflow")]
    end
    E --> F["Export ONNX"] --> G["FastAPI + ONNX Runtime"]
    U["Application cliente"] -->|"POST /predict"| G
    G -->|"enregistré après la réponse"| H[("PostgreSQL")]
    H --> I["Tableau de bord Streamlit : dérive, latence, erreurs"]
    J["GitHub Actions : tests, build Docker, déploiement"] --> G
```

Modélisation :

- Variables : la table principale des demandes, jointe à l'historique auprès des autres organismes, aux demandes précédentes, aux soldes de cartes et aux remboursements d'échéances, agrégés par demandeur. Pour cette étape, j'ai adapté un notebook Kaggle public connu et ajouté des ratios métier. La variable la plus importante est justement l'un de ces ratios : l'annuité divisée par le montant du crédit.
- Quatre familles de modèles comparées (régression logistique, forêt aléatoire, XGBoost, LightGBM), chacune avec une recherche sur grille notée directement sur le coût métier, 48 combinaisons en tout. Tous les essais sont suivis dans MLflow, et le modèle final est enregistré dans le registre avec l'alias `production`.
- Déséquilibre des classes traité par pondération (`scale_pos_weight` ≈ 11,4), imputation faite dans le pipeline scikit-learn pour éviter les fuites en validation croisée.
- Explications : importance globale des variables, et valeurs SHAP pour des demandeurs précis (un défaut évident, un bon payeur évident, un cas limite à exactement 0,53).

Production :

- FastAPI expose `/predict` et `/health`. Chaque prédiction (entrées, score, latence) est enregistrée dans PostgreSQL pour la surveillance.
- Le profilage avec cProfile a montré que l'écriture en base prenait 45 ms sur une réponse de 54 ms. La passer en tâche de fond a ramené la réponse à environ 9 ms. Convertir ensuite le modèle en ONNX a rendu la prédiction 147 fois plus rapide avec des scores identiques (écarts inférieurs à 1e-7), et divisé par deux l'image Docker (de 1,11 Go à 479 Mo), puisque mlflow, LightGBM, scikit-learn et pandas ne sont plus nécessaires à l'exécution.
- L'intégration continue sur GitHub Actions lance les tests Pytest avec mesure de couverture, puis construit l'image Docker. Le déploiement continu redéploie à chaque push sur `main`. Le déploiement d'origine tournait sur Render (API, base et tableau de bord, décrits dans `render.yaml`), avec les secrets gardés dans GitHub, jamais dans le code.
- Surveillance : un tableau de bord Streamlit compare les entrées de production à un échantillon des données d'entraînement (test de Kolmogorov-Smirnov par variable, via Evidently) et suit le nombre d'appels, le taux d'erreur et la latence (moyenne et 95e percentile).

## Pour aller plus loin

- Retirer le genre du demandeur des variables. Le modèle s'en sert (c'est l'une des 15 variables les plus importantes), et un vrai prêteur ne devrait pas décider d'un crédit sur ce critère. Je le retirerais et je vérifierais que les résultats restent comparables d'un groupe à l'autre.
- Calibrer les scores. La pondération des classes les gonfle : un score de 0,53 ne veut pas dire 53 % de risque de défaut. Des probabilités calibrées sont plus faciles à expliquer à un chargé de crédit et au demandeur.
- Tirer le rapport de coût de vrais chiffres (perte moyenne sur un défaut, marge sur un bon prêt) plutôt que d'un 10 pour 1 fixe.
- Surveiller le résultat, pas seulement les entrées. La dérive des entrées n'est qu'un indice ; le vrai test est de savoir si les défauts réels, qui arrivent des mois plus tard, correspondent au risque prévu. J'ajouterais aussi des seuils d'alerte et une règle de réentraînement, au lieu d'un simple tableau de bord.
