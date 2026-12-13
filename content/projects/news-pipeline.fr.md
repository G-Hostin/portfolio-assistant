---
slug: news-pipeline
lang: fr
title: Pipeline de données contre les fake news
short_title: "Pipeline contre les fake news"
domain: data-engineering
order: 10
status: done
context: Une équipe de fact-checking
one_liner: "Avant d'entraîner un détecteur de fake news, il faut des exemples propres. Ce pipeline collecte chaque nuit des articles et leurs images depuis six sources françaises, dont un site satirique."
summary: "Un pipeline de données automatisé, orchestré avec Airflow. Chaque nuit, il récupère des articles depuis une API d'actualité, quatre flux RSS et un site satirique, les nettoie, garde chaque texte relié à son image et charge le résultat dans PostgreSQL, avec des contrôles qualité automatiques. On obtient un jeu de données prêt pour un futur détecteur qui lit à la fois le texte et l'image."
demo:
  kind: static
  cta: "Jouer : vraie info ou satire ?"
  what_you_see:
    - "Un titre tiré des données collectées : vous devinez vraie info ou satire, puis la source s'affiche, avec un score sur 10"
    - "Un explorateur des articles collectés, avec des filtres par source et par date et quelques chiffres simples"
    - "Le pipeline Airflow de chaque nuit, dessiné étape par étape : extraction, transformation, chargement, contrôle qualité"
metrics:
  - value: "535"
    label: "Articles propres et uniques"
    plain: "La dernière exécution a relu les 1 867 lignes brutes collectées jusque-là et gardé 535 articles uniques une fois les doublons retirés. Chacun a un titre, un texte, une date, une source et un identifiant stable."
    source: "P12/data/processed/articles.parquet ; P12/logs/dag_id=etl_multimodal_news/run_id=manual__2026-10-05T144237.381385+0000/task_id=transform/attempt=1.log"
  - value: "92 %"
    label: "Articles avec une image vérifiée"
    plain: "490 des 535 articles ont une image téléchargée et contrôlée. Les 45 autres sont gardés et signalés : l'équipe qui entraînera le détecteur décidera quoi en faire."
    source: "P12/data/processed/articles.parquet (colonne a_image) ; même log de transformation"
  - value: "~30 s"
    label: "Durée d'une exécution de nuit"
    plain: "Trois extractions tournent en parallèle, puis le nettoyage, le chargement et le contrôle qualité. Une exécution de plus de 5 minutes déclenche une alerte."
    source: "P12/livrables/etape5_plan_monitoring.md (sections 2 et 3, PDF dans sources/multimodal-news-extraction/livrables/) ; sources/multimodal-news-extraction/src/config.py"
stack: [Python, Apache Airflow, PostgreSQL, Docker Compose, pandas, Parquet, requests, feedparser, BeautifulSoup, Pillow, Streamlit, uv]
skills: [data-ingestion, airflow, sql-postgresql, pandas, docker, monitoring, streamlit, python, uv]
links:
  github: https://github.com/G-Hostin/multimodal-news-extraction
  notebooks:
    - https://github.com/G-Hostin/multimodal-news-extraction/blob/main/notebooks/exploration.ipynb
    - https://github.com/G-Hostin/multimodal-news-extraction/blob/main/notebooks/diagnostic_donnees.ipynb
updated: 2026-10-06
---

## Le problème

Étude de cas : une équipe de fact-checking veut un modèle qui repère les fake news. Les plus courantes mêlent texte et image : une vraie photo sortie de son contexte, une image retouchée, un titre qui ne correspond pas à la photo. Pour apprendre cela, un modèle a besoin de beaucoup d'exemples où chaque texte reste attaché à son image. Mon travail portait sur l'étape d'avant le modèle : collecter ces exemples automatiquement, chaque jour, et les ranger propres.

J'ai travaillé sur des sources françaises : l'API d'actualité NewsData.io, les flux RSS du Monde, de franceinfo, des Décodeurs et de 20 Minutes Fake Off (ces deux derniers sont des rubriques de fact-checking), et Le Gorafi, un site satirique, collecté par scraping. Aucun modèle n'est entraîné dans ce projet. C'est de l'ingénierie des données : collecte, nettoyage, stockage, planification et surveillance.

## Ce que fait la démo

Le jeu affiche un titre tiré des données collectées. Vous choisissez : vraie info ou satire ? La réponse et la source s'affichent tout de suite, et votre score tombe après dix titres. C'est moins facile qu'il n'y paraît, car la satire imite le style des vrais articles. C'est aussi pour ça que les données ont besoin d'étiquettes avant de servir à un entraînement (voir plus bas).

L'explorateur liste les articles collectés, avec des filtres par source et par date et quelques chiffres : nombre d'articles par source, part avec une image.

Un schéma déroule le pipeline de chaque nuit. Le pipeline lui-même ne tourne pas sur ce site : la démo lit un export de ses résultats.

Seuls les titres et les liens vers les articles d'origine sont publiés ici. Les textes complets et les images appartiennent à leurs éditeurs et restent en dehors du site.

## Résultats

Le jeu de données final, après l'exécution du 5 octobre 2026 :

- 535 articles uniques, à partir de 1 867 lignes brutes collectées au fil des exécutions ;
- 266 venus de l'API d'actualité (73 médias différents), 112 de franceinfo, 77 du Monde, 33 de 20 Minutes Fake Off, 29 des Décodeurs, 18 du Gorafi ;
- 490 avec une image vérifiée (92 %) ; 19 articles dont l'image est aussi utilisée par un autre article sont signalés plutôt que supprimés ;
- 62 articles issus de rubriques de fact-checking.

Chaque exécution consomme 5 des 200 crédits quotidiens de l'offre gratuite de l'API. Le site satirique est collecté poliment : lecture du robots.txt d'abord, 2 secondes de pause entre deux pages et 10 articles au plus par exécution.

Les limites, sans détour :

- Presque pas d'étiquettes. Seuls les 18 articles satiriques en ont une, et la satire n'est pas de la désinformation. Un détecteur entraîné à distinguer Le Gorafi du Monde apprendrait un style d'écriture, pas à repérer un mensonge. Des étiquettes utiles viendraient de fact-checkers (Google Fact Check Tools) ou d'un jeu de données de recherche comme Fakeddit. Je les ai étudiés dans le rapport sur les sources et gardés pour l'étape suivante.
- L'offre gratuite de l'API donne une courte description, pas l'article complet, avec 12 heures de retard.
- 18 titres satiriques, c'est peu pour le jeu. En avoir plus demande de collecter davantage, lentement et dans les règles du site.
- Les flux RSS du Monde sont réservés à un usage personnel. Cela convient pour une étude, mais il faudrait vérifier avant tout autre usage.

## Comment c'est construit

```mermaid
flowchart LR
    A["API NewsData.io"] --> E1["extract_newsdata"]
    B["4 flux RSS"] --> E2["extract_rss"]
    C["Le Gorafi (scraping)"] --> E3["extract_legorafi"]
    E1 --> T["transform<br/>nettoyage des URL et des textes,<br/>doublons, contrôle des images"]
    E2 --> T
    E3 --> T
    T --> P[("articles.parquet")]
    P --> L["load<br/>ajout ou mise à jour selon l'id"]
    L --> DB[("PostgreSQL")]
    L --> Q["contrôle qualité<br/>seuils"]
    DB --> D["Tableau de bord Streamlit<br/>utilisateur en lecture seule"]
```

Choix et compromis :

- Un module par source, et des fonctions communes pour le nettoyage, le téléchargement des images et la sauvegarde. Si une source plante, l'erreur part dans les logs et les autres continuent. Dans Airflow, la transformation tourne avec `trigger_rule="all_done"` pour la même raison, et chaque tâche a droit à un nouvel essai 5 minutes après un échec.
- L'identifiant d'un article est un hash de son URL nettoyée (sans paramètres de suivi), et le fichier image porte le même identifiant. Le texte et l'image restent reliés, et le chargement peut être relancé sans risque : la tâche `load` ajoute ou met à jour selon l'identifiant, donc deux exécutions donnent la même table.
- La transformation relit tous les fichiers extraits à chaque fois. C'est plus lent que de ne traiter que les nouveaux, mais deux exécutions sur les mêmes données donnent toujours le même résultat, et chaque étape note dans les logs combien de lignes elle a modifiées ou écartées.
- Parquet pour le jeu de données, parce qu'il garde les types (dates, entiers). PostgreSQL pour la table partagée, parce que le schéma est fixe et qu'une clé primaire sur l'identifiant bloque les doublons d'une nuit à l'autre. La base tourne dans son propre conteneur, séparé de la base interne d'Airflow, joignable seulement depuis la machine, avec deux rôles : un rédacteur pour le DAG et un utilisateur en lecture seule pour le tableau de bord. Les mots de passe et la clé d'API sont dans un fichier `.env`, et Airflow chiffre les connexions qu'il stocke avec une clé Fernet.
- Surveillance. Chaque tâche écrit ses chiffres (lignes en entrée, en sortie, images, durée, crédits d'API) dans une table `pipeline_metrics`. La dernière tâche les compare à des seuils rangés dans un seul fichier de configuration. Une extraction qui échoue encore après son nouvel essai, ou aucun article chargé, fait passer l'exécution en rouge. Moins de 60 % d'articles valides pour une source, moins de 80 % avec une image, une exécution de plus de 5 minutes ou plus de 150 crédits d'API dans la journée déclenchent un avertissement. Le tableau de bord Streamlit lit la même table et signale aussi un pipeline qui n'a pas tourné depuis 26 heures, un cas qu'Airflow ne peut pas voir seul.
- Un changement de cap en cours de projet : au départ, j'écartais les articles sans image. Puis la consigne a changé : ils sont maintenant conservés et signalés par une colonne `a_image`, et seuls les doublons et les articles sans titre ou sans texte sont retirés.

## Pour aller plus loin

- Prévoir les étiquettes dès le premier jour. Un détecteur a besoin d'exemples « vrai » et « faux », et je brancherais une source de fact-checking pendant la construction de la collecte, pas après.
- Le faire tourner sur un petit serveur. Sur un ordinateur portable, la planification de nuit ne s'exécute que si l'ordinateur est allumé.
- Envoyer les alertes par e-mail ou messagerie. Aujourd'hui, une exécution en rouge n'est visible que si l'on ouvre Airflow ou le tableau de bord.
- Payer le texte complet des articles si le détecteur en a besoin. Les courtes descriptions de l'offre gratuite limitent ce qu'un modèle de texte peut apprendre.
