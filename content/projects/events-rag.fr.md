---
slug: events-rag
lang: fr
title: Assistant de recommandation d'événements
short_title: "Recommandation d'événements"
domain: llm-rag-agents
order: 8
status: done
context: Une plateforme d'événements culturels
one_liner: "Posez une question avec vos mots et recevez des idées de sorties tirées d'un vrai agenda d'événements, avec les sources sous la réponse."
summary: "Un assistant qui répond aux questions à partir d'un vrai agenda régional d'événements. Il retrouve d'abord les événements qui correspondent à la question, puis fait rédiger la réponse par un modèle de langage à partir de ces seuls événements. Si rien ne correspond, il le dit au lieu d'inventer."
demo:
  kind: api
  cta: "Interroger l'agenda"
  what_you_see:
    - "Des questions suggérées à envoyer d'un geste, ou votre propre question"
    - "Une réponse qui cite de vrais événements, avec une carte et un lien pour chaque source"
    - "Un panneau « Voir ce que l'IA a lu » avec les 5 passages retrouvés et leur proximité avec la question"
metrics:
  - value: "0,98"
    label: "Fidélité"
    plain: "Sur 20 questions annotées à la main, 98 % des affirmations des réponses s'appuient sur les événements retrouvés par la recherche."
    source: "demos/events-rag/data/eval/results_v2.json (v2.summary.faithfulness)"
  - value: "0,89"
    label: "Précision du contexte"
    plain: "Vérifie que les passages placés en tête par la recherche sont bien les utiles. Le pipeline d'origine obtenait 0,73 sur les mêmes questions."
    source: "demos/events-rag/data/eval/results_v2.json (v2.summary.context_precision, p7_pipeline_same_questions)"
  - value: "93 %"
    label: "Événement attendu dans les 5 premiers"
    plain: "Pour 93 % des questions, un événement que j'ai repéré à la main comme pertinent fait partie des 5 passages renvoyés par la recherche. Aucun modèle de langage n'intervient dans cette mesure."
    source: "demos/events-rag/data/eval/results_v2.json (v2.summary.hit_at_5)"
  - value: "100 %"
    label: "Dates et lieux respectés"
    plain: "Chaque événement affiché tombe dans la période et le lieu demandés (« ce week-end », « à Limoges »). Le pipeline d'origine ne respectait la période que dans 43 % des cas."
    source: "demos/events-rag/data/eval/results_v2.json (window_compliance, place_compliance)"
stack: [Python, LangChain, FAISS, Mistral AI, FastAPI, Pydantic, Ragas, Pytest, Docker, uv]
skills: [rag, llm-apis, langchain, vector-search, llm-evaluation, data-ingestion, fastapi, testing, docker, python, uv]
links:
  github: https://github.com/G-Hostin/puls-events-rag
  notebooks: []
updated: 2026-10-08
---

## Le problème

Étude de cas : une plateforme d'événements culturels veut un chatbot capable de répondre à des questions comme « des concerts de jazz à Bordeaux ? ». Un modèle de langage seul répond de mémoire, et il invente sans hésiter un concert qui n'existe pas. L'assistant doit s'en tenir aux vrais événements de la plateforme, montrer d'où vient chaque réponse et dire quand rien ne correspond.

Pour ce portfolio, j'ai retravaillé la première version : les données d'origine étaient périmées, les dates et les lieux n'étaient pas compris, et les réponses sortaient toujours en français.

## Ce que fait la démo

Vous tapez une question ou vous touchez une suggestion. L'assistant cherche parmi les événements culturels à venir d'une région du sud-ouest de la France (données publiques OpenAgenda, reconstruites chaque semaine), garde les 5 passages les plus proches de votre question par le sens, et fait rédiger la réponse par un modèle Mistral à partir de ces seuls passages, dans la langue de votre question. Les dates et les lieux sont compris : « ce week-end », « en novembre », « à Limoges », « en Corrèze ».

Sous la réponse, chaque événement utilisé apparaît sous forme de carte, avec un lien vers la fiche d'origine. Le bouton « Voir ce que l'IA a lu » ouvre les 5 passages retrouvés avec leur score de proximité. Ce panneau montre le principe du RAG (génération augmentée par la recherche) sur un seul écran : le système cherche d'abord, puis rédige.

Les fiches d'événements sont en français : les titres et les lieux apparaissent tels qu'ils ont été publiés.

## Résultats

J'ai écrit un nouveau jeu de test pour cette version : 20 questions annotées à la main (9 en anglais, 11 en français), avec pour chacune les événements pertinents. Pour mesurer ce qu'apportent mes changements, j'ai aussi fait passer le pipeline d'origine sur les mêmes 20 questions, avec le même index, le même modèle de réponse et le même juge. Seul le pipeline change.

| Mesure | Pipeline d'origine | Version actuelle |
|---|---|---|
| Fidélité | 0,88 | 0,98 |
| Pertinence de la réponse | 0,81 | 0,88 |
| Précision du contexte | 0,73 | 0,89 |
| Événement attendu dans les 5 premiers | 80 % | 93 % |
| Réponse dans la langue de la question | 59 % | 100 % |
| Sources dans la période demandée | 43 % | 100 % |
| Sources dans le lieu demandé | 93 % | 100 % |

Les questions hors sujet et les injections de prompt sont refusées à chaque fois. Le premier mot s'affiche en 1,1 s en médiane, et une question coûte environ 0,00035 $.

Données du 6 octobre 2026 : 5 109 événements à venir récupérés, 3 596 gardés après nettoyage, 2 289 servis une fois écartés les agendas emploi et formation et les événements annulés, découpés en 6 128 passages. Construire l'index coûte 0,12 $ d'embeddings.

La première version avait été évaluée avec Ragas sur 10 questions et des données de mai 2026 : fidélité 0,83, pertinence de la réponse 0,83, précision du contexte 0,82.

Limites :

- Avec 20 questions, un écart de 0,05 représente une ou deux questions.
- Le juge est le mien, construit sur les définitions de Ragas, car Ragas ne s'importait pas en Python 3.12. Vérifié sur les 10 réponses de la première version, il est plus indulgent que Ragas sur la fidélité (1,00 contre 0,83) et proche de lui sur la précision du contexte (0,81 contre 0,82). La comparaison ci-dessus reste juste : les deux pipelines passent par le même juge.

## Comment c'est construit

```mermaid
flowchart LR
    subgraph Refresh["Rafraîchissement hebdomadaire (cron)"]
        A["API OpenAgenda<br/>événements à venir"] --> B["Nettoyage et<br/>dédoublonnage"] --> C["Découpage en passages"] --> D["Embeddings Mistral"] --> E[("Index FAISS")] --> Q{"Contrôle<br/>6 vérifications"}
    end
    subgraph Question["Question (POST /ask/stream)"]
        U["Visiteur"] --> F["FastAPI<br/>garde-fous"] --> P["Filtres date<br/>et lieu"] --> G["5 passages les plus proches"] --> H["Modèle Mistral<br/>avec repli"] --> R["Réponse, sources,<br/>passages lus"]
    end
    Q -.->|"bascule"| G
```

- Collecte : l'API open data d'OpenAgenda, région Nouvelle-Aquitaine, événements non terminés. L'API ne parcourt que 10 000 fiches par requête : au-delà, la requête est découpée par département. HTML retiré, événements sans titre, description ou date écartés, doublons supprimés grâce à l'identifiant.
- Indexation : chaque événement devient un document LangChain (titre, catégorie, mots-clés, lieu, description, prochaines dates) avec ses métadonnées à côté (dates, ville, URL). Les documents sont découpés en morceaux de 1 000 caractères avec 200 caractères de chevauchement, transformés en vecteurs par `mistral-embed` (1 024 dimensions) et rangés dans un index FAISS exact sur disque.
- Réponse : les dates et les lieux de la question deviennent des filtres sur les vraies dates et les vraies villes des événements. FAISS classe les passages par similarité cosinus, puis les 300 plus proches sont légèrement reclassés selon les mots de la question (poids 0,03, fixé à l'avance). Le modèle reçoit les 5 meilleurs passages et la date du jour, répond à température 0,3 à partir de ces seuls passages et refuse le hors-sujet. Les modèles sont essayés dans l'ordre avec repli automatique : celui qui répond 429 ou 403 est mis de côté 10 minutes, durée doublée à chaque échec, 6 heures au plus.
- API : FastAPI avec `/ask`, `/ask/stream` (Server-Sent Events : les sources et les passages arrivent avant la réponse), `/suggestions`, `/recorded` (réponses aux questions suggérées, réenregistrées chaque lundi pour l'aperçu de l'accueil), `/health` et `/rebuild` (clé d'administration). Les garde-fous passent avant tout appel payant : question de 300 caractères au plus, filtre des injections de prompt en français et en anglais, cache des questions suggérées, 6 questions par minute et 40 par jour par IP, 25 par minute au total, et un budget quotidien de 0,08 € (environ 230 questions).
- Rafraîchissement hebdomadaire : une tâche cron lance `scripts/refresh.sh` dans un conteneur éphémère. Il récupère les événements, construit le nouvel index dans un dossier à part, fait 6 vérifications déterministes, puis bascule. L'API en service recharge le nouvel index sans redémarrer, la version précédente est gardée pour un retour arrière, et la place sur le disque reste stable : l'index est reconstruit, jamais complété.
- Livraison : Docker (utilisateur non root, mémoire plafonnée à 512 Mo, port lié à localhost derrière Caddy), dépendances verrouillées avec uv, 75 tests Pytest et un test de bout en bout dans le navigateur.

Choix et compromis :

- Des filtres de date et de lieu avant la recherche par le sens : une recherche sémantique ne distingue pas « ce week-end » de « le mois prochain », et elle peut rater un nom de ville exact.
- Un léger reclassement sur les mots de la question plutôt qu'une recherche hybride complète : il fait remonter les titres et les noms de salles exacts sans second index à maintenir.
- Un index FAISS « plat » fait une recherche exacte, sans réglage. Avec environ 6 000 vecteurs, c'est suffisant ; les index approchés (IVF, HNSW) ne se justifient qu'à partir de millions de vecteurs.
- FAISS sur disque plutôt qu'une base vectorielle hébergée : gratuit, pas de service en plus à faire tourner, et reconstruit en une minute et demie environ.
- Température basse, parce que des réponses factuelles et stables comptent plus que le style ici.

## Pour aller plus loin

- Mettre l'API en ligne avec le rafraîchissement hebdomadaire, puis suivre les vraies questions : coût, latence, refus.
- Une recherche hybride complète (BM25 à côté des embeddings) pour les titres d'événements et les noms de salles.
- Porter le jeu de test à 50 questions ou plus, et prendre un juge d'une autre famille de modèles.
- Une mémoire de conversation, pour qu'un visiteur puisse demander « et dimanche ? » après une première réponse.
