---
slug: chess-opening-agent
lang: fr
title: Coach d'ouvertures d'échecs par IA
short_title: "Coach d'ouvertures d'échecs"
domain: llm-rag-agents
order: 1
status: done
context: Une fédération d'échecs
one_liner: "Un agent qui aide de jeunes joueurs à travailler leurs ouvertures : pour la position sur l'échiquier, il rassemble les coups des maîtres, l'avis d'un moteur, un article et des vidéos, puis explique le tout en français."
summary: "Un agent LangGraph qui croise cinq sources pour chaque position d'échecs : la base des parties de maîtres de Lichess, le moteur Stockfish quand on sort de la théorie, des articles Wikichess retrouvés par recherche vectorielle, des vidéos YouTube et un modèle de langage qui rédige l'explication. Lichess et Stockfish choisissent les coups ; le modèle de langage les explique à partir de ces seules données. L'application complète, interface Angular comprise, se lance avec un seul docker compose."
demo:
  kind: api
  cta: "Jouer une ouverture avec le coach"
  what_you_see:
    - "Un vrai échiquier : chaque position jouée est analysée en direct par l'agent, dont les cinq étapes s'allument une à une"
    - "Les coups des maîtres et leurs résultats, Stockfish hors théorie, l'extrait Wikichess, des vidéos, puis l'avis du coach et le modèle qui l'a écrit"
    - "Le mode « l'agent te répond » : il joue en face le coup des maîtres, ou celui de Stockfish hors théorie"
metrics:
  - value: "10 sur 10"
    label: "Bon article retrouvé"
    plain: "Pour chacune des 10 ouvertures de la base, la recherche vectorielle retrouve le bon article Wikichess à partir du nom d'ouverture donné par Lichess. Pour une ouverture absente, l'agent le dit au lieu de citer un article voisin."
    source: "sources/chess-opening-agent/depot/Hostin_Gregory_5_Presentation_102026.pptx (diapo 7, mesures du 12/10/2026) ; sources/chess-opening-agent/backend/app/agent.py (context_node)"
  - value: "0,24 s"
    label: "Explication déjà rédigée"
    plain: "Une position déjà expliquée est relue dans MongoDB en 0,24 s, contre 28,4 s mesurées pour sa première rédaction par Gemini, et ne consomme plus le quota gratuit du modèle."
    source: "sources/chess-opening-agent/depot/Hostin_Gregory_5_Presentation_102026.pptx (diapo 8, mesure du 26/10/2026)"
  - value: "1 appel"
    label: "Pour 8 coups joués d'affilée"
    plain: "L'interface attend 300 ms et annule les analyses dépassées : un joueur qui enchaîne 8 coups ne déclenche qu'un appel à l'agent, pour la dernière position."
    source: "sources/chess-opening-agent/depot/Hostin_Gregory_5_Presentation_102026.pptx (diapo 10, test Playwright du 19/10/2026)"
  - value: "33 s"
    label: "Redémarrage des 8 services"
    plain: "Après un arrêt complet, docker compose relance les 8 services en 33 s et retrouve ses données : 17 recherches de vidéos, 11 explications et les 13 morceaux d'articles. Une installation neuve prend 6 min 29 s, construction des images comprise."
    source: "sources/chess-opening-agent/README.md (sections Démarrage et Données gardées, vérifié le 26/10/2026) ; pptx diapo 12"
stack: [Python, LangGraph, LangChain, Gemini, Milvus, Sentence Transformers, MongoDB, Stockfish, FastAPI, Angular, TypeScript, Docker, Pytest, uv]
skills: [agents, llm-apis, rag, vector-search, langchain, data-ingestion, fastapi, docker, testing, python, uv]
links:
  github: https://github.com/G-Hostin/chess-opening-agent
  notebooks: []
updated: 2026-11-27
---

## Le problème

Étude de cas : une fédération d'échecs veut aider ses jeunes joueurs à travailler leurs ouvertures. Les données existent déjà, mais elles sont éparpillées : les parties des maîtres sur Lichess, un moteur d'analyse comme Stockfish, des articles Wikichess, des vidéos YouTube. Il faut un agent qui les rassemble pour la position qui est sur l'échiquier, et un modèle de langage qui explique le tout en français simple, sans rien inventer : aucun coup, aucun chiffre, aucun nom de variante qui ne vienne pas des données.

La mission imposait la pile technique (LangGraph, FastAPI, Milvus, MongoDB, Angular) et un prototype livré en local avec docker compose. Une seconde partie demandait d'étudier, sans le développer, un système qui retrouve une position précise dans des vidéos.

## Ce que fait la démo

On joue des coups sur l'échiquier, ou on choisit une des six positions préparées. À chaque position, l'interface envoie la FEN (la ligne de texte qui décrit la position) à l'agent, et affiche à côté de l'échiquier :

- le nom de l'ouverture et les coups joués par les maîtres dans cette position, avec le nombre de parties et la part de victoires des blancs, de nulles et de victoires des noirs ;
- l'évaluation de Stockfish et son meilleur coup, quand la position est sortie de la théorie ;
- l'avis du coach, rédigé par un modèle de langage (Gemini, ou Mistral en secours) à partir de ces seules données, avec l'extrait Wikichess qu'il a utilisé ;
- jusqu'à trois vidéos sur l'ouverture, en français d'abord.

Survoler un coup des maîtres le dessine en flèche sur l'échiquier, un clic le joue. Le bouton « Coup conseillé » suit la théorie, et l'échiquier se retourne pour travailler une ouverture avec les noirs.

Sur ce site, l'agent tourne en direct sur mon serveur : chaque position jouée passe par le même graphe LangGraph, et ses étapes s'allument à mesure qu'elles se terminent. Le mode « l'agent te répond » joue en face le coup conseillé. Une position déjà expliquée est relue dans le cache ; au-delà de 15 nouvelles explications par jour et par visiteur, l'analyse s'affiche sans l'explication.

Si le serveur ne répond pas, la démo affiche les analyses des six positions préparées, enregistrées le 4 décembre 2026 avec la même API, dont le coup du berger raté : aucun maître n'a joué la position, et Stockfish annonce un mat en un coup.

Le même agent est aussi un serveur MCP (Model Context Protocol, le standard qui relie un assistant IA à des outils), en ligne à l'adresse https://api.gregoryhostin.com/chess/mcp : Claude, ChatGPT, Claude Code ou tout autre client MCP compatible peut appeler ses six outils en lecture seule (jouer des coups, coups des maîtres, Stockfish, extraits Wikichess, vidéos, analyse complète), lire ses trois ressources et lancer son prompt d'entraînement, avec les mêmes caches et les mêmes limites que la démo. La page du projet montre une session enregistrée contre ce serveur et un mini-inspecteur qui l'appelle depuis le navigateur.

## Résultats

Sur la partie italienne (1.e4 e5 2.Nf3 Nc6 3.Bc4), Lichess reconnaît l'ouverture (code ECO C50) : 51 257 parties de maîtres sont passées par cette position (base des maîtres de Lichess, relevé du 4 décembre 2026). Le coach cite les coups les plus joués avec leurs vrais chiffres (Bc5 dans 26 897 parties, Nf6 dans 22 421) et reprend l'extrait Wikichess sur la Giuoco Piano et la défense des deux cavaliers. La position est dans la théorie : Stockfish n'est pas appelé.

Sur le coup du berger raté (1.e4 e5 2.Bc4 Nc6 3.Qh5 Nf6), aucun maître n'a joué la position. L'agent passe à Stockfish, qui annonce un mat en un coup avec Qxf7#, et le coach le dit sans inventer d'extrait ni de vidéo.

Mesures faites pendant le projet :

- Recherche vectorielle : avec le nom d'ouverture donné par Lichess, le bon article est retrouvé pour les 10 ouvertures de la base (similarité de 0,43 à 0,69).
- Mémoire : une explication déjà rédigée revient en 0,24 s au lieu de 28,4 s ; les vidéos d'une ouverture déjà cherchée, en 0,03 s au lieu de 0,5 à 0,7 s.
- Interface : 8 coups enchaînés, un seul appel à l'agent.
- Livraison : installation neuve en 6 min 29 s (4 min 36 s de construction, 1 min 53 s de démarrage), redémarrage en 33 s avec toutes les données retrouvées.
- Tests : 4 tests Pytest passent en 18 s, sans clé d'API ni Docker, avec Lichess, Stockfish, Milvus, YouTube et Gemini simulés. J'ai vérifié qu'ils échouent si on inverse l'aiguillage vers Stockfish.

Ce que j'ai repéré et traité :

- Pour une ouverture absente de la base, Milvus renvoyait quand même l'article le plus proche, avec un score aussi haut qu'une bonne réponse (la nimzo-indienne ramenait l'est-indienne à 0,511). Un seuil ne pouvait pas trier ces cas : l'agent filtre donc les extraits sur le nom de l'ouverture, et le coach dit qu'il n'a pas d'extrait au lieu de s'appuyer sur un article voisin.
- Aux premiers essais, le modèle ajoutait des noms de variantes de sa mémoire. J'ai durci le prompt : seulement les données reçues, coups écrits comme dans les données, 120 mots au plus. Il l'a respecté sur les positions testées.
- L'offre gratuite de Gemini limite à 20 explications par jour : les explications sont gardées dans MongoDB, et si Gemini refuse, l'analyse s'affiche quand même avec un bouton pour redemander l'explication.

## Comment c'est construit

```mermaid
flowchart LR
    U["Interface Angular<br/>échiquier"] -->|"FEN"| A["FastAPI<br/>/api/v1/analyze"]
    subgraph Agent["Agent LangGraph"]
        L["Lichess<br/>coups des maîtres"] -->|"position connue"| C["Milvus<br/>extraits Wikichess"]
        L -->|"hors théorie"| S["Stockfish<br/>évaluation"] --> C
        C --> V["YouTube<br/>3 vidéos"] --> G["Gemini<br/>explication"]
    end
    A --> L
    G --> R["Coups, évaluation, extrait,<br/>vidéos et explication"]
    M[("MongoDB<br/>vidéos et explications")] -.-> V
    M -.-> G
```

- Agent : un graphe LangGraph de cinq étapes. Lichess d'abord ; si aucun maître n'a joué la position, Stockfish (profondeur 15) ; puis la recherche de l'article, les vidéos et l'explication. L'aiguillage est une règle (la position est-elle connue de Lichess ?), pas une décision du modèle de langage : Lichess et Stockfish choisissent les coups, Gemini les explique.
- RAG : 10 articles Wikichess découpés en 13 morceaux de 1 000 caractères, transformés en vecteurs par Qwen3-Embedding-0.6B (1 024 dimensions, calculés sur CPU) et rangés dans Milvus. La recherche part du nom d'ouverture donné par Lichess, et seuls les morceaux de cette ouverture sont gardés (filtre par métadonnées).
- Explication : Gemini Flash à température 0,2, 300 tokens au plus, réflexion désactivée pour que la réponse ne soit pas coupée. Le prompt donne la position, les coups avec leurs chiffres, l'évaluation et les extraits, et interdit tout ce qui n'est pas dans ces données.
- Vidéos : une seule recherche YouTube par ouverture, vidéos intégrables de 4 à 20 minutes, filtre strict pour un jeune public, au moins 5 000 vues, français en premier, 3 gardées.
- MongoDB garde les vidéos 30 jours, la durée maximale autorisée par le règlement de YouTube (index TTL), et les explications déjà rédigées.
- Interface : Angular 19 avec un échiquier interactif, une façade du coach à base de signaux, une attente de 300 ms avec annulation des appels dépassés, l'ancienne analyse grisée pendant le chargement et un bandeau d'erreur avec « Réessayer ».
- Livraison : docker compose lance 8 services (l'interface servie par nginx, l'API, un indexeur qui remplit Milvus au premier démarrage puis s'arrête, MongoDB, Milvus avec etcd et MinIO), avec des volumes nommés et les clés dans `.env`.

Choix et compromis :

- Un graphe à embranchement fixe plutôt qu'un agent qui choisit ses outils : le choix dépend d'un fait connu, donc une règle est plus rapide, gratuite et toujours identique.
- Un filtre par nom plutôt qu'un seuil de similarité : la mesure sur la nimzo-indienne montre qu'un seuil n'aurait pas séparé les bons et les mauvais articles.
- Gemini Flash, gratuit et bon en français, à la place de Mistral, le modèle du cours, dont l'offre gratuite n'activait plus les clés d'API pendant le projet.
- Le modèle d'embedding tourne sur CPU : l'image Docker évite plusieurs gigaoctets de bibliothèques CUDA.

## Pour aller plus loin

- Afficher les coups de Lichess tout de suite, puis l'explication dès que Gemini répond : sur une position jamais vue, tout attend aujourd'hui le modèle de langage.
- Ajouter des articles Wikichess au-delà des 10 ouvertures courantes de la base.
- Évaluer les explications avec Ragas sur un jeu de positions annotées, pour mesurer leur fidélité aux données reçues.
- Étendre les tests aux autres services.
- Lancer la phase de mesure de l'étude vidéo : lire les échiquiers dans les images des vidéos, ranger chaque position avec la seconde où elle apparaît, et renvoyer un lien qui démarre au bon moment, le tout ajouté au serveur MCP comme un nouvel outil. Critère pour continuer : 95 % d'échiquiers lus sans erreur sur 300 images.
