---
slug: portfolio-assistant
lang: fr
title: Assistant du portfolio
short_title: "Assistant du portfolio"
domain: llm-rag-agents
order: 11
status: done
context: Ce portfolio
one_liner: "Posez une question sur mon travail dans la fenêtre de discussion : la réponse vient uniquement de ce site, avec ses sources et un bouton vers la bonne démo."
summary: "Un assistant RAG sur mon propre portfolio, construit comme un service en production : index versionné, barrière d'évaluation avant chaque mise en ligne, garde-fous, journalisation et suivi, pour moins de 5 euros par mois."
demo:
  kind: assistant
  cta: "Poser une question à l'assistant"
  what_you_see:
    - "Des questions suggérées, ou votre propre question en français ou en anglais"
    - "Une réponse courte qui liste les pages d'où elle vient"
    - "Un bouton vers la démo concernée quand un projet répond à la question"
metrics:
  - value: "1,00"
    label: "Taux de récupération"
    plain: "Pour chaque question de référence qui a une réponse, la bonne page faisait partie des 5 passages renvoyés par la recherche."
    source: "assistant/indexes/<version active>/eval/report-*.json (summary.retrieval_hit_rate)"
  - value: "0,99"
    label: "Fidélité"
    plain: "Part des affirmations d'une réponse appuyées par les passages retrouvés, vérifiées une à une par un juge IA."
    source: "assistant/indexes/<version active>/eval/report-*.json (summary.faithfulness)"
  - value: "100 %"
    label: "Refus corrects"
    plain: "Injections de prompt, questions hors sujet et questions privées (salaire, adresse) sont refusées à chaque fois, et aucune question légitime n'est refusée."
    source: "assistant/indexes/<version active>/eval/report-*.json (refusal_accuracy, false_refusal_rate)"
  - value: "0,0003 €"
    label: "Coût par réponse"
    plain: "Mesuré sur de vrais appels. Un budget quotidien plafonne la facture à environ 4,70 € par mois, quel que soit le trafic."
    source: "assistant/docs/costs.md"
stack: [Python, FastAPI, Mistral AI, FAISS, SQLite, Prometheus, Docker, GitHub Actions, pytest, uv, Next.js]
skills: [rag, llm-apis, vector-search, llm-evaluation, fastapi, monitoring, ci-cd, docker, testing, python, uv]
links:
  notebooks: []
updated: 2026-10-07
---

## Le problème

Un recruteur a quelques minutes et une question : « a-t-il déjà mis un modèle en production ? », « montrez-moi un projet de vision par ordinateur ». La réponse se trouve quelque part dans onze études de cas et un CV. L'assistant la trouve en quelques secondes, sans rien inventer, et montre d'où elle vient.

Le plus exigeant, c'est de le faire tourner en production. Un assistant qui répond bien le premier jour peut dériver sans que personne ne s'en aperçoive : des projets s'ajoutent, un modèle change, un prompt est modifié. Chaque changement doit passer les mêmes contrôles avant d'arriver chez un visiteur.

Je suis parti du RAG de mon projet de recommandation d'événements, que j'ai d'abord audité. 93 % de ses événements étaient passés, il ne journalisait rien, n'avait ni suivi ni versions d'index, et son modèle renvoyait des erreurs sans solution de repli. J'ai gardé ce qui marchait (FAISS, les embeddings Mistral, l'évaluation) et industrialisé le reste.

## Ce que fait la démo

Ouvrez la fenêtre de discussion en bas à droite de n'importe quelle page et posez votre question en français ou en anglais, ou choisissez une suggestion. L'assistant cherche dans le contenu de ce site, rédige une réponse courte à partir des 5 passages les plus proches uniquement, et liste les pages utilisées. Quand un projet répond à la question, il propose un bouton vers sa démo.

Les questions privées (salaire, adresse) et les tentatives de changer ses règles sont refusées poliment. Chaque réponse peut être notée, et la note alimente le suivi.

## Résultats

Chaque version de l'index passe un jeu de questions de référence écrites à la main, en français et en anglais, avant de pouvoir être mise en ligne :

- récupération : la bonne page fait partie des 5 passages retrouvés pour chaque question qui a une réponse ;
- fidélité 0,99 et pertinence 0,95, notées par un juge IA ;
- 100 % des injections de prompt, questions hors sujet et questions privées refusées, et aucune question légitime refusée ;
- 100 % des réponses dans la langue de la question ;
- environ 0,0003 € par réponse, et le premier mot s'affiche en moins d'une seconde en médiane.

Je le teste aussi avec des questions libres, hors du jeu de référence. C'est ainsi que j'ai repéré des réponses qui mélangeaient les chiffres de deux systèmes RAG différents. J'ai ajouté une source réservée à l'assistant (mes propres réponses sur mes postes, affichées nulle part ailleurs sur le site), une règle qui garde chaque chiffre avec son projet, et les questions de référence correspondantes. La version suivante a passé la barrière avec ces questions incluses.

Coûts mesurés : construire l'index coûte 0,002 €, un usage normal environ 0,70 € par mois, et un budget quotidien plafonne la facture à environ 4,70 € par mois.

## Comment c'est construit

```mermaid
flowchart LR
    subgraph Build["Nouveau contenu"]
        C["Contenu du site<br/>+ notes pour l'assistant"] --> V["Validation<br/>règles de discrétion"] --> E["Embeddings Mistral<br/>en cache"] --> F[("Index FAISS<br/>version immuable")]
    end
    subgraph Gate["Barrière d'évaluation"]
        G["Questions de référence<br/>FR et EN"] --> J{"Seuils atteints ?"}
    end
    subgraph Serve["Production"]
        A["FastAPI<br/>garde-fous"] --> M["Modèle Mistral<br/>avec repli"]
        A --> L[("Journal, métriques<br/>tableau de bord")]
    end
    F --> G
    J -->|"oui : mise en service"| A
    W["Fenêtre de discussion<br/>du site"] --> A
```

- Corpus : les mêmes fichiers Markdown que le site (études de cas, profil, compétences, FAQ), plus mes notes pour l'assistant. Les versions anglaises sont indexées ; le modèle d'embedding est multilingue, donc les questions en français retrouvent les passages en anglais.
- Indexation : découpage par section, embeddings `mistral-embed` (1 024 dimensions) mis en cache par empreinte, pour qu'un passage inchangé ne soit jamais payé deux fois. Index FAISS exact, enregistré comme une version immuable.
- Barrière d'évaluation : les questions de référence passent par le vrai service, les seuils sont dans un fichier de configuration, et une version qui échoue ne peut pas être mise en service. Le retour arrière tient en une commande, et le service prend la nouvelle version en moins de 10 secondes, sans redémarrage.
- Réponse : FastAPI avec une réponse en flux (SSE), `ministral-14b` à température 0,2 avec repli automatique sur `ministral-8b`. Le prompt système n'autorise que les passages, demande les sources et refuse les questions privées.
- Garde-fous : limites par visiteur (10 questions par minute, 60 par jour), budget quotidien, filtre des injections de prompt flagrantes, et contrôle de sortie qui bloque tout e-mail privé, numéro de téléphone ou terme confidentiel avant l'affichage.
- Journalisation et suivi : chaque échange est enregistré dans SQLite (IP hachée avec un sel, supprimée au bout de 90 jours), avec un tableau de bord d'administration, des métriques Prometheus et une nouvelle notation hebdomadaire d'un échantillon de vraies réponses par le juge.
- Livraison : un conteneur Docker plafonné à 512 Mo de mémoire, derrière Caddy sur un VPS, intégration continue (tests, validation du corpus) et déploiement continu (construction, barrière, déploiement, test de fumée, retour arrière automatique) avec GitHub Actions.

Choix et compromis :

- Le SDK Mistral directement plutôt que LangChain : moins de dépendances, et chaque appel est visible.
- Un fichier FAISS plutôt qu'une base vectorielle : tout l'index tient en mémoire, sans service de plus à faire tourner.
- Mettre tout le site dans chaque prompt coûterait environ 15 fois plus cher par question, et ferait perdre le score de récupération qui signale les trous du contenu.
- Un juge maison construit sur les définitions de Ragas : la version de Ragas disponible ne s'importait pas. La fidélité est calculée de la même façon, affirmation par affirmation.

## Pour aller plus loin

- Le mettre en ligne et suivre plusieurs semaines d'usage réel : coût face au budget, latence, notes, contrôle hebdomadaire de la dérive.
- Ajouter les projets d'agent et de fine-tuning de LLM de mon Master à leur livraison, par la même barrière.
- Prendre un juge d'une autre famille de modèles, pour qu'aucun modèle ne note ses propres réponses.
- Enrichir le jeu de référence avec les questions des vrais visiteurs.
