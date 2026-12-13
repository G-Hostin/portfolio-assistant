---
slug: lunar-lander
lang: fr
title: Atterrisseur lunaire piloté par IA
short_title: "Atterrisseur lunaire"
domain: reinforcement-learning
order: 6
status: done
context: Une mission d'alunissage
one_liner: "Une IA a appris seule, par essais et erreurs, à poser un module lunaire en douceur sur sa zone cible en économisant le carburant."
summary: "Personne n'a montré à cet agent comment piloter. Il a appris en rejouant une simulation physique encore et encore, avec des points pour chaque bon atterrissage. Le pilote final dépasse le score visé dans 99 essais sur 100, et je l'ai comparé à un second algorithme qui a une bonne moyenne mais s'écrase encore de temps en temps."
demo:
  kind: static
  cta: "Lancer un atterrissage"
  what_you_see:
    - "Un atterrissage piloté par l'IA entraînée, avec les poussées des moteurs et le score en direct"
    - "Un duel sur le même terrain : le pilote PPO se pose essai après essai, le pilote DQN s'écrase parfois"
    - "La courbe d'apprentissage : comment le score a progressé pendant l'entraînement"
metrics:
  - value: "258"
    label: "Score moyen sur 100 atterrissages"
    plain: "Le simulateur considère qu'un score de 200 est un atterrissage réussi. Le pilote entraîné fait 258 en moyenne, avec des scores très réguliers (écart-type de 24)."
    source: "sources/eagle1-pilote-automatique/Mission_Eagle1.ipynb (cellule d'évaluation finale) et README.md"
  - value: "99 sur 100"
    label: "Atterrissages au-dessus de 200"
    plain: "Sur 100 essais, 99 passent la barre. L'autre algorithme testé, DQN, la passe 74 fois."
    source: "sources/eagle1-pilote-automatique/Mission_Eagle1.ipynb (cellule d'évaluation finale) et README.md"
  - value: "+150"
    label: "Le pire des 100 atterrissages"
    plain: "Même son plus mauvais essai fait +150. Le pire essai du meilleur agent DQN est à -310 : un crash."
    source: "sources/eagle1-pilote-automatique/Mission_Eagle1.ipynb (cellules d'évaluation finale et DQN) et README.md"
stack: [Python, Gymnasium, Stable-Baselines3, PyTorch, TensorBoard, FastAPI, Streamlit, uv]
skills: [reinforcement-learning, stable-baselines3, pytorch, fastapi, streamlit, python, uv]
links:
  github: https://github.com/G-Hostin/eagle1-pilote-automatique
  notebooks:
    - https://github.com/G-Hostin/eagle1-pilote-automatique/blob/main/Mission_Eagle1.ipynb
updated: 2026-10-06
---

## Le problème

Étude de cas : une mission d'alunissage a besoin d'un pilote automatique qui pose le module entre deux drapeaux, en douceur et sans gaspiller de carburant. Personne ne peut écrire à la main la bonne suite de poussées pour chaque position de départ. L'idée est de laisser un agent l'apprendre par apprentissage par renforcement : il essaie, reçoit un score, et garde peu à peu ce qui marche.

L'environnement de test est `LunarLander-v3` de Gymnasium. Le simulateur donne des points quand le module se rapproche de la zone et se pose doucement, +100 pour un atterrissage, -100 pour un crash, et de petites pénalités à chaque coup de moteur. La barre fixée par la mission : un score moyen d'au moins 200 sur 100 atterrissages consécutifs.

## Ce que fait la démo

« Lancer un atterrissage » rejoue un épisode piloté par l'agent entraîné, tiré au hasard. On voit le module, les flammes des moteurs quand l'agent les allume, et le score qui évolue pas à pas.

Le duel met les deux agents que j'ai entraînés, PPO et DQN, sur le même terrain. En quelques essais, la différence saute aux yeux : l'un se pose essai après essai, l'autre finit parfois par s'écraser.

La courbe d'apprentissage montre le score pendant l'entraînement. PPO monte régulièrement. DQN fait des montagnes russes.

Les atterrissages affichés ont été pilotés par les modèles entraînés dans le vrai simulateur physique, puis rejoués dans votre navigateur.

## Résultats

L'agent final est un PPO entraîné sur 1 million de pas. Sur 100 atterrissages d'évaluation :

- moyenne 258,1, écart-type 23,8, médiane 261,4 ;
- 99 atterrissages au-dessus de 200 ;
- pire atterrissage à +150.

Pour comparer :

- actions au hasard : moyenne -165,1 ;
- DQN avec les réglages par défaut de la bibliothèque, 100 000 pas : -100,6. Il s'écrase moins brutalement que le hasard, mais seuls 5 atterrissages sur 100 passent 200 ;
- meilleur DQN réglé, 400 000 pas : moyenne 201,5. Il passe la barre en moyenne, mais avec un écart-type de 116,2, seulement 74 atterrissages au-dessus de 200 et un pire essai à -309,9, un vrai crash.

C'est pour cela que j'ai gardé PPO. Une moyenne de 201 obtenue en mélangeant des atterrissages parfaits et des crashs ne répond pas à une mission qui demande un pilote fiable.

Limites : chaque configuration a été entraînée avec une seule graine aléatoire, et le résultat peut bouger de plusieurs dizaines de points d'une exécution à l'autre. L'évaluation sur 100 atterrissages est solide pour l'agent final ; le classement entre les réglages intermédiaires de DQN l'est moins.

## Comment c'est construit

```mermaid
flowchart LR
    M["ppo_lunarlander.zip"] --> API["api.py (FastAPI)<br/>seul fichier qui charge le modèle<br/>et fait tourner la simulation"]
    API -->|"/play, /episode"| GUI["gui.py<br/>un atterrissage, pas à pas"]
    API -->|"/evaluate"| DASH["dashboard.py<br/>fiabilité, précision, carburant"]
    API --> VID["generer_video.py<br/>vidéo des atterrissages"]
```

Le chemin parcouru :

1. Base de référence : actions au hasard, puis DQN avec les réglages par défaut de Stable-Baselines3 sur 100 000 pas.
2. Ablation : j'ai changé un seul hyperparamètre à la fois (taux d'apprentissage, gamma, taille de la mémoire de rejeu, fréquence de mise à jour du réseau cible, taille du réseau) avec le même budget. Un seul réglage comptait : la fréquence à laquelle le réseau cible est recopié. Avec la valeur par défaut de 10 000 pas, il n'est recopié que 10 fois sur tout l'entraînement, et l'agent poursuit une cible figée. Le passer à 250 a fait passer la moyenne de -100,6 à +75,5. Le taux d'apprentissage seul a dégradé le résultat : les réglages ne s'additionnent pas simplement.
3. Tous les réglages réunis (la configuration publiée par le RL Zoo) avec le même budget, puis un entraînement 4 fois plus long. La moyenne a passé 200, mais la courbe d'entraînement oscillait toujours : l'agent oubliait puis réapprenait ce qu'il savait.
4. PPO, avec la configuration du RL Zoo : 16 environnements en parallèle, 1 million de pas. Compté en pas, DQN apprend plus vite. Compté en temps réel, le million de pas de PPO a pris moins de temps que les 400 000 pas de DQN, et sa courbe monte régulièrement.

Tout est enregistré dans TensorBoard pour superposer les courbes.

L'application suit une règle stricte de la mission : tout l'apprentissage par renforcement reste dans l'API. `api.py` charge le modèle et fait tourner la simulation ; les deux pages Streamlit (une visionneuse d'atterrissage pas à pas et un tableau de bord qui mesure la fiabilité, la précision de l'atterrissage et la consommation de carburant) ne font qu'interroger l'API et afficher ce qu'elle renvoie. FastAPI rejette une observation mal formée grâce aux types déclarés, et sa page `/docs` permet d'essayer chaque route sans écrire de client.

## Pour aller plus loin

- Entraîner chaque configuration avec 3 à 5 graines et comparer les moyennes. Avec une seule graine par réglage, certaines de mes comparaisons intermédiaires restent dans le bruit.
- Comparer les algorithmes à temps de calcul égal autant qu'à nombre de pas égal, dès le départ, au lieu d'expliquer l'écart après coup.
- Régler PPO moi-même plutôt que de reprendre les réglages publiés, même si le gain serait faible. La comparaison avec DQN serait plus équitable.
- Tester l'agent dans des conditions plus dures. L'environnement propose du vent et des turbulences, et un pilote qui n'a connu que le temps calme n'est pas prêt pour grand-chose.
- Envoyer des trajectoires plutôt que des images. Par défaut, l'API d'origine renvoie chaque image en PNG, alors qu'un navigateur peut dessiner la scène à partir de quelques nombres par pas.
