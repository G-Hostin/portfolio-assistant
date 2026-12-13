---
lang: fr
title: "Soft skills"
status: short          # version courte du 07/10 ; version longue : docs/p15/textes-longs/
updated: 2026-10-07
skills:
  - id: critical-thinking
    name: Esprit critique
    evidence: [brain-mri]
  - id: rigor
    name: Rigueur
    evidence: [lunar-lander]
  - id: business-sense
    name: Sens du métier
    evidence: [credit-scoring]
  - id: fast-learning
    name: Apprentissage rapide
    evidence: [brain-mri, lunar-lander]
  - id: communication
    name: Pédagogie
    evidence: [work-cf2i]
  - id: autonomy
    name: Autonomie
    evidence: [work-webrio]
---

## Esprit critique

Avant de croire à l'AUC de 0,986 sur les IRM, j'ai cherché ce que le modèle regardait : 96 %
des images « normales » étaient des vues de dessus.

## Rigueur

Mon agent DQN passait la barre de 200 en moyenne mais ratait encore un atterrissage sur
quatre. J'ai mis PPO en concurrence et jugé sur le pire essai, pas sur la moyenne.

## Sens du métier

Pour le crédit, un défaut non détecté coûte dix fois plus qu'un bon client refusé. J'ai réglé
le seuil de décision (0,53) sur ce coût.

## Apprentissage rapide

En deux mois, je suis passé de mon premier réseau de neurones à un ResNet18 fine-tuné sur des
IRM et à un agent PPO qui atteint 258 de moyenne sur 100 atterrissages (cible : 200).

## Pédagogie

Chez CF2i, j'anime des sessions régulières pour que les équipes se servent vraiment des
outils d'IA générative que j'ai déployés.

## Autonomie

J'ai lancé Webrio en 2021 et je le fais tourner seul, de la vente à la mise en ligne : plus de
60 clients.
