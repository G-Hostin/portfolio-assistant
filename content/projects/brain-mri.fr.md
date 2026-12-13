---
slug: brain-mri
lang: fr
title: Dépistage sur IRM par apprentissage semi-supervisé
short_title: "IRM, apprentissage semi-supervisé"
domain: computer-vision
order: 2
status: done
context: Une startup d'imagerie médicale
one_liner: "Environ 1 500 IRM cérébrales, dont seulement 100 annotées par des médecins : un modèle peut-il apprendre à repérer les tumeurs quand presque rien n'est étiqueté ?"
summary: "J'ai entraîné des modèles à signaler les tumeurs cérébrales à partir d'une centaine d'étiquettes de médecins, et ils ont obtenu des scores presque parfaits. Puis j'ai cherché pourquoi : l'angle de la coupe et la luminosité de l'image, deux détails sans rapport avec une tumeur, trahissaient la réponse. Ma recommandation : corriger la collecte des données avant de passer à grande échelle."
demo:
  kind: static
  cta: "Explorer la carte des IRM"
  what_you_see:
    - "Toutes les IRM placées sur une carte selon leur ressemblance : touchez-en une pour la voir avec ses plus proches voisines"
    - "Un curseur qui ajoute des étiquettes de médecin et les laisse se propager sur la carte"
    - "Un bouton qui recolore la carte selon l'angle de coupe et la luminosité, et révèle le raccourci trouvé par les modèles"
metrics:
  - value: "0,986"
    label: "AUC avec 72 étiquettes de médecin"
    plain: "On montre au modèle une IRM avec tumeur et une IRM saine : dans 98,6 % des cas, il juge la première plus suspecte. Sans aucune étiquette de médecin, il atteint encore 0,964. Des scores aussi hauts méritaient d'être vérifiés."
    source: "Hostin_Gregory_4_Notebook_semisupervise_082026.ipynb (tableau de synthèse, section 11 ; identique à P10/notebooks/04_semi_supervise.ipynb)"
  - value: "96 %"
    label: "De vues de dessus parmi les IRM jugées saines"
    plain: "Dans ce jeu de données, les IRM saines sont presque toutes des vues de dessus, alors que les IRM avec tumeur sont souvent vues de profil ou de face. Le modèle a pris ce raccourci : 96 % des IRM qu'il juge saines sont des vues de dessus (22 sur 23 vérifiées à la main)."
    source: "Hostin_Gregory_4_Notebook_semisupervise_082026.ipynb (contrôle de fuite, section 9) et Hostin_Gregory_1_Notebook_exploration_082026.ipynb (comptage des angles, section 5)"
  - value: "0,79"
    label: "AUC avec la seule luminosité"
    plain: "Même sur des IRM toutes prises sous le même angle, un modèle qui ne mesure que le niveau des pixels les plus clairs devine l'étiquette bien mieux que le hasard (0,5). C'est un second raccourci, sans rapport avec une tumeur."
    source: "Hostin_Gregory_3_Notebook_clustering_082026.ipynb (section 8, test de permutation ; identique à P10/notebooks/03_clustering.ipynb)"
stack: [Python, PyTorch, torchvision, timm, DINOv2, ResNet, scikit-learn, NumPy, pandas, Matplotlib, uv]
skills: [computer-vision, clustering-semi-supervised, classification, pytorch, torchvision-timm, scikit-learn, python, uv]
links:
  github: ""
  notebooks: []
updated: 2026-10-06
---

## Le problème

Étude de cas : une startup d'imagerie médicale veut détecter les tumeurs cérébrales sur des IRM. Elle dispose d'environ 1 500 images, dont seulement 100 ont été annotées par des médecins (saine ou tumeur). Les annotations coûtent cher, et l'étape suivante porterait sur 4 millions d'images avec un budget d'annotation de 5 000 €. Deux questions : un modèle peut-il apprendre quand presque rien n'est étiqueté, et peut-on confier l'essentiel de l'annotation à grande échelle à l'IA ?

## Ce que fait la démo

La démo est une carte du jeu de données, environ 1 400 IRM. Un modèle de vision pré-entraîné (DINOv2) transforme chaque image en une liste de nombres qui décrit son apparence, et les images qui se ressemblent se retrouvent côte à côte. Les IRM annotées par un médecin sont en couleur (saine ou tumeur), les autres en gris. Touchez un point pour voir l'image et ses plus proches voisines.

Un curseur ajoute des étiquettes de médecin, quelques-unes à la fois. On les voit se propager aux images voisines non étiquetées : c'est le principe de l'apprentissage semi-supervisé, peu d'étiquettes et beaucoup de données sans étiquette.

Le dernier bouton montre la découverte. Il recolore la carte selon l'angle de la coupe et selon la luminosité de l'image. Ces deux détails n'ont rien à voir avec une tumeur, et pourtant ils séparent déjà les deux classes.

## Résultats

Étape 1, vérifier les données avant tout modèle. J'ai trouvé 1 506 fichiers au lieu des 1 500 annoncés, des JPEG au lieu de PNG, et aucune métadonnée : impossible de savoir si deux images viennent du même patient. La comparaison des empreintes de fichiers a révélé 96 fichiers en double. 31 images annotées par un médecin se trouvaient aussi dans le lot sans étiquette, sous un autre nom : sans nettoyage, le modèle aurait été noté sur des images déjà vues. Un second passage, par ressemblance visuelle, a écarté 21 quasi-doublons (des copies réenregistrées, aux octets différents). Il restait 1 389 images, dont 97 annotées.

Étape 2, regrouper sans étiquettes. Deux modèles pré-entraînés, ResNet50 et DINOv2, ont transformé chaque image en vecteur, sans aucun entraînement. Le regroupement automatique (clustering) des vecteurs DINOv2 retrouve les étiquettes des médecins avec un ARI de 0,660 (0 correspond au hasard, 1 à une correspondance parfaite). Ces groupes ont servi d'« étiquettes faibles », approximatives, pour les 1 292 images sans étiquette.

Étape 3, entraîner. J'ai affiné un ResNet18 de trois façons et je l'ai évalué en validation croisée à 4 plis sur les 97 images annotées :

| Modèle | Étiquettes de médecin utilisées | AUC |
|---|---|---|
| Supervisé | 72 | 0,986 |
| Semi-supervisé (étiquettes faibles d'abord, puis étiquettes de médecin) | 72 | 0,974 |
| Étiquettes faibles seules | 0 | 0,964 |

Avec seulement 10 étiquettes de médecin, le semi-supervisé atteint 0,978. Le supervisé reste devant quel que soit le nombre d'étiquettes, mais de 0,003 à 0,025 seulement. Deux méthodes semi-supervisées classiques appliquées aux vecteurs DINOv2, le pseudo-étiquetage (0,958) et la propagation d'étiquettes (0,950), font jeu égal avec une régression logistique supervisée (0,955). À rappel égal, le supervisé garde l'avantage : pour attraper 95 % des tumeurs, il déclenche 8 fausses alertes pour 100 alertes justes, contre 17 pour le semi-supervisé.

Étape 4, douter du score. Des résultats presque parfaits sur quelques dizaines d'images de test demandaient une vérification, et la première étape avait déjà mis le doigt sur le problème :

- 96 % des IRM saines sont des vues de dessus, contre 42 % des IRM avec tumeur. La règle « ce n'est pas une vue de dessus, donc c'est une tumeur » tombe juste 29 fois sur 31, sans chercher la moindre tumeur. Quelques images portent même un bandeau de site web : le jeu semble avoir été constitué à partir de pages web, différentes selon la classe.
- Après entraînement, j'ai vérifié les réponses du modèle sur les images sans étiquette dont j'avais relevé l'angle à la main. Sur les 23 qu'il juge saines, 22 (96 %) sont des vues de dessus. Il a appris le raccourci.
- L'éclairage est une seconde fuite, distincte de la première. Cinq nombres qui ne décrivent que l'éclairage de l'image (luminosité moyenne, contraste, part de fond noir, symétrie, niveau des pixels les plus clairs) atteignent déjà 0,82 d'AUC. Sur les seules vues de dessus, le niveau des pixels les plus clairs atteint encore 0,79 à lui seul, et un test de permutation sur 300 tirages exclut le hasard.

J'ai pu neutraliser l'angle. Un petit classifieur a appris l'angle à partir de mes 196 annotations manuelles (99 % de bonnes réponses) et a filtré le jeu pour ne garder que 734 vues de dessus. Sur celles-ci, le score du clustering passe de 0,606 à 0,711, alors que la référence fondée sur l'éclairage reste sous 0,26 : ce qui reste n'est donc pas que le raccourci. La fuite d'éclairage, elle, est toujours là : normaliser chaque image séparément ne l'a pas supprimée.

Ma conclusion : le semi-supervisé tient sa promesse sur le coût (passer de 72 étiquettes de médecin à aucune coûte 0,022 d'AUC), mais tant que les deux fuites sont là, aucun de ces scores ne mesure proprement la détection d'une tumeur. La puissance de calcul n'est pas l'obstacle : à la vitesse mesurée de 190 images par seconde, un seul GPU traiterait 4 millions d'images en 6 heures environ. Il faut corriger la collecte avant de passer à l'échelle : même machine et même protocole pour les deux classes, identifiant du patient dans les métadonnées, et un jeu de validation annoté par des radiologues, tenu à l'écart de l'entraînement.

Limites : 97 images annotées, donc 24 ou 25 images de test à la fois ; une répartition 50/50 entre les classes qui ne reflète pas la rareté réelle des tumeurs ; et pas de découpage par patient, faute de métadonnées.

## Comment c'est construit

```mermaid
flowchart LR
    A["1 506 fichiers"] --> B["Doublons retirés :<br/>empreinte des fichiers, puis ressemblance visuelle"] --> C["1 389 images<br/>dont 97 annotées"]
    C --> D["ResNet50 et DINOv2 gelés<br/>un vecteur par image"]
    D --> E["PCA à 50 dimensions<br/>+ clustering agglomératif"] --> F["Étiquettes faibles<br/>pour 1 292 images"]
    F --> G["ResNet18 affiné :<br/>faible seul, supervisé, semi-supervisé"]
    C --> H["Contrôles de fuite :<br/>angle de coupe, luminosité"]
    H -.-> G
```

- Prétraitement : redimensionnement en 224×224 et normalisation ImageNet, que les deux modèles attendent. J'ai aussi essayé de normaliser chaque image séparément pour effacer les écarts de luminosité. Cela n'a rien changé, car la fuite est portée par les pixels les plus clairs par rapport au reste de l'image.
- Vecteurs : ResNet50 à deux profondeurs (la dernière couche `avgpool`, 2 048 nombres, et la couche intermédiaire `layer3`, 1 024 nombres, récupérée avec un hook) et DINOv2 ViT-S/14 (384 nombres), tous gelés. L'extraction des 1 410 images uniques a pris 7,4 secondes sur GPU. Avec k-means, la couche intermédiaire de ResNet bat la dernière (ARI 0,443 contre 0,208) : la dernière couche est spécialisée dans les photos du quotidien.
- Clustering : k-means, agglomératif et DBSCAN, notés à l'ARI contre les étiquettes des médecins et contre l'angle de coupe. DBSCAN n'a trouvé aucune structure exploitable en 50 dimensions (ARI 0,068). Avant tout cela, j'ai fixé une barre à battre : les cinq nombres qui ne décrivent que l'éclairage.
- Entraînement : ResNet18 avec les premières couches figées, seuls le dernier bloc et la couche de décision apprennent (8,4 millions de poids sur 11,2). Le taux d'apprentissage et le nombre d'époques ont été réglés sur un découpage interne aux données d'entraînement, jamais sur les images de test, et le rappel sur ce découpage de validation allait de 0,22 à 1,00 selon le réglage. J'ai aussi fait varier le nombre d'étiquettes de médecin (10, 20, 40, toutes) pour voir où les étiquettes faibles aident le plus.
- Métriques : rater une tumeur est l'erreur la plus grave, donc le rappel sur la classe tumeur passe en premier, complété par le F2 (le rappel y compte deux fois plus que la précision) et par l'AUC pour comparer les modèles sans dépendre d'un seuil. Avec un jeu de test à 50/50, l'exactitude (accuracy) serait trompeuse.

Le code de ce projet n'est pas publié sur GitHub.

## Pour aller plus loin

- Demander comment les images ont été collectées, et les identifiants patients, avant d'écrire la moindre ligne de modèle. Les deux fuites viennent de la collecte, pas de la modélisation.
- Intégrer les contrôles de fuite au pipeline dès le premier jour : une référence fondée sur l'éclairage à battre et un score ventilé par angle de coupe, pour que l'alerte arrive avec les premiers résultats et non après.
- Essayer un modèle pré-entraîné sur des images médicales plutôt que sur des photos du quotidien.
- Trouver un moyen de supprimer la fuite d'éclairage (standardisation de l'intensité par appareil, ou un jeu où les deux classes viennent des mêmes machines), puis mesurer à nouveau.
- Répéter la validation croisée avec plusieurs découpages aléatoires. Avec 24 images de test par découpage, les écarts entre méthodes sont réels mais leur ampleur reste incertaine.
