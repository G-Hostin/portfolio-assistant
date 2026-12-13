---
slug: building-energy
lang: fr
title: Prévision de la consommation énergétique des bâtiments
short_title: "Énergie des bâtiments"
domain: ml-mlops
order: 5
status: done
context: Une ville qui vise la neutralité carbone
one_liner: "Mesurer la consommation d'énergie d'un bâtiment prend du temps et coûte cher. Peut-on la prévoir à partir d'une simple description du bâtiment ?"
summary: "Un modèle de régression entraîné sur de vraies données ouvertes de Seattle : 1 473 bâtiments non résidentiels, décrits uniquement par ce que l'on sait sans compteur (taille, usage, âge, emplacement). Il explique 73 % des écarts entre bâtiments : assez pour les classer et décider par où commencer, pas pour estimer précisément un bâtiment. Il tourne dans le navigateur, sur une carte de la ville."
demo:
  kind: browser
  cta: "Explorer la carte"
  what_you_see:
    - "Une carte de Seattle avec les 295 bâtiments que le modèle n'a jamais vus à l'entraînement, colorés selon la justesse de la prédiction"
    - "Touchez un bâtiment : sa consommation mesurée à côté de la prédiction, en MWh par an"
    - "Un formulaire pour décrire un bâtiment (type, surface, année de construction, étages, quartier) et obtenir une estimation, aussi exprimée en foyers américains moyens"
metrics:
  - value: "0,73"
    label: "R² sur 295 bâtiments de test"
    plain: "Le modèle explique 73 % des écarts de consommation entre des bâtiments qu'il n'a jamais vus. 1 serait parfait, 0 ne ferait pas mieux que donner le même chiffre à tous les bâtiments. La surface fait l'essentiel du travail : mélanger cette seule colonne efface presque tout."
    source: "sources/seattle-building-energy-prediction/P3_template_modelistation_supervisee_data_scientist.ipynb (cellule 77 : Ridge_RMSE, R² 0,732 ; cellule 80 : importance par permutation) ; demos/building-energy/docs/metrics.json (test_r2 0,7316, réentraîné)"
  - value: "1 023 MWh"
    label: "Erreur moyenne par bâtiment et par an"
    plain: "Environ la consommation annuelle de 45 foyers américains moyens. Dans l'unité du jeu de données : 3,49 millions de kBtu. Les grands bâtiments font les grandes erreurs ; pour comparer, le bâtiment de test médian consomme 803 MWh par an."
    source: "demos/building-energy/docs/metrics.json (test_mae 3 490 490 kBtu ; plain.test_mae_kwh, plain.test_mae_us_homes, plain.median_building_test_kwh) ; cellule 77 du notebook (MAE 3 490 487 kBtu) ; EIA RECS 2020, tableau CE1.1, cité dans demos/building-energy/public/README.md"
  - value: "57 %"
    label: "Erreur médiane"
    plain: "La moitié des bâtiments sont prédits à moins de 57 % de leur consommation mesurée, et seulement 1 sur 4 environ à moins de 25 %. C'est assez pour classer les bâtiments et choisir lesquels regarder en premier, pas pour estimer un bâtiment précis."
    source: "demos/building-energy/docs/metrics.json (plain.median_abs_pct_error_test 0,566 ; plain.share_within_25pct_test 0,261)"
stack: [Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn, JavaScript, MapLibre GL, OpenFreeMap, uv]
skills: [regression, scikit-learn, pandas, python, uv]
links:
  github: https://github.com/G-Hostin/seattle-building-energy-prediction
  notebooks:
    - https://github.com/G-Hostin/seattle-building-energy-prediction/blob/main/P3_template_modelistation_supervisee_data_scientist.ipynb
updated: 2026-10-06
---

## Le problème

Étude de cas : une ville qui vise la neutralité carbone doit savoir combien d'énergie consomment ses bâtiments, mais faire mesurer et déclarer chaque bâtiment est long et coûteux. La question : un modèle peut-il prévoir la consommation annuelle d'un bâtiment à partir de ce qui est déjà connu ? Son type, sa surface, son âge, son nombre d'étages et son emplacement.

Les données sont réelles : les données ouvertes de la ville de Seattle sur l'énergie des bâtiments en 2016, soit 3 376 bâtiments. Le projet ne porte que sur les bâtiments non résidentiels. La cible est l'énergie totale consommée sur place en un an, corrigée de la météo.

## Ce que fait la démo

La carte montre les 295 bâtiments de test, ceux mis de côté et jamais utilisés pour entraîner le modèle. Chaque point est coloré selon la justesse de la prédiction : à moins de 25 %, écart de 25 à 50 %, ou écart de plus de 50 %. Touchez-en un pour voir sa consommation mesurée à côté de la prédiction, en MWh par an, et l'écart en pourcentage. Une case affiche aussi les bâtiments d'entraînement, sans comparaison, puisque le modèle les a déjà vus.

Le formulaire permet de décrire un bâtiment : type (19 au choix), surface, année de construction, étages, quartier, et s'il utilise du gaz naturel ou s'il est raccordé au réseau de vapeur urbain. L'estimation s'affiche pendant la saisie, en MWh par an et en foyers américains moyens.

Tout tourne dans le navigateur. Le modèle est une liste de coefficients, 10 Ko de données, et les fichiers de la démo pèsent 42 Ko une fois compressés, plus la bibliothèque de carte.

## Résultats

Après nettoyage, il reste 1 473 bâtiments, partagés à 80/20 : 1 178 pour l'entraînement, 295 pour le test. Sur les bâtiments de test, le modèle final (une régression Ridge) obtient :

- un R² de 0,73 : il explique 73 % des écarts de consommation entre bâtiments ;
- une erreur moyenne de 3,49 millions de kBtu, soit 1 023 MWh par bâtiment et par an, à peu près ce que consomment 45 foyers américains moyens en un an. La racine de l'erreur quadratique moyenne (RMSE) est de 7,33 millions de kBtu (2 148 MWh) ; elle est plus élevée parce que les plus grands bâtiments font les plus grandes erreurs ;
- une erreur médiane de 57 % : la moitié des bâtiments sont prédits à moins de 57 % de leur consommation réelle, et 26 % à moins de 25 %.

Le modèle n'est donc précis pour aucun bâtiment pris seul. Il sait mieux les classer. En le vérifiant pour la démo, j'ai trouvé que 23 des 30 bâtiments de test qui consomment le plus figuraient parmi les 30 que le modèle place en tête. La surface fait l'essentiel de ce travail : mélanger cette seule variable fait baisser le R² de 0,72. Les variables suivantes, la surface par étage et le type d'usage, le font baisser d'environ 0,04 chacune.

J'ai comparé quatre familles de modèles avant tout réglage. Un modèle de référence qui prédit toujours la médiane obtient un R² de -0,10 sur le test. Une régression à vecteurs de support (SVR) avec ses réglages par défaut ne fait pas mieux. La régression linéaire simple atteint 0,76 sur le test, mais seulement 0,47 en validation croisée : son score dépendait beaucoup des bâtiments sur lesquels on la testait. Une forêt aléatoire obtient 0,64 dans les deux cas, et 0,95 sur ses propres données d'entraînement : un cas net de surapprentissage. J'ai ensuite réglé les deux familles par recherche d'hyperparamètres, avec Ridge (une régression linéaire qui pénalise les grands coefficients) côté linéaire. Ridge avec alpha = 10 a le RMSE de test le plus bas des modèles réglés : 7,33 millions de kBtu, contre 8,23 millions pour la meilleure forêt aléatoire. La régression linéaire non réglée faisait un peu mieux sur ce jeu de test précis (7,00 millions) : une raison de plus de juger les modèles en validation croisée (voir la dernière partie). Pour Ridge, prédire le logarithme de la consommation, puis revenir à l'échelle normale, a nettement dégradé l'erreur (R² de 0,20).

Limites :

- 21 des 295 prédictions de test sont nulles ou négatives, surtout pour de petits entrepôts et bureaux. Un modèle linéaire sur la consommation brute peut descendre sous zéro ; la démo affiche « ≤ 0 » et explique pourquoi.
- Le quartier pèse beaucoup. Pour une même description de bâtiment, l'estimation va de 622 à 1 620 MWh selon l'emplacement. Un petit ou moyen bureau typique (3 450 m²) est estimé à 1 055 MWh, alors que la médiane réelle de ce type est de 624 MWh.
- Les données ne disent rien de l'usage quotidien : horaires d'ouverture, équipements, isolation. Une bonne part de l'erreur restante vient sans doute de là.

## Comment c'est construit

```mermaid
flowchart LR
    A["Données ouvertes de Seattle 2016<br/>3 376 bâtiments"] --> B["Non résidentiels, conformes,<br/>cible valide : 1 473"]
    B --> C["Retrait des colonnes<br/>qui donnent la réponse"]
    C --> D["24 variables :<br/>taille, usage, âge, emplacement"]
    D --> E["Imputation, mise à l'échelle,<br/>one-hot : 149 colonnes"]
    E --> F["Ridge, alpha 10"]
    F --> G["model.json, 10 Ko"]
    G --> H["predict.js dans le navigateur"]
    H --> I["Carte : mesuré contre prédit"]
    H --> J["Décrivez votre bâtiment"]
```

Le notebook :

- Périmètre : retrait des immeubles d'habitation collectifs et des autres bâtiments résidentiels (de 3 376 à 1 629), uniquement les bâtiments dont la déclaration est marquée conforme (1 510), une cible positive et au moins un étage (1 489), puis retrait des 0,5 % qui consomment le moins et le plus (1 473). Chaque étape est tracée avec son nombre de lignes.
- Fuite de données : j'ai retiré toutes les colonnes qui donnent la réponse ou qui en découlent. Ce sont l'énergie par pied carré, les consommations d'électricité, de gaz et de vapeur, les émissions de gaz à effet de serre, le score ENERGY STAR et l'autre version de l'énergie totale. Il ne reste que ce que l'on sait avant de mesurer : taille, usage, âge, emplacement, usage mixte, et le simple fait que le bâtiment utilise ou non du gaz ou de la vapeur.
- Nouvelles variables : âge du bâtiment, surface par étage, part du parking, part de l'usage principal et du deuxième usage, indicateur d'usage mixte. J'ai ensuite retiré les colonnes qui en répétaient d'autres, comme l'année de construction (la même information que l'âge) et la surface totale (corrélation de 0,98 avec la surface du bâtiment).
- Un seul pipeline scikit-learn fait la préparation : imputation par la médiane (0 pour un deuxième ou troisième usage absent), mise à l'échelle standard, encodage one-hot limité à 30 catégories par colonne. Comme il est dans le pipeline, chaque tour de validation croisée n'ajuste la préparation que sur ses propres plis d'entraînement.
- Recherches d'hyperparamètres en validation croisée à 5 plis : 576 combinaisons pour la forêt aléatoire, 28 pour Ridge, notées sur le RMSE ou le MAE.

La démo :

- Le dépôt d'origine ne sauvegardait aucun modèle. Je l'ai donc reconstruit avec un script qui rejoue le notebook étape par étape. Il retrouve le même nombre de lignes à chaque étape, le même découpage et les mêmes 149 colonnes, et tombe à 0,0014 % de l'erreur du notebook. Ce petit écart vient du solveur itératif.
- Les coefficients, les valeurs de mise à l'échelle et les encodages des catégories sont exportés en JSON. Une fonction JavaScript sans dépendance calcule la prédiction. Un test la compare à scikit-learn sur les 295 bâtiments de test et 4 cas limites (valeurs manquantes, catégories inconnues ou rares) : l'écart relatif maximal est de 2e-13.
- Unités : kBtu convertis en MWh (1 kWh = 3 412 Btu, Agence américaine d'information sur l'énergie, EIA). Un foyer américain moyen consomme 76,8 millions de Btu par an, soit environ 22,5 MWh (EIA, enquête résidentielle 2020).
- Carte : MapLibre GL avec les tuiles OpenFreeMap, gratuites et sans clé. Sur téléphone, un doigt fait défiler la page et deux doigts déplacent la carte.

## Pour aller plus loin

- Choisir le modèle sur la validation croisée et garder le jeu de test pour une seule vérification finale. En validation croisée, la forêt aléatoire réglée avait l'erreur la plus basse (6,71 millions de kBtu contre 7,38 millions pour Ridge) ; Ridge a été retenu parce qu'il faisait mieux sur le test, ce qui veut dire que le test a servi à choisir le modèle.
- Prédire la consommation par mètre carré plutôt que le total, puis multiplier par la surface. La taille serait prise en compte d'office, et le modèle pourrait se concentrer sur ce qui distingue des bâtiments de même taille. Je l'essaierais avec du gradient boosting (XGBoost), que j'avais cité comme piste à la fin du projet.
- Mesurer ce à quoi la ville utiliserait le modèle. Si le but est de choisir les bâtiments à auditer en premier, le bon score est le nombre de gros consommateurs que le modèle retrouve, pas le R² seul.
- Nettoyer les catégories. Les données brutes écrivent certains quartiers de deux façons (« BALLARD » et « Ballard »), et le modèle les traite comme deux lieux différents. Le type « Other » regroupe 234 bâtiments très différents.
