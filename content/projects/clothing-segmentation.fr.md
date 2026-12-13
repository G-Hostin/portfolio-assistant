---
slug: clothing-segmentation
lang: fr
title: Segmentation de vêtements
short_title: "Segmentation de vêtements"
domain: computer-vision
order: 7
status: done
context: Une enseigne de mode
one_liner: "Le modèle reconnaît chaque vêtement sur une photo, au pixel près. Dans la démo, il tourne dans votre navigateur : votre photo ne quitte pas votre appareil."
summary: "Un modèle de segmentation déjà entraîné, appelé via l'API hébergée de Hugging Face et noté sur 50 photos annotées à la main. Pour la démo, je l'ai comparé à un modèle plus petit sur les mêmes photos : le petit obtient un meilleur score (0,765 contre 0,567), pèse 28,8 Mo et traite une photo en une seconde environ dans le navigateur."
demo:
  kind: browser
  cta: "Segmenter une photo"
  what_you_see:
    - "Des photos d'exemple pour commencer, ou la vôtre : à déposer, à prendre avec votre téléphone ou avec la webcam"
    - "Chaque vêtement coloré selon son type (haut, pantalon, robe, chaussures, sac…), avec une légende en français ou en anglais et un curseur de transparence"
    - "Le modèle qui tourne sur votre appareil, avec sa taille de téléchargement et le temps de calcul de chaque photo"
metrics:
  - value: "0,765"
    label: "Recouvrement avec les contours tracés à la main (mIoU), 50 photos de test"
    plain: "Pour chaque vêtement d'une photo, on compare la zone coloriée par le modèle et la zone tracée par une personne : les pixels communs divisés par tous les pixels couverts par l'une ou l'autre. 1 serait un accord parfait. Le modèle du projet d'origine obtenait 0,567 sur les mêmes photos, surtout parce qu'il confondait gauche et droite (chaussures, jambes, bras)."
    source: "demos/clothing-segmentation/pipeline/results/miou.json (b2_xenova_q8) ; sources/mode-trends-segmentation/notebooks/01_segformer_serverless_modetrends.ipynb (cellule 27, mIoU moyen 0,567) ; docs/nuit/demos-vision.md"
  - value: "28,8 Mo"
    label: "Taille du modèle, téléchargé une seule fois"
    plain: "Le navigateur télécharge le modèle au premier lancement et le garde en cache. La photo est traitée sur votre appareil et n'est jamais envoyée à un serveur."
    source: "demos/clothing-segmentation/public/model.json (model.bytes = 28 837 959) ; demos/clothing-segmentation/public/README.md"
  - value: "0,95 s"
    label: "Par photo, dans le navigateur"
    plain: "Temps médian par photo sur un Mac Apple Silicon, dans Chromium, avec 4 fils de calcul. Avec la carte graphique (WebGPU) et une version du modèle de 55,5 Mo, on descend à 0,17 s. Pas encore mesuré sur un vrai téléphone."
    source: "demos/clothing-segmentation/pipeline/results/browser_bench.json (b2 q8 wasm isolated : médiane 953 ms ; b2 fp16 webgpu : médiane 172 ms) ; docs/nuit/demos-vision.md"
stack: [Python, Hugging Face Inference API, SegFormer, requests, Pillow, NumPy, scikit-learn, Matplotlib, ONNX, Transformers.js, ONNX Runtime Web, WebGPU, uv]
skills: [computer-vision, huggingface-hub, python, uv]
links:
  github: https://github.com/G-Hostin/mode-trends-segmentation
  notebooks:
    - https://github.com/G-Hostin/mode-trends-segmentation/blob/main/notebooks/01_segformer_serverless_modetrends.ipynb
updated: 2026-10-06
---

## Le problème

Étude de cas : une enseigne de mode veut suivre ce que les gens portent sur les photos publiées en ligne : quelles pièces reviennent, dans quelles proportions, et comment cela évolue d'une saison à l'autre. Personne ne peut annoter des milliers de photos à la main. La première brique est un modèle qui indique, pour chaque pixel d'une photo, ce qu'il montre : haut, pantalon, robe, chaussures, sac, mais aussi cheveux, peau et arrière-plan. C'est ce qu'on appelle la segmentation sémantique.

La mission était un test de faisabilité, sans entraînement. Prendre un modèle déjà spécialisé dans les vêtements et publié sur Hugging Face (SegFormer-B3), l'appeler via l'API hébergée de Hugging Face, vérifier sa qualité sur 50 photos annotées à la main, et estimer ce que demanderait le traitement de 500 000 images par mois.

## Ce que fait la démo

Choisissez une photo d'exemple, déposez la vôtre, prenez-en une avec votre téléphone ou utilisez la webcam. Chaque vêtement est coloré selon son type, avec une légende en français ou en anglais et un curseur pour rendre le masque plus ou moins transparent. La peau, le visage et les cheveux restent masqués, sauf si vous les demandez.

Le modèle tourne dans votre navigateur. Il se télécharge une fois (28,8 Mo), puis chaque photo prend environ une seconde sur le Mac où je l'ai testé, et rien n'est envoyé. Les exemples s'affichent tout de suite, car leurs masques ont été calculés à l'avance avec le même modèle ; un bouton relance le modèle en direct sur votre appareil.

Les exemples sont des photos du domaine public (CC0). Les 50 photos de test du projet d'origine ne sont pas publiées ici, pour des raisons de droit à l'image.

Le modèle de la démo n'est pas celui du projet. Les résultats ci-dessous expliquent ce changement.

## Résultats

Le projet d'origine, via l'API hébergée :

- les 50 photos traitées, sans aucun échec, en 3,18 s par photo en moyenne. Ce temps comprend le réseau et les pauses que j'avais ajoutées entre les appels pour respecter les limites de l'API ;
- mIoU de 0,567 (médiane 0,551, pire photo 0,364, meilleure 0,787).

Le mIoU est le score de référence en segmentation. Pour chaque type de vêtement présent dans l'annotation faite à la main, on divise les pixels où le modèle et l'annotateur sont d'accord par tous les pixels marqués par l'un ou l'autre. On fait la moyenne sur les vêtements de la photo (arrière-plan exclu), puis sur les 50 photos.

Pour préparer la démo, j'ai comparé ce modèle à un plus petit de la même famille : SegFormer-B2, spécialisé dans les mêmes 18 classes sur un jeu de données de silhouettes humaines (ATR), et déjà converti pour le navigateur. Mêmes 50 photos, même mesure :

- modèle du projet (B3), converti pour le navigateur : 49,6 Mo, mIoU 0,568, 1,26 s par photo ;
- modèle plus petit (B2) : 28,8 Mo, mIoU 0,765, 0,95 s par photo.

En pleine précision, la B3 convertie obtient 0,567, exactement le chiffre du notebook : la conversion et la mesure sont donc fidèles.

L'écart vient d'un seul défaut, déjà repéré à l'œil dans ma présentation du projet : la B3 confond la gauche et la droite. Sur l'ensemble des 50 photos, elle obtient un IoU de 0,31 sur la chaussure gauche, contre 0,57 pour la B2, et 0,25 contre 0,84 sur la jambe droite. Si l'on fusionne gauche et droite en une seule classe, les deux modèles sont à égalité à 0,80 (écart de -0,0005, intervalle à 95 % de -0,010 à +0,009). Le modèle du projet reconnaissait donc les vêtements à peu près aussi bien ; la mesure le pénalisait pour s'être trompé de côté. Pour la démo, le petit modèle reste le meilleur choix : même qualité là où ça compte, 42 % plus léger, plus rapide, et déjà publié au format ONNX, que les navigateurs savent exécuter.

Limites :

- 50 photos suffisent pour comparer deux modèles sur les mêmes images (la B2 fait mieux sur les 50), pas pour valider un modèle pour la production.
- Les petits objets sont les plus difficiles : 0,49 pour les ceintures, de 0,57 à 0,60 pour les chaussures.
- Le modèle connaît 18 classes fixes. Un manteau, une chemise et un t-shirt sont tous des « hauts », ce qui limite ce qu'une analyse de tendances peut dire sans un modèle plus fin.
- Les temps ont été mesurés sur un seul Mac, dans Chromium. Il reste à chronométrer la démo sur de vrais téléphones.

## Comment c'est construit

```mermaid
flowchart LR
    subgraph Projet["Projet d'origine : API hébergée"]
        A["Photo de test"] --> B["Réduite à 1 024 px max, JPEG"] --> C["API Hugging Face<br/>SegFormer-B3"]
        C -->|"un masque par classe, en base64"| D["Carte des classes fusionnée"] --> E["mIoU contre les masques tracés à la main"]
    end
    subgraph Demo["Démo : dans le navigateur"]
        F["Votre photo"] --> G["Web Worker"] --> H["Transformers.js<br/>ONNX Runtime Web"] --> I["SegFormer-B2, int8<br/>28,8 Mo"] --> J["Masque coloré sur la photo"]
    end
```

Le notebook du projet :

- L'API renvoie un masque par classe, encodé en base64. Le notebook les décode, les remet à la taille de la photo (au plus proche voisin, pour que les classes ne se mélangent pas) et les fusionne en une seule carte d'identifiants de classes.
- Avant l'envoi, chaque photo est réduite à 1 024 px sur son plus grand côté et réencodée en JPEG : moins de données à envoyer, moins d'expirations.
- L'API hébergée est partagée : un appel peut échouer quand elle est chargée ou pendant le chargement du modèle. Le notebook relance l'appel sur les erreurs 429, 503 et 504 et sur les erreurs réseau, en attendant 1, 2, puis 4 s et ainsi de suite entre les essais, et n'envoie jamais plus de 30 appels par minute.
- Le jeton d'accès est lu dans un fichier `.env` qui reste hors de Git.

La démo :

- Transformers.js exécute le modèle dans un Web Worker : la page reste fluide pendant le calcul.
- Le modèle est servi par le CDN de Hugging Face, à une révision figée, et le navigateur le garde en cache.
- Utiliser 4 fils de calcul demande deux en-têtes de sécurité sur la page (isolation entre origines). Le calcul va alors 2,6 fois plus vite qu'avec un seul fil.
- La version int8 stocke les poids sur 8 bits. Elle donne la même classe que le modèle complet sur 99,5 % des pixels, pour environ un quart de la taille.
- Les masques calculés dans le navigateur sont identiques à ceux de Python sur 99,7 à 99,9 % des pixels.
- Le script d'évaluation lit les 50 photos de test en mémoire et n'écrit sur le disque que des chiffres globaux.

## Pour aller plus loin

- Comparer quelques modèles avant d'en retenir un. Le projet n'en testait qu'un ; la comparaison faite pour cette démo en a trouvé un plus petit, au moins aussi bon sur les mêmes photos.
- Choisir la mesure en pensant à la question métier. Pour une analyse de tendances, distinguer la chaussure gauche de la droite n'a aucune importance, et fusionner ces classes donne une image plus juste de la qualité (0,80 au lieu de 0,57).
- Estimer le coût à partir d'un débit mesuré sur la machine cible. Mon estimation multipliait un temps moyen par image, mesuré de bout en bout à travers l'API partagée, par un prix horaire. La démo montre une autre voie : quand le modèle est assez léger, c'est l'appareil du visiteur qui calcule, et il n'y a plus de serveur d'inférence à payer.
- Construire le jeu de test que prévoyait mon plan de validation : plus de photos, plus variées (poses, éclairages, styles, types de vêtements), avec des scores par classe et un seuil d'acceptation fixé avant les tests.
