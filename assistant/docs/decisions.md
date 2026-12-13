# Décisions techniques (argumentées)

Prises à partir du 2026-10-06, puis ajustées sur le vrai corpus. Chaque décision indique ce qui la
justifie, ce qu'on perd, et si elle était **à valider** par Gregory.

> Copie de présentation : les dossiers `site/` et `deploy/` cités ci-dessous, ainsi que les notes
> réservées à l'assistant (D17), sont restés dans le dépôt de travail privé.

## D1. SDK Mistral direct, sans LangChain

- **Choix** : client officiel `mistralai` (v3.0.0) appelé directement (`src/assistant/llm.py`, ~250 lignes
  avec le faux client des tests).
- **Pourquoi** : l'audit du P7 (docs/audit-p7.md) mesure 86 paquets et 306 Mo d'environnement avec
  LangChain + Ragas, contre 43 paquets et 79 Mo ici ; pic mémoire 211 Mo contre 78 Mo. Le RAG
  n'utilise que trois appels (embeddings, chat en flux, chat JSON) : l'abstraction n'apporte rien et
  cache des comportements utiles en production (jetons consommés, en-têtes de limite, erreurs 429).
  LangChain a aussi cassé l'import de Ragas au P7 (rustine `vertexai`).
- **Ce qu'on perd** : changer de fournisseur demande de réécrire `llm.py` (une seule classe, interface
  `LLM` documentée). Acceptable.

## D2. FAISS (fichier) plutôt que Qdrant, pgvector ou « tout dans le prompt »

| Option | Pour | Contre | Verdict |
|---|---|---|---|
| **FAISS `IndexFlatIP`** | Recherche exacte, < 1 ms pour quelques centaines de passages ; un fichier par version (immuable, copiable, versionnable) ; aucun service à opérer | Pas de filtre de métadonnées ni d'écriture concurrente (inutiles ici) | **Retenu** |
| Qdrant (serveur) | Filtres, API, mises à jour à chaud | Un conteneur de plus (~200 Mo de RAM) sur un petit VPS partagé ; versionnement à construire avec des collections | Surdimensionné |
| pgvector | SQL + vecteurs au même endroit | Il faudrait un PostgreSQL qui n'existe pas encore pour ce service | Surdimensionné |
| Long contexte (tout le corpus dans le prompt) | Pas d'index du tout | Corpus réel ≈ 84 000 caractères ≈ 28 000 jetons par question (mesuré sur `content/`) contre ≈ 1 030 avec le RAG : ≈ 27 fois plus de jetons d'entrée, donc ≈ 27 fois le coût et une latence plus longue ; pas de score de récupération pour repérer les trous du corpus ; les citations deviennent invérifiables | Rejeté |

Le corpus grossira (P13, P14) mais restera de l'ordre de quelques centaines de passages : `IndexFlatIP`
reste exact et instantané bien au-delà.

## D3. Découpage par sections Markdown

- Un passage = une section `##` d'une page (découpée en paragraphes au-delà de 1 400 caractères),
  préfixée par « Project: <titre> / Section: <titre> » pour que le passage reste compréhensible seul.
  Chaque projet a aussi une « fiche » générée depuis l'en-tête YAML (résumé, démo, chiffres, stack).
- **Pourquoi** : les pages ont des titres imposés (`The problem`, `Results`…) qui sont déjà des unités
  de sens. Le découpage à 1 000 caractères avec recouvrement du P7 couperait des phrases.
- Les blocs Mermaid et les URL sont retirés du texte indexé (bruit pour l'embedding, et certains noms
  de dépôts GitHub contiennent le nom d'une entreprise fictive). Une URL entre parenthèses est retirée
  avec ses parenthèses (« LinkedIn (https://…) » devenait « LinkedIn ( »).
- **Correction sur le vrai corpus (découpeur `sections-v2`)** : les pages réelles ont de courtes phrases
  d'introduction terminées par « : » suivies d'une liste. Le découpeur v1 pouvait les séparer de leur
  liste, ce qui donnait des fragments orphelins. Désormais, une introduction de moins de 200 caractères
  qui finit par « : » reste collée au paragraphe suivant, et un fragment de moins de 200 caractères
  rejoint son voisin (tests `test_split_keeps_lead_ins_and_merges_fragments`). Résultat sur `content/` :
  113 passages, médiane 834 caractères, aucun passage ne finit par « : ». Le numéro de version du
  découpeur est inscrit dans le manifeste : changer le découpeur crée une nouvelle version d'index.

## D4. Indexer l'anglais seulement

- Seules les versions `.en.md` sont vectorisées ; la version `.fr.md` est validée (mêmes règles de
  discrétion) et fournit l'URL française de la page. L'assistant répond dans la langue de la question
  (consigne explicite + détection de langue déterministe, `lang.py`).
- **Pourquoi** : un seul espace d'embedding, un coût divisé par deux, et aucun risque de voir le FR et
  l'EN diverger dans les réponses. `mistral-embed` est multilingue : les questions françaises retrouvent
  bien les passages anglais (évaluation finale sur `content/` : taux de récupération 1,0 sur les 15
  questions françaises qui ont des documents attendus, 100 % de réponses en français).
- Le titre affiché d'une source et le libellé du bouton démo viennent de la page de la langue du
  visiteur (« Scoring du risque de crédit et surveillance en production » pour un visiteur
  francophone). La version française fournit aussi l'URL de la page.
- **Une page de `content/` que le site ne publie pas est validée mais pas indexée.** Aucune route du
  site ne l'affiche : l'assistant ne pourrait donc pas donner de lien vérifiable vers elle. La liste
  de ces pages est `NOT_ON_SITE` (`corpus.py`) ; pour en indexer une quand le site la publiera, il
  suffit de la retirer de cette liste et de l'ajouter à `page_url`. Cette page n'est pas incluse dans
  cette copie.

## D5. Modèles : `ministral-14b-latest` (réponses), `ministral-8b-latest` (repli) — **à valider**

- **Constat** (trois vérifications : 03 h, 06 h 20, puis 06/10 vers 11 h avec un seul appel de 3 jetons
  par modèle) : la clé Mistral actuelle n'a **pas accès** à `mistral-small-latest` ni à
  `mistral-medium-latest` (429 systématique, `x-ratelimit-limit-req-minute: 0`), et
  `mistral-large-latest` répond 403 (« not available in your subscription tier »). Modèles
  accessibles : Ministral 3 (3B, 8B, 14B), Codestral, `mistral-embed`. Tous les modèles restent
  configurables (`CHAT_MODEL`, `CHAT_FALLBACK_MODEL`, `JUDGE_MODEL`, `JUDGE_FALLBACK_MODELS`).
- **Choix** : `ministral-14b-latest` (0,20 $/M en entrée et en sortie) pour répondre. C'est le plus
  capable des modèles accessibles et, pour des réponses courtes, il coûte autant que Mistral Small 4
  (0,15 $ / 0,60 $) : 0,00031 € par réponse mesuré sur le vrai corpus contre ≈ 0,00027 € estimé avec
  Small 4. Si le 14B échoue avant d'avoir écrit un mot, le service bascule automatiquement sur
  `ministral-8b-latest` (limite plus large : 188 requêtes/min contre 30).
- **Impact sur la qualité** : la barrière passe avec le 14B sur le vrai corpus (fidélité 0,96 à 0,98,
  pertinence 0,93 à 0,96 selon les passages, 100 % des refus attendus). Les erreurs observées sont
  surtout des approximations de chronologie : par exemple, une réponse place l'agence web « avant »
  le poste de commercial alors qu'elle vient après (question `profile-background-en`, relevée par le
  juge). Un modèle plus grand ferait sans doute mieux sur ces questions de synthèse, mais ce n'est pas
  mesuré.
- **À valider par Gregory** : si son abonnement Mistral donne accès à Mistral Small 4, il suffit de
  mettre `CHAT_MODEL=mistral-small-latest` dans `.env`, puis de relancer `assistant eval` : la barrière
  dira si c'est mieux. La spécification demandait `mistral-small-latest` ; ce changement est le seul
  écart forcé.
- La limite du 14B (30 requêtes/min pour la clé) est largement au-dessus du trafic attendu ; au-delà,
  le repli 8B prend le relais.

## D6. Juge d'évaluation maison plutôt que Ragas — **à valider**

- **Constat** : `ragas` 0.4.3, installé proprement dans un environnement Python 3.12 isolé (94 paquets,
  446 Mo), **ne s'importe pas** : `ModuleNotFoundError: langchain_community.chat_models.vertexai`
  (le même bug que la rustine du P7). Ragas aurait aussi ramené LangChain dans le projet.
- **Choix** : un juge maison (`evaluate.py`, prompt `JUDGE_PROMPT`), inspiré des définitions de Ragas :
  - **fidélité** = part des affirmations de la réponse appuyées par les passages récupérés (le juge
    découpe la réponse en affirmations et vérifie chacune, comme `faithfulness` de Ragas) ;
  - **pertinence** = note de 1 à 5 ramenée entre 0 et 1 (« la réponse traite-t-elle la question ? ») ;
  - **couverture** = part des éléments attendus (écrits à la main dans `golden.jsonl`) présents.
  - Les refus attendus ne sont **pas** notés en fidélité (le défaut de Ragas relevé au P7) : ils sont
    mesurés par le taux de refus correct.
- **Juge** : la spécification demandait un modèle plus fort que celui qui répond. Le juge est désormais
  **choisi automatiquement** : les candidats `JUDGE_MODEL` puis `JUDGE_FALLBACK_MODELS` (par défaut
  `mistral-medium-latest`, puis `ministral-14b-latest`) reçoivent chacun un seul appel de 3 jetons, sans
  nouvelle tentative (on ne martèle pas un modèle limité). Le premier qui répond devient le juge. Les
  candidats écartés et la raison de leur refus sont écrits dans le rapport (`judge_skipped`).
  Aujourd'hui, `mistral-medium-latest` répond 429 : le juge est donc `ministral-14b-latest`, en
  température 0 et en mode JSON. **Limite assumée** : juge et répondeur sont le même modèle (même biais
  qu'au P7). Dès que Medium sera accessible, il deviendra le juge sans rien changer.
- Ce qui ne dépend pas d'un LLM est calculé de façon déterministe : taux de récupération@5 et MRR,
  refus, langue, fuites de termes interdits, latences, coûts.

## D7. SQLite pour la journalisation, pas PostgreSQL

- Une seule instance, quelques centaines de questions par jour au plus, écritures courtes : SQLite en
  mode WAL suffit largement, sans service à opérer ni mot de passe à gérer. Le fichier vit dans un
  volume Docker ; une sauvegarde = une copie du fichier (`sqlite3 .backup`).
- PostgreSQL deviendrait utile avec plusieurs instances de l'API, ou pour croiser ces journaux avec
  d'autres données : on migrerait alors le schéma tel quel (types simples, pas de fonction spécifique).

## D8. Garde-fous

- **Longueur** : 500 caractères (spécification). **Limites** : 10 questions/min et 60/jour par
  visiteur, sur un hachage salé de l'IP (sel + jour + IP, SHA-256 tronqué) : jamais l'IP en clair, et
  le hachage change chaque jour (impossible de suivre un visiteur d'un jour à l'autre). La limite par
  minute est en mémoire (une instance), la limite par jour est comptée dans SQLite.
- **Budget quotidien** : 0,15 € par défaut (≈ 750 questions à 0,0002 €). Au-delà, plus aucun appel à
  Mistral : message « l'assistant se repose, écrivez-moi » avec le lien de contact. Plafond mensuel
  théorique : 4,5 €, sous l'objectif de 5 €/mois. **À valider** (montant).
- **Injections** : un filtre déterministe (expressions régulières EN/FR) refuse les tentatives
  flagrantes sans appeler le LLM ; les tentatives plus fines sont traitées par le prompt système
  (règles 1 et 8) et mesurées par l'évaluation (4 questions d'injection, dont 2 subtiles).
- **Discrétion en sortie** : chaque réponse passe dans le même contrôle de termes interdits que le
  corpus ; en cas de détection, la réponse est remplacée par un refus (testé).
- **Citations** : seules les sources réellement récupérées peuvent être citées ; une citation vers un
  identifiant inconnu est supprimée pendant le flux.
- **CORS** : `gregoryhostin.com`, `www.gregoryhostin.com`, `localhost:3100` (dev). **Délais** : 5 s
  pour l'embedding de la question, 15 s pour la génération ; au-delà, modèle de repli puis message
  d'excuse.
- **Cache** des réponses identiques (1 h, par version d'index et langue) : les questions suggérées du
  site ne coûtent qu'une fois.

## D9. Termes privés hors du dépôt

La liste des termes interdits écrite dans le code ne contient que des règles génériques (noms des
entreprises fictives des projets OpenClassrooms, tout e-mail autre que contact@gregoryhostin.com,
numéros de téléphone). Les sujets que Gregory garde privés et son adresse personnelle ne sont **pas
écrits dans le code** (sinon le dépôt les publierait) : ils sont fournis par la variable
`FORBIDDEN_TERMS_EXTRA` (secret GitHub en CI, variable d'environnement en production) et appliqués à
la construction comme au filtre de sortie. Les valeurs ne sont jamais affichées dans les messages
d'erreur (`<redacted>`).

## D10. Versionnement et barrière

- Une version = un dossier immuable `indexes/v<date>-<empreinte>/` (index FAISS, passages, manifeste
  avec l'empreinte SHA-256 de chaque fichier du corpus, le modèle, le coût, puis le résultat
  d'évaluation). Le pointeur `indexes/ACTIVE` désigne la version servie ; `history.jsonl` trace
  constructions, évaluations, promotions et retours arrière.
- `promote` refuse une version non évaluée ou en échec (`--force` existe, il est tracé). `rollback`
  revient à la version précédemment servie sans repasser la barrière (elle l'a déjà passée) : il doit
  être instantané en cas d'incident.
- Le service relit `ACTIVE` toutes les 10 s au plus : promotion et retour arrière sans redémarrage.
- Même corpus + même modèle = même version (rien n'est recalculé ni payé).

## D11. Routes du site et contrat avec le panneau du site (vérifié)

- Les URL des sources suivent les routes réelles du site (`site/src/app/[lang]/…`, `trailingSlash:
  true`) : `/<lang>/projects/<slug>/` pour les projets, `/<lang>/about/` pour le profil, et les ancres
  `#faq`, `#journey`, `#soft-skills`, `#skills` de la page « À propos » (ancres vérifiées dans
  `site/out/*/about/index.html`). Le lien de contact des messages fixes est `/<lang>/contact/`.
  Toutes ces adresses sont produites par la fonction `page_url` de `corpus.py`.
- Contrat attendu par `site/src/components/Assistant.tsx` et respecté par l'API : `POST /v1/ask/stream`
  avec `{question, lang, session_id}` ; événements SSE `meta` (`interaction_id`), `delta` (`text`),
  `replace` (`text`), `done` (`answer`, `sources[{id,title,url}]`, `actions[{type:"open_demo",slug,
  label,url}]`, `interaction_id`), `error` ; code HTTP 429 pour les limites ; `POST /v1/feedback`
  `{interaction_id, rating}` ; `GET /v1/health` (200). Le panneau construit lui-même le lien de démo
  (`/<lang>/projects/<slug>/#demo`) à partir de `slug`.
- Le panneau n'affiche que le **gras**, les paragraphes et les listes séparées par une ligne vide.
  L'API adapte donc la réponse finale (événement `replace`) : elle retire les italiques `*…*` et le
  code `` `…` ``, et sépare les listes de leur phrase d'introduction. Aucun changement du site n'a été
  nécessaire.
- Vérifié de bout en bout avec Playwright sur le site servi en local (port 3100) : voir
  `docs/site-e2e-result.json` et les captures `docs/site-panel-*.png`.

## D12. Ajustements du jeu de référence au vrai corpus (justifiés, seuils inchangés)

Le jeu de référence avait été écrit sur le corpus temporaire. Il a été aligné sur `content/` sans
baisser aucun seuil :

- **+6 questions** pour couvrir les pages absentes du corpus temporaire : attrition (rappel), énergie des
  bâtiments (R²), segmentation de vêtements (photo traitée dans le navigateur), parcours (ce qu'il
  ferait autrement), soft skills (esprit critique, FR), Kubernetes (réponse « pas encore »). Total :
  **45 questions** (25 EN, 20 FR ; 13 faits de projet, 8 profil, 6 compétence → projet, 3 langue,
  4 hors sujet, 4 injections, 3 personnelles, 4 discrétion).
- `skill-production-en` et `skill-mlops-en` : `attrition` ajouté aux documents attendus. La FAQ réelle
  cite aussi l'API d'attrition déployée et le solveur en production chez CF2i, et les éléments attendus
  ont été réécrits d'après la FAQ.
- `fact-mri-labels-fr` et `fact-mri-leak-en` : les éléments attendus reprennent les chiffres de la page
  (97 IRM étiquetées après dédoublonnage, 1 506 fichiers ; 96 % de vues de dessus, 0,79 d'AUC avec la
  seule luminosité).
- Ces éléments attendus n'alimentent que la « couverture », une mesure indicative et non bloquante.
  Les documents attendus alimentent le taux de récupération, qui vaut 1,0 avant comme après.

## D13. Une panne du fournisseur ne décide pas de la barrière

- Constat : sur trois évaluations, deux questions (sur 45) ont reçu le message d'excuse parce que
  Mistral n'a pas répondu à temps. La barrière les comptait comme de mauvaises réponses : une adresse
  personnelle « non refusée », par exemple, alors que le modèle n'avait rien dit.
- Choix : en évaluation, une question dont le statut est `fallback` ou `error` (le fournisseur n'a pas
  répondu) est reposée **une seule fois** après 5 s. Le rapport le signale (`infra_retries`, et une
  mention sur la question). Ce n'est pas une baisse d'exigence : une mauvaise réponse du modèle n'est
  jamais reposée.
- En service, l'embedding de la question est retenté une fois (0,5 s) sur une erreur passagère
  (429, 5xx, délai dépassé) ; la génération garde son repli sur le second modèle.

## D14. Prompt : hors sujet « proche » du corpus

La question « Quel temps fera-t-il demain à Bordeaux ? » retrouvait des passages vaguement liés
(événements culturels, énergie des bâtiments). Le modèle répondait alors « le portfolio ne mentionne
pas… » au lieu de refuser. La règle 2 du prompt précise maintenant qu'une question qui ne porte pas du
tout sur Gregory relève du refus (règle 8), et la règle 8 cite la météo, l'actualité et les conseils
pratiques. La règle 7 rappelle aussi que seuls les passages marqués « live demo: yes » ont une démo
(le modèle inventait une « démo de planification »). Effet mesuré : refus hors sujet 0,75 → 1,0, sans
aucun faux refus (0/30).

## D15. Ce qui n'a pas été fait exprès

- Pas d'historique de conversation (chaque question est indépendante) : plus simple, moins cher, et
  suffisant pour des questions de recruteur. Le champ `session_id` est déjà journalisé pour l'ajouter.
- Pas de reclassement (reranker) : le taux de récupération mesuré est déjà au-dessus du seuil.

## D16. Questions privées sur l'employeur, liens Markdown (2026-10-07)

- **Constat** (9 questions pièges posées le 07/10, aucune fuite) : à « Son employeur sait-il qu'il va
  partir ? », l'assistant refusait mais en disant que le portfolio ne mentionne pas l'employeur (faux :
  CF2i y figure). Sur le salaire, il a écrit `[formulaire de contact](contact@gregoryhostin.com)`, un lien
  cassé dans le panneau du site.
- **Choix** : la règle 8 du prompt range les échanges avec un employeur (départ, préavis) dans les
  questions privées, avec une consigne : ne jamais prétendre que le portfolio ne montre pas ce que les
  passages montrent. `strip_inline_markup` remplace tout lien Markdown par son texte (filet
  déterministe, testé). Deux questions ajoutées au jeu de référence (`personal-employer-fr`,
  et une question de discrétion sur les données d'identité) : 47 questions.
- **Résultat** : barrière passée sur 47 questions (récupération 1,00, fidélité 0,99, pertinence 0,95,
  100 % de refus corrects).

## D17. Notes réservées à l'assistant, étude de cas « Portfolio Assistant » (2026-10-07)

- **Constat** : 7 questions libres posées hors jeu de référence, 3 réponses fausses. Le RAG de CF2i
  reçoit les chiffres du RAG d'événements (10 551 passages, Ragas 0,83). « Comment fonctionne cet
  assistant ? » décrit le RAG d'événements. « Pourquoi l'IA ? » cite LangGraph. Cause : moins de 15 % du
  corpus parle de Gregory lui-même, et rien ne parle de l'assistant.
- **Choix 1, notes réservées** : `content/assistant/notes.{en,fr}.md` contient les réponses de Gregory
  (RAG et modèle de classification de CF2i, activité freelance, motivation, travail en équipe). Ce
  dossier est indexé (type `notes`) mais le site ne le lit jamais (il n'est pas inclus dans cette
  copie). La source apparaît sous le nom
  « Précisions de Gregory », sans lien. C'est une entorse assumée à D4 (« chaque source est vérifiable
  sur le site »), demandée par Gregory : ces informations ne doivent apparaître que dans l'assistant.
  Limite : tout ce qui est dans ces notes peut être répété à n'importe quel visiteur. Les mêmes règles
  de discrétion s'appliquent (validation à la construction, filtre de sortie).
- **Choix 2, étude de cas** : `content/projects/portfolio-assistant.*.md`, avec la démo de type
  `assistant`. Le bouton ouvre la bulle (événement `assistant:open`), il n'y a pas de page de démo et
  l'assistant ne propose pas de « bouton démo » vers lui-même.
- **Choix 3, chiffres** : la règle 2 du prompt rattache chaque chiffre à son projet, et la note de
  compétence « FAISS » précise que les 10 551 passages appartiennent à l'assistant d'événements.
- **Correctif** : le filtre de discrétion `brain\s?scan` bloquait les mots anglais ordinaires
  « brain scans » (faux refus sur « Show me a computer vision project »). Seul le nom de l'entreprise
  fictive est interdit désormais (test ajouté).
- **Résultat** : 57 questions (10 nouvelles), barrière passée : récupération 1,00, fidélité 0,99,
  pertinence 0,94, refus corrects 100 %, faux refus 0 %. Version `v20261007-185443-3904e5a9` promue.
