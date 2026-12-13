# Runbook (exploitation)

Commandes depuis `assistant/` en local (`uv run assistant …`), ou dans le conteneur sur le serveur
(`docker compose exec assistant assistant …`).

## 0. Première mise en place sur le serveur

La procédure complète (site, API, reverse proxy, DNS, sauvegardes, alertes) et le workflow de
déploiement continu `assistant-cd` sont dans le dépôt de travail privé. En résumé :

1. DNS : `api.gregoryhostin.com` pointe vers le serveur. Le reverse proxy (Caddy) sert
   `/assistant/*` vers le conteneur sur le port 8100, sans mise en mémoire tampon (flux SSE) :
   ```
   api.gregoryhostin.com {
       handle_path /assistant/* {
           reverse_proxy 127.0.0.1:8100 {
               flush_interval -1     # SSE : ne pas bufferiser le flux
           }
       }
   }
   ```
2. Secrets GitHub du workflow de déploiement : la clé API Mistral, un accès SSH dédié au déploiement
   et `FORBIDDEN_TERMS_EXTRA` (termes privés, D9). Environnement `production` avec approbation.
3. Sur le serveur : créer les dossiers `indexes/` et `data/` (propriétaire `10001:10001`, l'utilisateur
   du conteneur), copier `docker-compose.yml`, créer `.env` à partir de `.env.example`
   (`MISTRAL_API_KEY`, `ADMIN_TOKEN`, `IP_HASH_SALT` longs et aléatoires), puis `docker compose up -d`.
   Sans index promu, `/v1/health` répond 503 (« degraded ») et `/v1/ask` renvoie un message
   d'excuse : c'est normal jusqu'au premier déploiement.
4. Lancer le workflow de déploiement à la main : il construit l'index, l'évalue, construit l'image,
   déploie et fait le test de fumée.

## 1. Déployer une nouvelle version du corpus (cas normal)

Automatique : un commit sur `content/` déclenche `assistant-cd` → validation → `build` (seuls les
passages modifiés sont payés) → `eval` (barrière) → envoi du dossier de version sur le serveur →
`promote` → test de fumée (`/v1/health` doit annoncer la nouvelle version, `/v1/ask` doit répondre
avec des sources). Si le test de fumée échoue : `rollback` automatique.

À la main (local) :
```bash
uv run assistant validate                 # corpus ../content
uv run assistant build --note "ajout P13"  # affiche la version créée
uv run assistant eval latest               # rapport dans indexes/<v>/eval/ et eval/reports/
uv run assistant promote latest            # refusé si la barrière a échoué
uv run assistant versions                  # * = version servie
```
Le service relit le pointeur `ACTIVE` toutes les 10 secondes au plus : pas de redémarrage.

## 2. Revenir en arrière

```bash
uv run assistant rollback                  # revient à la version servie juste avant
uv run assistant rollback --to v2026...    # ou à une version précise
```
Pas de barrière au retour arrière (la version a déjà été servie). Testé le 2026-10-06 en local :
`promote` (dev-corpus → content) puis `rollback` (retour à `v20261006-003741-2b230e83`) puis `promote`
de nouveau, chaque étape tracée dans `indexes/history.jsonl` et visible par `/v1/health` en moins de
10 s, sans redémarrage. Sur le serveur :
`docker compose exec assistant assistant rollback`. Pour revenir à une image précédente :
`ASSISTANT_TAG=<sha> docker compose up -d` (le tag de chaque déploiement est le SHA du commit).

## 3. Ajouter un projet (P13 Chess Coach Agent, P14 Medical Triage LLM)

1. Le chantier contenu écrit `content/projects/chess-agent.en.md` et `.fr.md` (P14 :
   `medical-llm.*.md`) selon le schéma vérifié par `corpus.py`. Tant que le projet n'est pas
   fini, il porte `status: upcoming` : l'assistant le présente alors comme « à venir » et ne propose
   pas de démo. La page `/<lang>/projects/<slug>/` doit exister sur le site (les sources y renvoient).
2. Mettre à jour `content/profile/skills.yaml` (preuves `evidence`) : la validation refuse une preuve
   qui pointe vers un projet inconnu.
3. Ajouter 2 ou 3 questions au jeu de référence `eval/golden.jsonl` (une factuelle EN, une FR, une
   « compétence → projet » avec `expected_docs: ["chess-agent"]`). Le jeu est versionné : son empreinte
   apparaît dans chaque rapport. Le test `test_golden_set_is_well_formed` accepte jusqu'à 60 questions.
4. Vérifier en local : `uv run assistant validate && uv run assistant build --note "P13"` (seuls les
   nouveaux passages sont payés, ≈ 0,0005 € pour une page), puis `uv run assistant eval latest`
   (≈ 0,025 €, 5 min).
5. Commit → CD. Rien d'autre à changer dans le code.

## 4. Purge RGPD

Automatique : au démarrage puis toutes les 6 h (`RETENTION_DAYS=90`). À la main :
`uv run assistant purge` (ou `--days 30`). Demande d'effacement d'une personne : sans IP en clair ni
compte, on ne peut retrouver ses questions que par leur texte ou leur date ; supprimer les lignes
concernées. L'image ne contient pas l'outil `sqlite3` : passer par Python, par exemple
`docker compose exec assistant python -c "import sqlite3; db=sqlite3.connect('/srv/data/assistant.sqlite'); db.execute(\"DELETE FROM feedback WHERE interaction_id IN (SELECT id FROM interactions WHERE question LIKE ?)\", ('%texte%',)); db.execute('DELETE FROM interactions WHERE question LIKE ?', ('%texte%',)); db.commit()"`
(remplacer `texte` par un extrait de la question). La mention d'information (questions conservées
90 jours, sans adresse IP) figure dans la note du panneau du site (`site/src/lib/i18n.ts`,
`assistant.note`).

## 5. Incident : budget quotidien atteint

Symptôme : `/admin` affiche « Cost today » ≥ budget, les réponses ont `status: "budget"` et invitent à
écrire via le formulaire ; `assistant_daily_budget_left_eur` vaut 0.
1. Regarder `/admin` : questions les plus fréquentes et volume par jour. Un même texte répété = robot.
2. Si c'est un abus : baisser `RATE_PER_DAY` ou `RATE_PER_MINUTE` dans `.env`, puis
   `docker compose up -d`. Si c'est un vrai succès (post LinkedIn) : augmenter `DAILY_BUDGET_EUR`
   (0,30 € = 1 500 questions/jour).
3. Le budget repart à zéro à minuit UTC.
4. Vérifier la console Mistral (facturation) : le coût journalisé est une estimation au tarif public.

## 6. Incident : Mistral ne répond pas (panne, 429, délai)

Le service bascule sur `CHAT_FALLBACK_MODEL` ; si les deux échouent, il renvoie un message d'excuse
(`status: "fallback"`) au lieu d'une erreur. `/admin` (« Fallbacks ») et
`assistant_llm_errors_total{model}` le montrent. Si la clé a perdu l'accès à un modèle (cas constaté
pour `mistral-small-latest` le 2026-10-06), changer `CHAT_MODEL` dans `.env`, relancer `assistant eval`
puis redémarrer.

## 7. Surveillance de la qualité (dérive)

- Chaque semaine : `assistant judge-logs --days 7 --sample 20` (≈ 0,01 €) : le juge note un
  échantillon de vraies réponses ; moyenne visible dans `/admin`.
- Signaux à suivre dans `/admin` (comparaison avec la semaine précédente affichée en points) : hausse
  du taux de récupération faible (trous du corpus → ajouter du contenu), des refus, des 👎.
- La liste « Corpus gaps » donne les questions dont le meilleur passage est loin : candidates à une
  nouvelle FAQ ou à une nouvelle question du jeu de référence.

## 8. Tableau de bord

`https://api.gregoryhostin.com/assistant/admin` avec l'en-tête `Authorization: Bearer <ADMIN_TOKEN>`
(ou `?token=` pour un essai rapide ; préférer l'en-tête, l'URL peut finir dans des journaux). Plus
prudent : n'exposer `/admin` que sur `127.0.0.1:8100` et y accéder par un tunnel SSH
(`ssh -L 8100:127.0.0.1:8100 <serveur>`), en bloquant `/assistant/admin` dans Caddy.

## 9. Brancher le site

Le panneau du site (`site/src/components/Assistant.tsx`) prend l'adresse de `site/src/lib/api.ts` :
`https://api.gregoryhostin.com/assistant` par défaut, rien à régler sur Vercel.
`NEXT_PUBLIC_API_BASE=http://127.0.0.1:8099` au build vise la chaîne locale (Caddy de
`deploy/local/`) ; `NEXT_PUBLIC_ASSISTANT_URL` ne remplace que l'adresse de l'assistant. `CORS_ORIGINS` doit contenir l'origine exacte du site (avec et sans `www`).
Vérification locale de bout en bout (site servi sur 3100, API sur 8100) :
`node scripts/site_e2e.mjs` (Playwright du dossier `site/`) : deux questions (FR bureau, EN mobile),
liens vérifiés, avis envoyé, captures dans `docs/`.

## 10. Mesurer (latence, coût, mémoire)

`uv run python scripts/measure.py` (serveur lancé) : 14 vraies questions EN/FR par le flux SSE, une
toutes les 7 s (limite de 10/min), puis lecture du coût de chacune dans le journal SQLite et de la
mémoire du processus. Résultat écrit dans `docs/measure-<date>.json`.
`uv run python scripts/live_check.py --rate-limit` vérifie les garde-fous (feedback, 422 au-delà de
500 caractères, CORS, /admin protégé, /metrics, limite 429).

## 11. Sauvegarde

Automatique chaque nuit (script du dépôt de travail : 14 archives sur le serveur, plus une copie
quotidienne hors du serveur). À la main :
`docker compose exec assistant python -c "import sqlite3; s=sqlite3.connect('/srv/data/assistant.sqlite'); s.backup(sqlite3.connect('/srv/data/backup.sqlite'))"`
puis copier `backup.sqlite`. Les index se reconstruisent depuis `content/` (déterministe, quasi gratuit
grâce au cache) ; les dossiers de version sont aussi gardés 90 jours comme artefacts GitHub.
