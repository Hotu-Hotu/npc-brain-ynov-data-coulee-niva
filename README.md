# NPC Brain — Ynov M1 IA/Data

Projet réalisé dans le cadre du M1 IA/Data à Ynov. L'idée de base : un NPC (un joueur) évolue sur
une grille 2D et doit ramasser de l'or, sauf que ses décisions de déplacement ne sont pas codées
"à la main" — elles sont prises par un LLM à chaque tour. Le vrai sujet du projet n'est pas de faire
le jeu le plus fun possible, mais de réfléchir à **combien d'intelligence on met dans le code (l'algo)
et combien on laisse au LLM**, et de mesurer ça proprement avec une vraie pipeline data.

Ce README essaie d'expliquer les choix qu'on a faits et pourquoi, techniquement et niveau "métier"
(les objectifs du benchmark), vu qu'il n'y aura pas de soutenance orale pour les justifier à l'oral.
J'ai essayé d'être honnête sur ce qui marche bien et ce qui est plus limite — c'est plus utile que de
prétendre que tout est parfait.

## Setup & exécution

Python 3.13 (voir `.python-version`).

```bash
python -m venv .venv

# Windows
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Variables d'environnement dans un fichier `.env` (voir `.env.example`) :
- `LLM_API_URL` — endpoint compatible OpenAI (`/v1`), typiquement un LM Studio local (`http://127.0.0.1:1234/v1`)
- `LLM_API_TOKEN` — clé API (peut être n'importe quoi si le serveur est local et ne vérifie pas la clé)

Le modèle utilisé est codé en dur dans `npc_brain.py`/`npc_brain.ipynb` (variable `MODEL`).

Exécution du jeu : soit en lançant les cellules du notebook `npc_brain.ipynb` dans l'ordre, soit
directement `python npc_brain.py` (les deux fichiers sont synchronisés via jupytext, même contenu).

Exécution de la pipeline data (après avoir fait tourner au moins un `game_loop`/`run_benchmark`,
pour avoir des logs bronze à traiter) :

```bash
cd dbt
dbt run --profiles-dir .
cd ..
python report/generate_report.py
```

Le rapport généré est dans `report/output/index.html`.

## Base technique

### Architecture générale

Tout le code du jeu vit dans `npc_brain.py` (paire jupytext du notebook `npc_brain.ipynb`), organisé
en couches sous des titres markdown :

1. **Modélisation du monde** : la carte est un `np.array` d'entiers (`VOID`, `PLAYER`, `ENNEMY`, `GOLD`).
2. **Couche de contrat** : `Direction` (enum), `PlayerDecision` (le schéma pydantic de la décision du LLM), `MOVES`.
3. **Moteur de perception** : `perception(world_map)` construit ce qu'on envoie au LLM à chaque tour.
4. **Moteur de déplacement** : `allowed_move`/`move`.
5. **Moteur de décision** : `decide(perception)` construit le prompt et appelle le LLM.
6. **Game loop** : `game_loop` fait tourner tout ça tour par tour et produit les logs.

### Le compromis perception algorithmique vs raisonnement LLM

C'est le point central du projet (cf. `SPECS.md`) : plus on précalcule d'infos dans `perception()`,
moins le LLM a besoin de réfléchir — et si on précalcule trop (genre un vrai pathfinding), le LLM ne
sert plus à rien, ce n'est plus un projet sur les LLM.

Ce qu'on a choisi de précalculer :
- Les distances euclidiennes à l'or et aux ennemis (`compute_distances`, vectorisé avec numpy).
- Un **champ de vision limité** (`VISION_RADIUS`, distance ≤ 2 par défaut) : le joueur ne perçoit
  que ce qui est proche de lui, pas toute la carte. Ça oblige le LLM à explorer quand il n'a rien
  dans son champ de vision, plutôt que de foncer droit sur l'objectif final comme s'il avait une
  carte omnisciente.
- Un **delta signé** (`nearest_gold_delta`, ex: `{"row": -1, "col": 0}`) vers l'or le plus proche
  visible, avec la même convention de signe que les déplacements (`MOVES`). C'est volontairement
  une info "brute" — on ne calcule pas la direction à prendre, juste où est la cible. Le LLM doit
  quand même faire l'effort de traduire ce delta en direction.

Ce qu'on ne précalcule volontairement pas : la direction finale à prendre, un chemin, l'évitement des
ennemis. Ça reste au LLM.

### Le moteur de décision : un bug qu'on a mis du temps à comprendre

Au début, `decide()` utilisait `client.beta.chat.completions.parse(..., response_format=PlayerDecision)`,
la méthode "propre" de l'API OpenAI pour forcer une sortie JSON strictement conforme à un schéma.
Sauf qu'avec `gemma-4-e2b` (un petit modèle "thinking"), ça donnait des résultats n'importe quoi :
le modèle répétait la même direction en boucle, même quand toutes les infos de perception disaient
clairement qu'il fallait aller ailleurs.

En creusant (test A/B avec `curl` en direct sur l'API, avec et sans `response_format`), on a vu que
la contrainte de schéma JSON strict **coupe complètement le raisonnement du modèle** — le champ
`reasoning_content` de la réponse passe de plusieurs centaines de tokens de réflexion à zéro. Le
modèle a besoin de "penser à voix haute" avant de répondre pour appliquer correctement une règle
toute simple, et le mode structuré le lui interdit.

Le fix : `decide()` appelle maintenant `client.chat.completions.create` en laissant le modèle
répondre en texte libre (avec consigne "réfléchis étape par étape, termine par un JSON"), puis on
extrait le JSON à la fin de sa réponse avec une regex et on le valide avec pydantic. Moins "propre"
au sens API, mais ça fonctionne vraiment mieux avec ce genre de petit modèle.

Autre chose apprise en lançant un vrai benchmark multi-modèles : avec plusieurs modèles chargés en
même temps dans LM Studio, un appel peut occasionnellement rester bloqué (timeout réseau ponctuel).
`decide()` catch maintenant ce cas (timeout fixé à 120s) et le traite comme un simple échec de
parsing pour ce tour, plutôt que de faire planter tout le run.

### Règles de déplacement

- Le joueur ramasse **plusieurs** pièces d'or (pas une seule) — la partie ne s'arrête que quand il
  n'y en a plus sur la carte, ou que `max_turns` est atteint.
- Un contact avec un ennemi (se déplacer sur sa case) déclenche un Game Over immédiat. Pas de combat,
  pas de dégâts progressifs — c'est volontairement binaire pour garder le jeu simple.
- Un déplacement vers un mur/bord de carte est simplement ignoré (le joueur reste sur place),
  ce qui est logué comme `last_move_blocked` pour mesurer la qualité des décisions du LLM.

### Pipeline data (architecture médaillon)

En relisant `SPECS.md` en cours de projet, on s'est rendu compte que "Bronze/Silver/Gold" dans la
consigne du prof désignait une architecture de données (logs bruts → données propres → agrégats
métier), et pas un classement de performance qu'on avait construit de notre côté sous le même nom
par erreur d'interprétation. On a donc renommé notre classement en `Excellent`/`Correct`/`Faible`/
`Échec` pour ne plus utiliser le même vocabulaire (détails dans `docs/data_contract.md`).

- **Bronze** (`data/bronze/turns/*.parquet`, `data/bronze/runs/*.parquet`) : un fichier parquet par
  run, écrit directement depuis `game_loop()` à la fin de chaque partie, via `duckdb` uniquement
  (pas de pandas/pyarrow — `CREATE TABLE` typée → `INSERT` → `COPY TO parquet`). Une ligne par tour
  et une ligne par run.
- **Silver** (`dbt/models/silver/`) : lecture des parquet bronze via `read_parquet(..., union_by_name=true)`,
  typage/nettoyage. Le `union_by_name` est important : si on ajoute une colonne plus tard dans le
  code du jeu, les anciens fichiers parquet n'ont pas cette colonne — `union_by_name` la remplit à
  `NULL` automatiquement au lieu de planter. Pas besoin de migration.
- **Gold** (`dbt/models/gold/`) : trois tables d'agrégats — KPI par run (nombre de pas pour le
  premier or, déplacements inutiles...), moyenne glissante de la distance à l'or dans le temps, et
  un classement par modèle × `vision_radius`.
- **Reporting** (`report/generate_report.py`) : lit les tables Gold via duckdb, génère deux graphiques
  matplotlib + une page HTML statique. Pas de mise à jour temps réel — on relance `dbt run` puis le
  script à la main après chaque changement de paramètres, ce qui est explicitement ce que demande
  `SPECS.md`.

Outils imposés par la consigne : parquet, duckdb, dbt-duckdb. On les utilise tous les trois, sans
dépendance supplémentaire type pandas/pyarrow (duckdb suffit pour tout, y compris écrire les parquet).

## Base métier

### Pourquoi ce benchmark, et sur quels axes

L'objectif du projet n'est pas d'avoir le NPC le plus performant possible, mais de **mesurer l'effet
de différents réglages** sur la qualité des décisions du LLM. Trois axes possibles étaient suggérés
par la consigne :
- la charge cognitive algorithmique (ce qu'on précalcule) — on fait varier `vision_radius`,
- la qualité du raisonnement du LLM — visible via le taux de respect de la règle qu'on lui donne,
- le modèle LLM utilisé — `run_benchmark()` permet de comparer plusieurs modèles sur les mêmes runs.

### Les KPI choisis, et pourquoi

- **`golds_collected` / `golds_total`** et **`outcome`** (victoire/mort/timeout) : le résultat brut,
  la base de tout classement.
- **`steps_to_first_gold`** : repris directement d'un exemple de la consigne ("nombre de pas pour
  ramasser une pièce").
- **`blocked_moves` / `blocked_rate`** : combien de fois le LLM a demandé un déplacement qui ne
  changeait rien (mur/bord). Un indicateur simple de "le LLM ne lit pas bien la carte".
- **`rule_applicable` / `rule_followed` (`rule_follow_rate`)** : à chaque tour où une direction
  "attendue" existe (le delta vers l'or le plus proche n'est pas nul), est-ce que la décision du LLM
  correspond à cette direction ? C'est la métrique la plus directe qu'on a pour juger "le LLM
  applique-t-il correctement une règle simple", indépendamment du fait qu'il gagne ou pas au final
  (on peut gagner par hasard/exploration sans jamais bien suivre la règle).
- **`parse_failures` / `parse_failure_rate`** : le LLM a-t-il produit un JSON exploitable à chaque
  tour ? Pertinent pour comparer des modèles très différents (un petit modèle quantifié peut décrocher
  plus souvent qu'un gros modèle).
- **Moyenne glissante de la distance à l'or** (`gold_rolling_gold_distance`) : reprise elle aussi
  directement d'un exemple de la consigne, pour visualiser si le joueur se rapproche globalement de
  l'objectif dans le temps ou s'il erre.

### Le classement (paliers de performance)

Chaque run est classé `Excellent` / `Correct` / `Faible` / `Échec` selon une grille simple :
- **Excellent** : victoire, peu de coups bloqués (< 10%), bonne fidélité à la règle (≥ 80%).
- **Correct** : victoire ou progression partielle (au moins un or ramassé), mais avec plus
  d'imperfections.
- **Faible** : le run se termine sans mort et sans le moindre or ramassé.
- **Échec** : mort par contact ennemi, ou échec de parsing quasi systématique.

Le classement final par modèle × `vision_radius` (table `gold_classement`) donne un pourcentage de
runs dans chaque palier, plutôt qu'un score unique — plus lisible et plus honnête (une seule
exécution d'un LLM n'est pas forcément représentative, vu que ce ne sont pas des systèmes
parfaitement déterministes en pratique).

### Ce qu'on a observé, et les limites honnêtes du benchmark

Faute de temps et de moyens matériels, le vrai run de benchmark reste limité en volume : au total
9 runs réels (`google/gemma-4-e2b` sur `vision_radius=2` et `4` ; `llama-3.2-3b-instruct`,
`phi-3.5-mini-instruct` et `qwen2.5-7b-instruct-1m` sur `vision_radius=2`, 2-3 runs chacun,
10 tours max). Un modèle plus gros (`gpt-oss-20b`, ~20B) était disponible dans LM Studio mais n'a
jamais répondu en moins de 2 minutes sur cette machine (RTX 4060 laptop, 8 Go VRAM) — probablement
trop lourd pour tourner correctement ici, donc pas retenu. La pipeline (bronze → silver → gold →
rapport) fonctionne avec n'importe quel modèle compatible OpenAI, donc rajouter un modèle plus tard
ne demande aucun changement de code, juste de relancer `run_benchmark` avec la bonne liste.

**Premier constat : le classement par palier (`Excellent`/`Correct`/`Faible`/`Échec`) ne suffit pas
à différencier les modèles.** Les 5 combinaisons modèle × `vision_radius` testées finissent toutes
à 100% `Correct` (2 or sur 4 ramassés, pas de victoire complète en 10 tours) — y compris les deux
réglages de `vision_radius` pour `gemma-4-e2b`, donc pas d'effet visible du rayon de vision sur cet
échantillon (trop petit pour conclure quoi que ce soit de solide là-dessus).

**Deuxième constat, bien plus net : les KPI détaillés (`gold_kpis_per_run`) racontent une histoire
très différente derrière ce palier identique.** Le taux de fidélité à la règle `nearest_gold_delta`
(`rule_follow_rate`) et le nombre moyen de déplacements inutiles par run, moyennés par modèle :

| Modèle | Fidélité à la règle | Déplacements inutiles / run |
|---|---|---|
| `google/gemma-4-e2b` | **100%** | 0,8 |
| `qwen2.5-7b-instruct-1m` | 58,5% | 3,0 |
| `llama-3.2-3b-instruct` | 42,4% (+ 20% d'échecs de parsing) | 3,7 |
| `phi-3.5-mini-instruct` | 22,5% | 6,0 |

Le plus petit modèle testé (`gemma-4-e2b`) est de loin le meilleur pour suivre une règle explicite
donnée dans le prompt, malgré une taille modeste — ce qui va à l'encontre de l'intuition "plus gros
= meilleur". Une explication plausible, cohérente avec ce qu'on a découvert plus haut sur le mode
`response_format` strict : `gemma-4-e2b` est un modèle "thinking" qui produit un vrai raisonnement
libre avant de répondre, alors que les 3 autres modèles testés ne semblent pas exposer ce même
comportement de raisonnement explicite — sans ce "brouillon" avant de répondre, ils ont plus de mal
à appliquer correctement une règle numérique simple. C'est une hypothèse, pas une certitude : il
faudrait creuser plus (comparer avec/sans consigne de raisonnement explicite dans le prompt, sur
plus de runs) pour la confirmer vraiment.

Ce résultat illustre bien pourquoi on garde à la fois un classement grossier (le palier, facile à
lire) et des KPI détaillés (la vraie granularité) : se fier au seul palier aurait fait passer à côté
de l'écart de qualité le plus intéressant du benchmark.

## Limites connues / pistes non traitées

- Volume de runs réels encore faible (9 runs sur 4 modèles) — suffisant pour révéler une tendance
  nette (`gemma-4-e2b` très au-dessus des 3 autres en fidélité à la règle), mais pas pour en tirer
  des conclusions statistiquement solides (pas de test de significativité, pas d'intervalle de
  confiance).
- Pas de vraie stratégie d'exploration quand plus rien n'est visible (juste une consigne textuelle
  dans le prompt) — explique en partie pourquoi aucun run n'a atteint la victoire complète.
- Le classement de performance (`Excellent`/`Correct`/`Faible`/`Échec`) a des seuils numériques
  (10% de coups bloqués, 80% de fidélité à la règle) choisis arbitrairement en début de projet, pas
  calibrés sur des données réelles à grande échelle — et on l'a constaté nous-mêmes : ce classement
  seul ne suffit pas à différencier les modèles sur nos runs, il faut regarder les KPI détaillés.
- L'hypothèse "raisonnement explicite du modèle = meilleure fidélité à la règle" (voir ci-dessus)
  n'est pas vérifiée rigoureusement, juste observée sur peu de runs.
- Pas de tests automatisés — tout a été vérifié manuellement au fil du développement (scripts de
  test jetables avec décisions scriptées, requêtes duckdb directes pour comparer aux chiffres
  affichés en console).
