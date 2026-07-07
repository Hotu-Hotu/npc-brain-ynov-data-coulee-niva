# Contrat de données — pipeline médaillon

## Vocabulaire : deux "Bronze/Silver/Gold" différents

Ce projet contient deux systèmes de classification sans rapport l'un avec l'autre, qui utilisaient
initialement le même vocabulaire par erreur d'interprétation de la consigne :

- **Architecture médaillon** (ce document) : bronze = logs bruts de simulation, silver = données
  nettoyées, gold = agrégats métier (KPI, classement). C'est une architecture de *données*.
- **Paliers de performance par run** (`npc_brain.py`, `assign_tier()`) : `Excellent` / `Correct` /
  `Faible` / `Échec`. C'est une classification de la *qualité d'un run individuel* (un modèle a-t-il
  gagné, avec peu d'erreurs ?). Volontairement renommé pour ne plus utiliser Gold/Silver/Bronze et
  éviter toute confusion à l'oral.

## Couche Bronze — logs bruts

Écrits par `write_parquet_rows()` (appelé en fin de `game_loop`, `npc_brain.py`), un fichier parquet
par run et par table, nommés `<run_id>.parquet` (uuid4 hex généré en tête de `game_loop`).

- `data/bronze/turns/<run_id>.parquet` — une ligne par tour
- `data/bronze/runs/<run_id>.parquet` — une ligne par run (résumé final)

Aucune transformation métier n'a lieu ici : les colonnes sont directement dérivées de ce que
produisent `perception()`, `decide()`, `move()` et `assign_tier()` à l'exécution.

### Schéma `turns`

| colonne | type | description |
|---|---|---|
| `run_id` | VARCHAR | identifiant du run (uuid4 hex) |
| `model` | VARCHAR | modèle LLM utilisé pour ce run |
| `vision_radius` | INTEGER | rayon de perception utilisé pour ce run (axe "charge algorithmique") |
| `turn` | INTEGER | numéro du tour (1-indexé) |
| `ennemies_count` | INTEGER | nombre d'ennemis visibles ce tour |
| `golds_count` | INTEGER | nombre d'or visibles ce tour |
| `nearest_gold_row_delta` | INTEGER | delta signé (ligne) vers l'or le plus proche visible |
| `nearest_gold_col_delta` | INTEGER | delta signé (colonne) vers l'or le plus proche visible |
| `nearest_gold_distance` | DOUBLE | distance euclidienne à l'or le plus proche visible, NULL si aucun |
| `nearest_enemy_distance` | DOUBLE | distance euclidienne à l'ennemi le plus proche visible, NULL si aucun |
| `decision` | VARCHAR | direction choisie par le LLM, NULL si échec de parsing |
| `parse_failed` | BOOLEAN | le LLM n'a pas produit de JSON exploitable ce tour |
| `blocked` | BOOLEAN | le déplacement demandé n'a rien changé (bord de carte) |
| `hit_enemy` | BOOLEAN | ce tour s'est terminé par un contact avec un ennemi (Game Over) |
| `rule_applicable` | BOOLEAN | `nearest_gold_delta` non nul (une direction "attendue" existe) |
| `rule_followed` | BOOLEAN | la décision du LLM correspond à la direction attendue ; NULL si non applicable |
| `player_row` / `player_col` | INTEGER | position du joueur avant déplacement |
| `golds_collected_cumulative` | INTEGER | or total ramassé depuis le début du run, à la fin de ce tour |

### Schéma `runs`

| colonne | type | description |
|---|---|---|
| `run_id` | VARCHAR | identifiant du run |
| `model` | VARCHAR | modèle LLM utilisé |
| `vision_radius` | INTEGER | rayon de perception utilisé |
| `max_turns` | INTEGER | limite de tours fixée pour ce run |
| `outcome` | VARCHAR | `"victoire"` / `"mort"` / `"timeout"` |
| `turns_used` | INTEGER | nombre de tours réellement joués |
| `golds_collected` / `golds_total` | INTEGER | or ramassé / or total sur la carte |
| `total_decisions` | INTEGER | nombre de tours où une décision a été demandée |
| `blocked_moves` | INTEGER | nombre de tours où le déplacement a été bloqué |
| `parse_failures` | INTEGER | nombre de tours où `decide()` a échoué à produire un JSON valide |
| `rule_applicable` / `rule_followed` | INTEGER | compteurs bruts (voir `turns`) |
| `tier` | VARCHAR | palier de performance du run (`Excellent`/`Correct`/`Faible`/`Échec`) |
| `started_at` | TIMESTAMP | horodatage de début du run (UTC) |

## Politique d'évolution de schéma

Le jeu évolue dans le temps (nouvelles colonnes de perception, nouveaux KPI). Règle simple :

1. **Ne jamais réécrire/backfiller les anciens fichiers parquet.** Un fichier parquet bronze reflète
   l'état du code au moment du run — c'est un log immuable, pas une table mutable.
2. Quand une colonne est ajoutée, elle est ajoutée à `TURNS_SCHEMA`/`RUNS_SCHEMA` (dans `npc_brain.py`)
   et au DDL des futurs fichiers. Les anciens fichiers n'ont simplement pas cette colonne.
3. **La lecture en Silver utilise `read_parquet(glob, union_by_name=true)`**, qui absorbe cette
   différence automatiquement : les lignes issues des anciens fichiers reçoivent `NULL` pour les
   colonnes qui n'existaient pas encore, sans erreur ni migration nécessaire.
4. Si une colonne change de sens (pas juste ajoutée) plutôt qu'apparaît, il faut alors versionner
   explicitement le run (ex: `schema_version`) — non nécessaire pour l'instant, à ajouter le jour où
   ce cas se présente réellement plutôt que par anticipation.

## Couches Silver et Gold

Voir `dbt/models/silver/` et `dbt/models/gold/` (dbt-duckdb, matérialisées dans `data/warehouse.duckdb`).

- **Silver** (`stg_turns`, `stg_runs`) : lecture des parquet bronze, typage/nettoyage, rien de plus.
- **Gold** (`gold_kpis_per_run`, `gold_rolling_gold_distance`, `gold_classement`) : agrégats métier —
  KPI par run, moyenne glissante de la distance à l'or dans le temps, distribution des paliers de
  performance par modèle × vision_radius (le "classement").

## Reporting

`report/generate_report.py` lit les tables Gold et génère des graphiques (matplotlib) + un
`index.html` statique dans `report/output/`. Regénéré manuellement après chaque `dbt run` — pas de
temps réel (cf. SPECS.md §2.3, explicitement non requis).
