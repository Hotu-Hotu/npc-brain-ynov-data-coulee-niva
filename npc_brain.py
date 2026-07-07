# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: .venv (3.13.3)
#     language: python
#     name: python3
# ---

# %%
import sys
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import duckdb
from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel

import os
from enum import Enum

sys.stdout.reconfigure(encoding="utf-8")

# %%
load_dotenv()

# %%
LLM_API_URL = os.environ["LLM_API_URL"]
LLM_API_TOKEN = os.environ["LLM_API_TOKEN"]
MODEL = "google/gemma-4-e2b"

# %%
# LLM_API_URL = os.environ["LMSTUDIO_BASE_URL"]
# LLM_API_TOKEN = os.environ["LM_API_TOKEN"]
# MODEL = "gemma-4-26B"

# %%
client = OpenAI(
    base_url=LLM_API_URL,
    api_key=LLM_API_TOKEN
)

# %% [markdown]
# # Modélisation du monde

# %%
VOID        = 0
PLAYER      = 1
ENNEMY      = 2
GOLD        = 3

SYMBOLS = {VOID: "·", PLAYER: "👤", ENNEMY: "👹", GOLD: "💰"}

VISION_RADIUS = 2

BRONZE_DIR = Path("data/bronze")
BRONZE_TURNS_DIR = BRONZE_DIR / "turns"
BRONZE_RUNS_DIR = BRONZE_DIR / "runs"
BRONZE_TURNS_DIR.mkdir(parents=True, exist_ok=True)
BRONZE_RUNS_DIR.mkdir(parents=True, exist_ok=True)

# %%
initial_map = np.array([
    [0, 3, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 2, 0, 3], # (1, 1) # (1, 4) # (1, 6)
    [0, 3, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 3], # (5, 6)
    [0, 0, 0, 0, 0, 0, 0],
])
initial_map


# %% [markdown]
# # Couche de contrat

# %%
class Direction(str, Enum):
    HAUT       = "HAUT"
    BAS        = "BAS"
    GAUCHE     = "GAUCHE"
    DROITE     = "DROITE"


class PlayerDecision(BaseModel):
    direction: Direction


MOVES = {
    "HAUT":     (-1, 0),
    "BAS":      ( 1,  0),
    "GAUCHE":   ( 0,  -1),
    "DROITE":   ( 0,   1),
}


# %% [markdown]
# # Moteur de perception

# %%
def localize(world_map, entity):
    positions = np.argwhere(world_map == entity)
    return positions


# %%
def compute_distances(entities_positions, reference_pos):
    if (len(entities_positions) == 0):
        return np.array([])
    
    v = entities_positions - reference_pos
    distances = np.linalg.norm(v, axis=1)
 
    return np.round(distances, 2)


# %%
def in_vision(positions, distances, radius=VISION_RADIUS):
    if len(positions) == 0:
        return positions, distances

    mask = distances <= radius
    return positions[mask], distances[mask]


# %%
def perception(world_map, vision_radius=VISION_RADIUS):

    player_position = localize(world_map, PLAYER)
    golds_positions = localize(world_map, GOLD)
    ennemies_positions = localize(world_map, ENNEMY)

    golds_distances = compute_distances(golds_positions, player_position)
    ennemies_distances = compute_distances(ennemies_positions, player_position)

    # Champ de vision : le joueur ne perçoit que ce qui est à une distance <= vision_radius
    golds_positions, golds_distances = in_vision(golds_positions, golds_distances, radius=vision_radius)
    ennemies_positions, ennemies_distances = in_vision(ennemies_positions, ennemies_distances, radius=vision_radius)

    # Delta signé (ligne, colonne) vers l'or le plus proche, même convention que MOVES :
    # ligne < 0 → HAUT, ligne > 0 → BAS, colonne < 0 → GAUCHE, colonne > 0 → DROITE.
    if len(golds_positions) > 0:
        nearest_gold = golds_positions[np.argmin(golds_distances)]
        delta = nearest_gold - player_position[0]
        nearest_gold_delta = {"row": int(delta[0]), "col": int(delta[1])}
    else:
        nearest_gold_delta = {"row": 0, "col": 0}

    return {
        "ennemies_distances": ennemies_distances.tolist(),
        "ennemies_count": len(ennemies_distances),
        "golds_distances": golds_distances.tolist(),
        "golds_count": len(golds_distances),
        "nearest_gold_delta": nearest_gold_delta,
    }


# %%
def show_map(world_map):
    for row in world_map:
        print("\t".join(SYMBOLS.get(cell, "?") for cell in row))
    print('-----------------------------------------------------')


# %% [markdown]
# # Moteur de déplacement

# %%
def allowed_move(world_map: np.ndarray, pos):
    n_rows, n_cols = world_map.shape
    r, c = pos

    if r < 0 or c < 0 or r >= n_rows or c >= n_cols:
        return False
    
    return world_map[r, c] in (VOID, GOLD, ENNEMY)


# %%
def move(world_map: np.ndarray, old_pos, new_pos):
    if not allowed_move(world_map, new_pos):
        return old_pos

    if world_map[new_pos[0], new_pos[1]] == GOLD:
        print(f"\t💰 Or ramassé en ({int(new_pos[0])}, {int(new_pos[1])}) !")

    entity = world_map[old_pos[0], old_pos[1]]
    world_map[old_pos[0], old_pos[1]] = VOID
    world_map[new_pos[0], new_pos[1]] = entity

    return new_pos


# %% [markdown]
# # Moteur de décision

# %%
def decide(player_perception, model=MODEL) -> PlayerDecision | None:
    prompt = f"""
    # Contexte
    - Tu es un joueur qui veut ramasser de l'or
    - Ta vision est limitée : golds_count/ennemies_count ne comptent que ce qui est proche de toi (rayon {VISION_RADIUS}), pas toute la carte
    - Danger : si tu te déplaces sur la case d'un ennemi, c'est Game Over

    # Objectif
    - Trouve le plus court chemin vers l'or
    - Si golds_count est à 0, ça ne veut pas dire qu'il n'y a plus d'or : explore dans une direction que tu n'as pas encore essayée

    # Règle de lecture de nearest_gold_delta
    - row < 0 → va HAUT   | row > 0 → va BAS
    - col < 0 → va GAUCHE | col > 0 → va DROITE
    - Si row et col sont non nuls, choisis l'axe (row ou col) dont la valeur absolue est la plus grande.
    - move_history est un historique, pas une suggestion : ne répète pas la dernière direction si nearest_gold_delta indique autre chose.
    - Si last_move_blocked est true, ta dernière direction n'a rien changé (bord de carte) : choisis une direction différente de la dernière de move_history.

    # Perception
    {player_perception}

    # Format de réponse
    - Réfléchis étape par étape.
    - Termine ta réponse par une dernière ligne contenant uniquement un JSON : {{"direction": "HAUT"}} (ou BAS/GAUCHE/DROITE)
    """

    # print(prompt)
    print(str(player_perception))

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            timeout=120,
        )
    except Exception as e:
        # Timeout/erreur réseau ponctuelle (ex: LM Studio qui jongle entre plusieurs modèles
        # chargés) : traité comme un échec de décision de ce tour, pas comme un crash du run.
        print(f"\t⚠️ Erreur API ({type(e).__name__}), tour compté comme échec de parsing")
        return None

    content = response.choices[0].message.content or ""

    # Le raisonnement libre est nécessaire (voir contrainte du JSON schema strict qui le
    # supprime et fait répondre le modèle au hasard) : on extrait donc le JSON à la main
    # plutôt que d'imposer response_format.
    candidates = [m for m in re.findall(r"\{[^{}]*\}", content, re.DOTALL) if "direction" in m]
    if not candidates:
        return None

    try:
        return PlayerDecision.model_validate_json(candidates[-1])
    except Exception:
        return None


# %% [markdown]
# # Benchmark (metrics + classement)

# %%
BLOCKED_RATE_THRESHOLD = 0.10
RULE_FOLLOW_RATE_THRESHOLD = 0.80


def expected_direction(delta):
    if delta["row"] == 0 and delta["col"] == 0:
        return None
    if abs(delta["row"]) >= abs(delta["col"]):
        return "BAS" if delta["row"] > 0 else "HAUT"
    return "DROITE" if delta["col"] > 0 else "GAUCHE"


def assign_tier(metrics):
    if metrics["outcome"] == "mort":
        return "Échec"

    if metrics["total_decisions"] == 0 or metrics["parse_failures"] / metrics["total_decisions"] >= 0.5:
        return "Échec"

    if metrics["golds_collected"] == 0:
        return "Faible"

    blocked_rate = metrics["blocked_moves"] / metrics["total_decisions"]
    rule_rate = (
        metrics["rule_followed"] / metrics["rule_applicable"]
        if metrics["rule_applicable"] > 0 else 1.0
    )

    if metrics["outcome"] == "victoire" and blocked_rate < BLOCKED_RATE_THRESHOLD and rule_rate >= RULE_FOLLOW_RATE_THRESHOLD:
        return "Excellent"

    return "Correct"


# %% [markdown]
# # Couche bronze (logs bruts de simulation)
#
# Schéma détaillé dans `docs/data_contract.md`. Un fichier parquet par run, écrit via duckdb
# uniquement (pas de pandas/pyarrow) : `CREATE TABLE` typée → `executemany(INSERT)` → `COPY TO parquet`.

# %%
TURNS_SCHEMA = {
    "run_id": "VARCHAR",
    "model": "VARCHAR",
    "vision_radius": "INTEGER",
    "turn": "INTEGER",
    "ennemies_count": "INTEGER",
    "golds_count": "INTEGER",
    "nearest_gold_row_delta": "INTEGER",
    "nearest_gold_col_delta": "INTEGER",
    "nearest_gold_distance": "DOUBLE",
    "nearest_enemy_distance": "DOUBLE",
    "decision": "VARCHAR",
    "parse_failed": "BOOLEAN",
    "blocked": "BOOLEAN",
    "hit_enemy": "BOOLEAN",
    "rule_applicable": "BOOLEAN",
    "rule_followed": "BOOLEAN",
    "player_row": "INTEGER",
    "player_col": "INTEGER",
    "golds_collected_cumulative": "INTEGER",
}

RUNS_SCHEMA = {
    "run_id": "VARCHAR",
    "model": "VARCHAR",
    "vision_radius": "INTEGER",
    "max_turns": "INTEGER",
    "outcome": "VARCHAR",
    "turns_used": "INTEGER",
    "golds_collected": "INTEGER",
    "golds_total": "INTEGER",
    "total_decisions": "INTEGER",
    "blocked_moves": "INTEGER",
    "parse_failures": "INTEGER",
    "rule_applicable": "INTEGER",
    "rule_followed": "INTEGER",
    "tier": "VARCHAR",
    "started_at": "TIMESTAMP",
}


def write_parquet_rows(rows, schema, out_path):
    if not rows:
        return

    con = duckdb.connect()
    columns_ddl = ", ".join(f"{col} {sql_type}" for col, sql_type in schema.items())
    con.execute(f"CREATE TABLE bronze ({columns_ddl})")

    cols = list(schema.keys())
    placeholders = ", ".join(["?"] * len(cols))
    con.executemany(
        f"INSERT INTO bronze ({', '.join(cols)}) VALUES ({placeholders})",
        [[row.get(c) for c in cols] for row in rows],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY bronze TO '{out_path.as_posix()}' (FORMAT PARQUET)")
    con.close()


# %% [markdown]
# # Game loop (simulation)

# %%
def game_loop(world_map: np.ndarray, max_turns = 16, model=MODEL, vision_radius=VISION_RADIUS):
    world_map = world_map.copy()
    move_history = []
    last_move_blocked = False

    run_id = uuid.uuid4().hex
    started_at = datetime.now(timezone.utc)
    turn_rows = []

    metrics = {
        "outcome": "timeout",
        "turns_used": 0,
        "golds_collected": 0,
        "golds_total": len(localize(world_map, GOLD)),
        "total_decisions": 0,
        "blocked_moves": 0,
        "parse_failures": 0,
        "rule_applicable": 0,
        "rule_followed": 0,
    }

    for turn in range(max_turns):
        print(f"\n =================== [Turn {turn + 1}] ===================")
        show_map(world_map)

        player_pos = localize(world_map, PLAYER)[0]

        p = perception(world_map, vision_radius=vision_radius)
        p["move_history"] = move_history
        p["last_move_blocked"] = last_move_blocked

        metrics["total_decisions"] += 1
        metrics["turns_used"] = turn + 1

        turn_row = {
            "run_id": run_id,
            "model": model,
            "vision_radius": vision_radius,
            "turn": turn + 1,
            "ennemies_count": p["ennemies_count"],
            "golds_count": p["golds_count"],
            "nearest_gold_row_delta": p["nearest_gold_delta"]["row"],
            "nearest_gold_col_delta": p["nearest_gold_delta"]["col"],
            "nearest_gold_distance": min(p["golds_distances"]) if p["golds_distances"] else None,
            "nearest_enemy_distance": min(p["ennemies_distances"]) if p["ennemies_distances"] else None,
            "player_row": int(player_pos[0]),
            "player_col": int(player_pos[1]),
        }

        decision: PlayerDecision | None = decide(p, model=model)

        if decision is None:
            metrics["parse_failures"] += 1
            turn_row.update(decision=None, parse_failed=True, blocked=False, hit_enemy=False,
                             rule_applicable=False, rule_followed=None,
                             golds_collected_cumulative=metrics["golds_collected"])
            turn_rows.append(turn_row)
            continue

        print(f"\t → LLM decision: {decision.direction.value}")

        expected = expected_direction(p["nearest_gold_delta"])
        rule_applicable = expected is not None
        rule_followed = None
        if rule_applicable:
            metrics["rule_applicable"] += 1
            rule_followed = decision.direction.value == expected
            if rule_followed:
                metrics["rule_followed"] += 1

        move_history.append(decision.direction.value)

        d_row, d_col = MOVES[decision.direction.value]
        target_pos = (player_pos[0] + d_row, player_pos[1] + d_col)

        # Vérifié avant move() car move() écrase la case cible (l'ennemi n'y serait plus détectable après)
        # bool(...) : world_map[...] == ENNEMY renvoie un numpy.bool_, pas transformable tel quel par duckdb
        hit_enemy = bool(allowed_move(world_map, target_pos) and world_map[target_pos[0], target_pos[1]] == ENNEMY)

        new_pos = move(world_map, player_pos, target_pos)

        last_move_blocked = int(new_pos[0]) == int(player_pos[0]) and int(new_pos[1]) == int(player_pos[1])
        if last_move_blocked:
            metrics["blocked_moves"] += 1

        golds_left = len(localize(world_map, GOLD))
        metrics["golds_collected"] = metrics["golds_total"] - golds_left

        turn_row.update(
            decision=decision.direction.value,
            parse_failed=False,
            blocked=last_move_blocked,
            hit_enemy=hit_enemy,
            rule_applicable=rule_applicable,
            rule_followed=rule_followed,
            golds_collected_cumulative=metrics["golds_collected"],
        )
        turn_rows.append(turn_row)

        if hit_enemy:
            print("\n💀 Game Over : contact avec un ennemi !")
            show_map(world_map)
            metrics["outcome"] = "mort"
            break

        if golds_left == 0:
            print("\n🏆 Tout l'or a été ramassé, partie terminée !")
            show_map(world_map)
            metrics["outcome"] = "victoire"
            break

    metrics["tier"] = assign_tier(metrics)

    run_row = {
        "run_id": run_id,
        "model": model,
        "vision_radius": vision_radius,
        "max_turns": max_turns,
        "started_at": started_at,
        **metrics,
    }

    write_parquet_rows(turn_rows, TURNS_SCHEMA, BRONZE_TURNS_DIR / f"{run_id}.parquet")
    write_parquet_rows([run_row], RUNS_SCHEMA, BRONZE_RUNS_DIR / f"{run_id}.parquet")

    print(
        f"\n📊 Résultat : {metrics['outcome']} | {metrics['golds_collected']}/{metrics['golds_total']} or | "
        f"{metrics['turns_used']} tours | palier: {metrics['tier']}"
    )

    return metrics


# %% [markdown]
# # Classement (multi-modèles)

# %%
# Paliers de performance PAR RUN (sans rapport avec l'architecture médaillon bronze/silver/gold
# de la pipeline data, cf. docs/data_contract.md) — nommage volontairement distinct pour éviter la confusion.
TIERS = ["Excellent", "Correct", "Faible", "Échec"]


def run_benchmark(models, n_runs=5, world_map=initial_map, max_turns=16, vision_radius=VISION_RADIUS):
    results = {}

    for model in models:
        tier_counts = {tier: 0 for tier in TIERS}

        for run in range(n_runs):
            print(f"\n########## {model} — run {run + 1}/{n_runs} ##########")
            metrics = game_loop(world_map, max_turns=max_turns, model=model, vision_radius=vision_radius)
            tier_counts[metrics["tier"]] += 1

        results[model] = tier_counts

    ranking = sorted(
        results.items(),
        key=lambda kv: tuple(kv[1][tier] for tier in TIERS),
        reverse=True,
    )

    print("\n\n=========== CLASSEMENT ===========")
    for rank, (model, counts) in enumerate(ranking, start=1):
        detail = " | ".join(f"{tier}: {round(100 * counts[tier] / n_runs)}%" for tier in TIERS)
        print(f"{rank}. {model} — {detail}")

    return results


# %%
game_loop(world_map=initial_map, max_turns=16)

# %%
# run_benchmark(models=["google/gemma-4-e2b"], n_runs=5)

# %% [markdown]
# # ToDo
#
# - Mettre en place le ramassage d'or → Fin de partie
# - Mettre en place la perception directionnelle
