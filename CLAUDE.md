# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Vue d'ensemble

Projet pédagogique (Ynov M1 IA/Data) : un **NPC piloté par LLM** évolue sur une grille 2D pour ramasser de l'or. Le cœur du travail (voir [SPECS.md](SPECS.md)) est de **trouver l'équilibre entre charge cognitive algorithmique et charge du LLM** — plus la perception fournit d'informations pré-calculées, moins le LLM a de raisonnement à produire. Tout le code vit dans [npc_brain.ipynb](npc_brain.ipynb) (le `.py` est un ancien export, supprimé).

## Setup & exécution

Python 3.13 (`.python-version`). Conventions utilisateur : `uv venv .venv && source .venv/bin/activate` puis `uv pip install`, jamais `pip` direct. Dépendances : `dotenv numpy openai pydantic`.

Variables d'environnement requises (`.env`, voir `.env.example`) :
- `LLM_API_URL` — endpoint compatible OpenAI (`/v1`)
- `LLM_API_TOKEN` — clé API

Le modèle est codé en dur dans la cellule de config (`MODEL = "..."`). Une cellule commentée permet de basculer sur LM Studio local. Exécution = lancer les cellules du notebook dans l'ordre ; la dernière cellule appelle `game_loop(world_map=initial_map, max_turns=10)`.

## Architecture

Le notebook est organisé en couches, chacune sous son titre markdown :

1. **Modélisation du monde** — la carte est un `np.array` d'entiers. Constantes `VOID=0, PLAYER=1, ENNEMY=2, GOLD=3` ; `SYMBOLS` mappe vers des emojis pour l'affichage. Convention de coordonnées : **`(row, col)`** partout.
2. **Couche de contrat** — `Direction(str, Enum)` (HAUT/BAS/GAUCHE/DROITE en français), le modèle Pydantic `PlayerDecision` (schéma de sortie structurée du LLM), et `MOVES` qui traduit chaque direction en delta `(d_row, d_col)`.
3. **Moteur de perception** — `perception(world_map)` construit le dict envoyé au LLM. C'est **le point de réglage central du projet** : décider quelles infos pré-calculer (distances, comptes, delta directionnel signé) arbitre l'équilibre algo/LLM. `localize` = `np.argwhere`, `compute_distances` = norme L2 vectorisée.
4. **Moteur de déplacement** — `allowed_move` (bornes + case VOID/GOLD) et `move` qui mute la carte en place et renvoie `{gold_collected, new_pos}`.
5. **Moteur de décision** — `decide(perception)` construit le prompt et appelle `client.beta.chat.completions.parse(..., response_format=PlayerDecision)` pour obtenir une décision typée.
6. **Game loop** — `game_loop` copie la carte, itère `max_turns`, affiche via `show_map`, appelle perception → décision → déplacement, s'arrête sur `gold_collected`.

## Contraintes de cohérence

- **Chaîne des directions** : toute direction doit exister simultanément dans `Direction`, `MOVES`, et les libellés `H/B/G/D`. Le prompt et le retour LLM sont en français — garder cohérent si on bascule sur les libellés anglais commentés.
- **Sortie structurée** : le LLM renvoie uniquement une `Direction` validée par Pydantic ; enrichir la décision (ex. justification) = décommenter/ajouter un champ dans `PlayerDecision` *et* le prompt.
- `perception` retourne actuellement `nearest_gold_delta` en placeholder à zéro (perception directionnelle à implémenter, cf. SPECS §1.1).

## Direction produit (SPECS.md)

Au-delà de la simulation, le projet attend une **pipeline data en architecture médaillon** (bronze → silver → gold) alimentée par les runs de simulation, des KPI (nb de pas pour ramasser une pièce, distance glissante, déplacements inutiles…) et un reporting/dataviz régénéré à chaque changement de paramètres. Ces couches n'existent pas encore dans le repo.
