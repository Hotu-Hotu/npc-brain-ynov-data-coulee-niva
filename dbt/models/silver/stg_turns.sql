-- Silver : nettoyage/typage des logs bruts "turns" (un fichier parquet par run).
-- union_by_name=true absorbe l'évolution de schéma (nouvelles colonnes -> NULL sur les anciens runs).
select
    run_id,
    model,
    vision_radius,
    turn,
    ennemies_count,
    golds_count,
    nearest_gold_row_delta,
    nearest_gold_col_delta,
    nearest_gold_distance,
    nearest_enemy_distance,
    decision,
    coalesce(parse_failed, false) as parse_failed,
    coalesce(blocked, false) as blocked,
    coalesce(hit_enemy, false) as hit_enemy,
    rule_applicable,
    rule_followed,
    player_row,
    player_col,
    golds_collected_cumulative
from read_parquet('{{ var("bronze_turns_glob") }}', union_by_name=true)
