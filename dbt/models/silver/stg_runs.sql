-- Silver : nettoyage/typage des logs bruts "runs" (un fichier parquet par run, résumé final).
select
    run_id,
    model,
    vision_radius,
    max_turns,
    outcome,
    turns_used,
    golds_collected,
    golds_total,
    total_decisions,
    blocked_moves,
    parse_failures,
    rule_applicable,
    rule_followed,
    tier,
    started_at
from read_parquet('{{ var("bronze_runs_glob") }}', union_by_name=true)
