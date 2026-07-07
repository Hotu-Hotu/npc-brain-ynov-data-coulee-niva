-- Gold : classement par modèle x vision_radius — distribution des paliers de performance par run.
-- Remplace l'agrégation en mémoire de run_benchmark() par une vraie table interrogeable.
select
    model,
    vision_radius,
    count(*) as n_runs,
    count(*) filter (where tier = 'Excellent') as n_excellent,
    count(*) filter (where tier = 'Correct') as n_correct,
    count(*) filter (where tier = 'Faible') as n_faible,
    count(*) filter (where tier = 'Échec') as n_echec,
    round(100.0 * count(*) filter (where tier = 'Excellent') / count(*), 1) as pct_excellent,
    round(100.0 * count(*) filter (where tier = 'Correct') / count(*), 1) as pct_correct,
    round(100.0 * count(*) filter (where tier = 'Faible') / count(*), 1) as pct_faible,
    round(100.0 * count(*) filter (where tier = 'Échec') / count(*), 1) as pct_echec,
    avg(turns_used) as avg_turns_used,
    avg(golds_collected * 1.0 / nullif(golds_total, 0)) as avg_gold_completion_rate
from {{ ref('stg_runs') }}
group by model, vision_radius
order by pct_excellent desc, pct_correct desc, pct_faible desc
