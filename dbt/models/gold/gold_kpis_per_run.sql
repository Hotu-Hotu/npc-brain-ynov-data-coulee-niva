-- Gold : KPI agrégés par run (SPECS §2.2 : nb de pas pour ramasser une pièce, déplacements inutiles).
with turns_agg as (
    select
        run_id,
        min(case when golds_collected_cumulative >= 1 then turn end) as steps_to_first_gold,
        count(*) filter (where blocked) as blocked_moves_count,
        count(*) filter (where rule_applicable and not rule_followed) as suboptimal_moves_count,
        count(*) filter (where blocked or (rule_applicable and not rule_followed)) as useless_moves_count
    from {{ ref('stg_turns') }}
    group by run_id
)

select
    r.run_id,
    r.model,
    r.vision_radius,
    r.max_turns,
    r.outcome,
    r.turns_used,
    r.golds_collected,
    r.golds_total,
    r.tier,
    t.steps_to_first_gold,
    t.blocked_moves_count,
    t.suboptimal_moves_count,
    t.useless_moves_count,
    round(r.rule_followed * 1.0 / nullif(r.rule_applicable, 0), 3) as rule_follow_rate,
    round(r.parse_failures * 1.0 / nullif(r.total_decisions, 0), 3) as parse_failure_rate,
    round(r.blocked_moves * 1.0 / nullif(r.total_decisions, 0), 3) as blocked_rate
from {{ ref('stg_runs') }} r
left join turns_agg t using (run_id)
