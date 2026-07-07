-- Gold : moyenne glissante de la distance à l'or au fil des tours (KPI explicitement cité par SPECS §2.2).
select
    run_id,
    model,
    vision_radius,
    turn,
    nearest_gold_distance,
    avg(nearest_gold_distance) over (
        partition by run_id
        order by turn
        rows between 2 preceding and current row
    ) as rolling_avg_gold_distance_3
from {{ ref('stg_turns') }}
order by run_id, turn
