"""Génère un rapport statique (PNG + HTML) à partir des tables Gold de data/warehouse.duckdb.

Pas de temps réel requis (cf. SPECS.md §2.3) : à relancer manuellement après chaque `dbt run`.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import duckdb
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "warehouse.duckdb"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def fetch_dicts(con, query):
    rel = con.sql(query)
    cols = rel.columns
    return [dict(zip(cols, row)) for row in rel.fetchall()]


def plot_classement(rows, out_path):
    labels = [f"{r['model']}\n(vr={r['vision_radius']})" for r in rows]
    excellent = [r["pct_excellent"] for r in rows]
    correct = [r["pct_correct"] for r in rows]
    faible = [r["pct_faible"] for r in rows]
    echec = [r["pct_echec"] for r in rows]

    fig, ax = plt.subplots(figsize=(max(6, len(rows) * 2), 5.5))
    x = range(len(rows))
    bottom1 = excellent
    bottom2 = [a + b for a, b in zip(bottom1, correct)]
    bottom3 = [a + b for a, b in zip(bottom2, faible)]

    ax.bar(x, excellent, label="Excellent", color="#2ecc71")
    ax.bar(x, correct, bottom=bottom1, label="Correct", color="#f1c40f")
    ax.bar(x, faible, bottom=bottom2, label="Faible", color="#e67e22")
    ax.bar(x, echec, bottom=bottom3, label="Échec", color="#e74c3c")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("% des runs")
    ax.set_title("Classement par modèle × vision_radius")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_rolling_distance(con, out_path):
    rows = fetch_dicts(con, """
        SELECT run_id, model, turn, rolling_avg_gold_distance_3
        FROM main_gold.gold_rolling_gold_distance
        ORDER BY model, run_id, turn
    """)

    series_by_run = {}
    for row in rows:
        series = series_by_run.setdefault(row["run_id"], {"model": row["model"], "turns": [], "values": []})
        series["turns"].append(row["turn"])
        series["values"].append(row["rolling_avg_gold_distance_3"])

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10.colors
    model_color = {}
    for series in series_by_run.values():
        model = series["model"]
        if model not in model_color:
            model_color[model] = colors[len(model_color) % len(colors)]
        ax.plot(series["turns"], series["values"], marker="o", alpha=0.7,
                 color=model_color[model], label=model)

    # une seule entrée de légende par modèle (plusieurs runs peuvent partager la même couleur)
    handles, labels = ax.get_legend_handles_labels()
    deduped = dict(zip(labels, handles))
    ax.legend(deduped.values(), deduped.keys())

    ax.set_xlabel("Tour")
    ax.set_ylabel("Distance moyenne glissante à l'or (3 tours)")
    ax.set_title("Évolution de la distance à l'or dans le temps")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_model_quality(con, out_path):
    rows = fetch_dicts(con, """
        SELECT model,
               avg(rule_follow_rate) as avg_rule_follow_rate,
               avg(useless_moves_count) as avg_useless_moves
        FROM main_gold.gold_kpis_per_run
        GROUP BY model
        ORDER BY avg_rule_follow_rate DESC
    """)

    labels = [r["model"] for r in rows]
    rule_follow = [round((r["avg_rule_follow_rate"] or 0) * 100, 1) for r in rows]
    useless = [r["avg_useless_moves"] or 0 for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(8, len(rows) * 2.4), 5.5))

    x = range(len(rows))

    ax1.bar(x, rule_follow, color="#3498db")
    ax1.set_ylabel("% de décisions conformes à la règle")
    ax1.set_title("Fidélité à nearest_gold_delta")
    ax1.set_ylim(0, 100)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, rotation=20, ha="right")

    ax2.bar(x, useless, color="#9b59b6")
    ax2.set_ylabel("Coups inutiles / run (moyenne)")
    ax2.set_title("Déplacements inutiles")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, rotation=20, ha="right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def table_html(rows):
    if not rows:
        return "<p><em>Aucune donnée.</em></p>"
    cols = list(rows[0].keys())
    header = "".join(f"<th>{c}</th>" for c in cols)
    body = "".join(
        "<tr>" + "".join(f"<td>{row[c]}</td>" for c in cols) + "</tr>"
        for row in rows
    )
    return f"<table border='1' cellpadding='4' cellspacing='0'><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def build_html(classement_rows, kpi_rows, out_path):
    html = f"""<!DOCTYPE html>
<html lang="fr">
<head><meta charset="utf-8"><title>Rapport NPC Brain</title></head>
<body style="font-family: sans-serif; max-width: 1000px; margin: 2rem auto;">
<h1>Rapport de benchmark — NPC Brain</h1>
<p>Régénéré manuellement après chaque <code>dbt run</code> (pas de temps réel, cf. SPECS.md §2.3).</p>

<h2>Classement par modèle × vision_radius</h2>
<img src="classement.png" style="max-width: 100%;">
{table_html(classement_rows)}

<h2>Qualité de décision par modèle</h2>
<p>Le classement par palier ci-dessus ne différencie pas toujours bien les modèles (plusieurs runs
peuvent finir "Correct" pour des raisons différentes). Ces deux graphiques montrent l'écart réel de
qualité de raisonnement entre modèles.</p>
<img src="model_quality.png" style="max-width: 100%;">

<h2>Distance à l'or dans le temps</h2>
<img src="rolling_gold_distance.png" style="max-width: 100%;">

<h2>KPI détaillés par run</h2>
{table_html(kpi_rows)}

</body>
</html>"""
    out_path.write_text(html, encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH), read_only=True)

    classement_rows = fetch_dicts(con, """
        SELECT * FROM main_gold.gold_classement
        ORDER BY pct_excellent DESC, pct_correct DESC
    """)
    kpi_rows = fetch_dicts(con, "SELECT * FROM main_gold.gold_kpis_per_run ORDER BY model, run_id")

    plot_classement(classement_rows, OUTPUT_DIR / "classement.png")
    plot_model_quality(con, OUTPUT_DIR / "model_quality.png")
    plot_rolling_distance(con, OUTPUT_DIR / "rolling_gold_distance.png")
    build_html(classement_rows, kpi_rows, OUTPUT_DIR / "index.html")

    con.close()
    print(f"Rapport généré dans {OUTPUT_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
