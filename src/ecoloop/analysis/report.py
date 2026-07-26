"""Standalone HTML savings report: baseline vs the AI closed loop.

Self-contained by design -- Plotly is inlined, so the file opens with no network
and survives being zipped or printed to PDF for submission.

Two series throughout, always in the same colors: blue is the rule-based
baseline, orange is the AI closed loop. The pair is validated for colour-vision
deficiency and for contrast against the page surface, and every series is also
named in a legend and in the data table, so identity never rests on colour alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .. import config
from . import metrics

BASELINE_COLOR = "#2a78d6"  # categorical slot 1
AI_COLOR = "#eb6834"        # categorical slot 2
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e1"

PLOT_LAYOUT = dict(
    paper_bgcolor=SURFACE,
    plot_bgcolor=SURFACE,
    font=dict(
        family="ui-sans-serif, -apple-system, Segoe UI, sans-serif",
        size=13,
        color=TEXT_SECONDARY,
    ),
    margin=dict(l=64, r=28, t=52, b=48),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=12)),
)
AXIS = dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, ticks="outside")


def _fig_html(fig: go.Figure, first: bool) -> str:
    return fig.to_html(
        include_plotlyjs="inline" if first else False,
        full_html=False,
        config={"displayModeBar": False, "responsive": True},
    )


def _cumulative_energy(base: pd.DataFrame, ai: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for df, name, color in (
        (base, "Baseline (rule-based)", BASELINE_COLOR),
        (ai, "AI closed loop", AI_COLOR),
    ):
        fig.add_trace(
            go.Scatter(
                x=df["sim_time_hours"],
                y=df["electricity_kwh"].cumsum(),
                name=name,
                mode="lines",
                line=dict(color=color, width=2),
                hovertemplate="%{y:.0f} kWh<extra>" + name + "</extra>",
            )
        )
    fig.update_layout(
        title=dict(
            text="Cumulative electricity across four seasonal design weeks",
            font=dict(size=15, color=TEXT_PRIMARY),
        ),
        xaxis=dict(title="Simulated hours", **AXIS),
        yaxis=dict(title="kWh", **AXIS),
        **PLOT_LAYOUT,
    )
    return fig


def _hourly_profile(base: pd.DataFrame, ai: pd.DataFrame, step_h: float) -> go.Figure:
    """Average demand by hour of day -- where peak shaving becomes visible."""
    fig = go.Figure()
    for df, name, color in (
        (base, "Baseline (rule-based)", BASELINE_COLOR),
        (ai, "AI closed loop", AI_COLOR),
    ):
        profile = df.groupby("hour")["electricity_kwh"].mean() / step_h
        fig.add_trace(
            go.Scatter(
                x=profile.index,
                y=profile.values,
                name=name,
                mode="lines",
                line=dict(color=color, width=2),
                hovertemplate="%{y:.2f} kW<extra>" + name + "</extra>",
            )
        )
    peak = list(config.PEAK_WINDOW_HOURS)
    fig.add_vrect(
        x0=peak[0] - 0.5,
        x1=peak[-1] + 0.5,
        fillcolor="#000000",
        opacity=0.05,
        line_width=0,
        annotation_text="utility peak window",
        annotation_position="top left",
        annotation_font=dict(size=11, color=TEXT_SECONDARY),
    )
    fig.update_layout(
        title=dict(
            text="Average electrical demand by hour of day",
            font=dict(size=15, color=TEXT_PRIMARY),
        ),
        xaxis=dict(title="Hour of day", dtick=2, **AXIS),
        yaxis=dict(title="kW", **AXIS),
        **PLOT_LAYOUT,
    )
    return fig


def _comfort(base: pd.DataFrame, ai: pd.DataFrame) -> go.Figure:
    """Distribution of occupied-hour PMV, with the ASHRAE 55 band marked."""
    fig = go.Figure()
    for df, name, color in (
        (base, "Baseline (rule-based)", BASELINE_COLOR),
        (ai, "AI closed loop", AI_COLOR),
    ):
        values: list[float] = []
        for zone in config.CONDITIONED_ZONES:
            pmv_col, occ_col = f"{zone}.pmv", f"{zone}.occupants"
            if pmv_col in df.columns:
                mask = df[occ_col] > config.COMFORT.occupancy_threshold
                values.extend(df.loc[mask, pmv_col].tolist())
        fig.add_trace(
            go.Histogram(
                x=values,
                name=name,
                marker=dict(color=color, line=dict(color=SURFACE, width=2)),
                opacity=0.75,
                nbinsx=48,
                hovertemplate="PMV %{x:.2f}: %{y} timesteps<extra>" + name + "</extra>",
            )
        )
    target = config.COMFORT.pmv_target
    fig.add_vrect(
        x0=-target, x1=target, fillcolor="#008300", opacity=0.07, line_width=0,
        annotation_text=f"ASHRAE 55 comfort band (|PMV| ≤ {target})",
        annotation_position="top left",
        annotation_font=dict(size=11, color=TEXT_SECONDARY),
    )
    fig.update_layout(
        barmode="overlay",
        title=dict(
            text="Thermal comfort during occupied hours",
            font=dict(size=15, color=TEXT_PRIMARY),
        ),
        xaxis=dict(title="Fanger PMV", **AXIS),
        yaxis=dict(title="Occupied timesteps", **AXIS),
        **PLOT_LAYOUT,
    )
    return fig


def _setpoint_trace(ai: pd.DataFrame, zone: str = "Core_ZN") -> go.Figure:
    """A slice of the loop actually working: agent setpoints and the response."""
    week = ai[ai["day_of_year"].between(197, 200)]
    if week.empty:
        week = ai.head(576)

    fig = make_subplots(specs=[[{"secondary_y": False}]])
    fig.add_trace(
        go.Scatter(
            x=week["sim_time_hours"], y=week[f"{zone}.cool_sp_c"],
            name="Cooling setpoint (agent)", mode="lines",
            line=dict(color=AI_COLOR, width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=week["sim_time_hours"], y=week[f"{zone}.heat_sp_c"],
            name="Heating setpoint (agent)", mode="lines",
            line=dict(color="#4a3aa7", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=week["sim_time_hours"], y=week[f"{zone}.air_temp_c"],
            name=f"{zone} air temperature", mode="lines",
            line=dict(color=BASELINE_COLOR, width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=week["sim_time_hours"], y=week["outdoor_temp_c"],
            name="Outdoor air", mode="lines",
            line=dict(color=TEXT_SECONDARY, width=1.5, dash="dash"),
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Closed loop in action — {zone}, summer peak week",
            font=dict(size=15, color=TEXT_PRIMARY),
        ),
        xaxis=dict(title="Simulated hours", **AXIS),
        yaxis=dict(title="°C", **AXIS),
        **PLOT_LAYOUT,
    )
    return fig


def _tile(label: str, value: str, sub: str, positive: bool | None = None) -> str:
    tone = "" if positive is None else (" tile--good" if positive else " tile--warn")
    return (
        f'<div class="tile{tone}"><div class="tile__label">{label}</div>'
        f'<div class="tile__value">{value}</div>'
        f'<div class="tile__sub">{sub}</div></div>'
    )


def _table(comparison: dict) -> str:
    rows = [
        ("Total electricity", "kWh", comparison["energy"]["baseline_kwh"],
         comparison["energy"]["ai_kwh"], comparison["energy"]["reduction_pct"]),
        ("Peak demand", "kW", comparison["peak_demand"]["baseline_kw"],
         comparison["peak_demand"]["ai_kw"], comparison["peak_demand"]["reduction_pct"]),
        ("Energy in peak window", "kWh", comparison["peak_window_energy"]["baseline_kwh"],
         comparison["peak_window_energy"]["ai_kwh"],
         comparison["peak_window_energy"]["reduction_pct"]),
        ("Energy cost", "USD", comparison["cost"]["baseline_usd"],
         comparison["cost"]["ai_usd"], comparison["cost"]["reduction_pct"]),
        ("Carbon emitted", "kg CO2", comparison["carbon"]["baseline_kg"],
         comparison["carbon"]["ai_kg"], comparison["carbon"]["reduction_pct"]),
        ("Occupied hours outside ASHRAE 55", "h",
         comparison["comfort"]["baseline_pmv_exceedance_hours"],
         comparison["comfort"]["ai_pmv_exceedance_hours"], None),
    ]
    body = ""
    for name, unit, base, ai, pct in rows:
        delta = "—" if pct is None else f"{pct:+.2f}%"
        cls = "" if pct is None else (" class=\"good\"" if pct > 0 else " class=\"warn\"")
        body += (
            f"<tr><td>{name}</td><td class='unit'>{unit}</td>"
            f"<td class='num'>{base:,.2f}</td><td class='num'>{ai:,.2f}</td>"
            f"<td class='num'{cls}>{delta}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Metric</th><th>Unit</th><th class='num'>Baseline</th>"
        "<th class='num'>AI closed loop</th><th class='num'>Change</th></tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )


CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f4f3f0;color:#0b0b0b;
 font:15px/1.55 ui-sans-serif,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:40px 24px 72px}
h1{font-size:28px;margin:0 0 6px;letter-spacing:-.02em}
.lede{color:#52514e;margin:0 0 32px;max-width:62ch}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(178px,1fr));gap:12px;margin-bottom:32px}
.tile{background:#fcfcfb;border:1px solid #e6e5e1;border-radius:10px;padding:16px 18px}
.tile__label{font-size:12px;color:#52514e;text-transform:uppercase;letter-spacing:.05em}
.tile__value{font-size:30px;font-weight:600;letter-spacing:-.02em;margin:6px 0 2px}
.tile__sub{font-size:12.5px;color:#52514e}
.tile--good .tile__value{color:#008300}
.tile--warn .tile__value{color:#e34948}
.card{background:#fcfcfb;border:1px solid #e6e5e1;border-radius:10px;
 padding:8px 8px 4px;margin-bottom:20px;overflow-x:auto}
h2{font-size:17px;margin:36px 0 14px;letter-spacing:-.01em}
table{width:100%;border-collapse:collapse;background:#fcfcfb;
 border:1px solid #e6e5e1;border-radius:10px;overflow:hidden;font-size:14px}
th,td{padding:10px 14px;text-align:left;border-bottom:1px solid #e6e5e1}
th{background:#efeeea;font-weight:600;font-size:12.5px;color:#52514e;
 text-transform:uppercase;letter-spacing:.04em}
tr:last-child td{border-bottom:none}
.num{text-align:right;font-variant-numeric:tabular-nums}
.unit{color:#52514e;font-size:13px}
td.good{color:#008300;font-weight:600}
td.warn{color:#e34948;font-weight:600}
.meta{margin-top:28px;font-size:13px;color:#52514e}
.meta code{background:#e9e8e4;padding:1px 5px;border-radius:4px;font-size:12.5px}
"""


def build(output: Path | None = None) -> Path:
    """Build results/savings_report.html from the two run CSVs."""
    baseline_csv = config.RESULTS_DIR / "baseline.csv"
    ai_csv = config.RESULTS_DIR / "ai.csv"
    for path in (baseline_csv, ai_csv):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found -- run `ecoloop baseline` and `ecoloop ai` first"
            )

    base_df, ai_df = pd.read_csv(baseline_csv), pd.read_csv(ai_csv)
    base_m = metrics.compute(baseline_csv, "baseline")
    ai_m = metrics.compute(ai_csv, "ai")
    cmp = metrics.compare(base_m, ai_m)
    step_h = base_m["timestep_hours"]

    energy_pct = cmp["energy"]["reduction_pct"]
    tiles = "".join([
        _tile("Energy reduction", f"{energy_pct:+.1f}%",
              f"{cmp['energy']['saved_kwh']:,.0f} kWh saved over 4 weeks",
              positive=energy_pct > 0),
        _tile("Peak demand", f"{cmp['peak_demand']['reduction_pct']:+.1f}%",
              f"{base_m['peak_demand_kw']:.1f} → {ai_m['peak_demand_kw']:.1f} kW",
              positive=cmp["peak_demand"]["reduction_pct"] > 0),
        _tile("Cost", f"{cmp['cost']['reduction_pct']:+.1f}%",
              f"${base_m['cost_usd']:,.0f} → ${ai_m['cost_usd']:,.0f}",
              positive=cmp["cost"]["reduction_pct"] > 0),
        _tile("Carbon", f"{cmp['carbon']['reduction_pct']:+.1f}%",
              f"{base_m['carbon_kg']:,.0f} → {ai_m['carbon_kg']:,.0f} kg CO2",
              positive=cmp["carbon"]["reduction_pct"] > 0),
        _tile("Comfort held",
              f"{cmp['comfort']['ai_pct_within_ashrae55']:.1f}%",
              f"of occupied hours within ASHRAE 55 "
              f"(baseline {cmp['comfort']['baseline_pct_within_ashrae55']:.1f}%)",
              positive=cmp["comfort"]["comfort_maintained"]),
    ])

    figures = [
        _cumulative_energy(base_df, ai_df),
        _hourly_profile(base_df, ai_df, step_h),
        _comfort(base_df, ai_df),
        _setpoint_trace(ai_df),
    ]
    charts = "".join(
        f'<div class="card">{_fig_html(fig, i == 0)}</div>'
        for i, fig in enumerate(figures)
    )

    decisions_path = config.RESULTS_DIR / "ai_decisions.json"
    windows = 0
    if decisions_path.exists():
        windows = len(json.loads(decisions_path.read_text()))

    verdict = "PASS" if cmp["verdict"]["passes"] else "REVIEW"
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Eco-Loop Building Agents — Savings Report</title>
<style>{CSS}</style></head><body><div class="wrap">
<h1>Eco-Loop Building Agents — savings report</h1>
<p class="lede">DOE Reference Small Office, Chicago TMY3, simulated in EnergyPlus
26.1 across four seasonal design weeks ({base_m['timesteps']:,} control timesteps).
The baseline runs the stock rule-based schedule. The AI run is identical in every
respect except that a Llama&nbsp;3.3 agent chooses the setpoints, injected live into
the running simulation. Verdict: <strong>{verdict}</strong>.</p>
<div class="tiles">{tiles}</div>
<h2>Results</h2>
{charts}
<h2>Data table</h2>
{_table(cmp)}
<p class="meta">Generated by <code>ecoloop report</code> from
<code>results/baseline.csv</code> and <code>results/ai.csv</code>.
{windows} supervisory control windows.
Comfort is scored only during occupied hours; PMV in an unoccupied zone is not a
comfort failure. Tariff and grid carbon intensity come from the fixed diurnal
curves in <code>config.py</code>, so results reproduce exactly.</p>
</div></body></html>"""

    output = output or (config.RESULTS_DIR / "savings_report.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    return output
