"""Scoring: energy, cost, carbon, and comfort -- computed identically for both runs.

Every number the submission claims comes from here, from the per-timestep CSV the
runner wrote. Comfort is scored only during occupied hours, because PMV in an
empty room is not a comfort failure and counting it would flatter the agent.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import config


def load_run(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def _timestep_hours(df: pd.DataFrame) -> float:
    """Infer the reporting interval from the simulation clock."""
    if len(df) < 2:
        return 1.0
    deltas = df["sim_time_hours"].diff().dropna()
    positive = deltas[deltas > 0]
    if positive.empty:
        return 1.0
    return float(positive.median())


def compute(csv_path: Path, label: str) -> dict:
    df = load_run(csv_path)
    step_h = _timestep_hours(df)

    total_kwh = float(df["electricity_kwh"].sum())
    end_uses = {
        key.replace("_kwh", ""): float(df[key].sum())
        for key in ("cooling_kwh", "heating_kwh", "fans_kwh", "lights_kwh")
        if key in df.columns
    }

    # Demand: energy in a timestep divided by its duration gives average kW.
    demand_kw = df["electricity_kwh"] / step_h
    peak_kw = float(demand_kw.max())

    tariff = df["hour"].map(lambda h: config.grid_signal(int(h)).tariff)
    carbon = df["hour"].map(lambda h: config.grid_signal(int(h)).carbon_intensity)
    cost_usd = float((df["electricity_kwh"] * tariff).sum())
    carbon_kg = float((df["electricity_kwh"] * carbon).sum() / 1000.0)

    peak_mask = df["hour"].isin(list(config.PEAK_WINDOW_HOURS))
    peak_window_kwh = float(df.loc[peak_mask, "electricity_kwh"].sum())

    comfort = _comfort_metrics(df, step_h)

    return {
        "label": label,
        "source_csv": str(csv_path),
        "timesteps": int(len(df)),
        "timestep_hours": round(step_h, 4),
        "total_kwh": round(total_kwh, 3),
        "end_use_kwh": {k: round(v, 3) for k, v in end_uses.items()},
        "peak_demand_kw": round(peak_kw, 3),
        "peak_window_kwh": round(peak_window_kwh, 3),
        "cost_usd": round(cost_usd, 2),
        "carbon_kg": round(carbon_kg, 2),
        **comfort,
    }


def _comfort_metrics(df: pd.DataFrame, step_h: float) -> dict:
    """Occupied-hours PMV statistics, aggregated across the conditioned zones."""
    occupied_pmv: list[pd.Series] = []
    per_zone: dict[str, dict] = {}

    for zone in config.CONDITIONED_ZONES:
        pmv_col, occ_col = f"{zone}.pmv", f"{zone}.occupants"
        if pmv_col not in df.columns or occ_col not in df.columns:
            continue
        mask = df[occ_col] > config.COMFORT.occupancy_threshold
        pmv = df.loc[mask, pmv_col]
        if pmv.empty:
            continue
        occupied_pmv.append(pmv)
        outside = (pmv.abs() > config.COMFORT.pmv_target).sum()
        per_zone[zone] = {
            "occupied_hours": round(len(pmv) * step_h, 2),
            "mean_pmv": round(float(pmv.mean()), 3),
            "pmv_exceedance_hours": round(float(outside) * step_h, 2),
            "pct_hours_comfortable": round(100.0 * (1 - outside / len(pmv)), 2),
        }

    if not occupied_pmv:
        return {"comfort": {"note": "no occupied timesteps recorded"}}

    combined = pd.concat(occupied_pmv)
    outside = int((combined.abs() > config.COMFORT.pmv_target).sum())
    severe = int((combined.abs() > config.COMFORT.pmv_limit).sum())

    return {
        "comfort": {
            "occupied_zone_hours": round(len(combined) * step_h, 2),
            "mean_pmv": round(float(combined.mean()), 3),
            "min_pmv": round(float(combined.min()), 3),
            "max_pmv": round(float(combined.max()), 3),
            "pmv_exceedance_hours": round(outside * step_h, 2),
            "severe_exceedance_hours": round(severe * step_h, 2),
            "pct_hours_within_ashrae55": round(100.0 * (1 - outside / len(combined)), 2),
            "per_zone": per_zone,
        }
    }


def _pct_change(baseline: float, ai: float) -> float:
    if baseline == 0:
        return 0.0
    return round(100.0 * (baseline - ai) / baseline, 2)


def compare(baseline: dict, ai: dict) -> dict:
    """Baseline vs AI. Positive percentages mean the agent is winning."""
    b_comfort = baseline.get("comfort", {})
    a_comfort = ai.get("comfort", {})

    comfort_held = (
        a_comfort.get("pmv_exceedance_hours", 0.0)
        <= b_comfort.get("pmv_exceedance_hours", 0.0) + 1e-9
    )
    energy_saved = ai["total_kwh"] < baseline["total_kwh"]

    return {
        "energy": {
            "baseline_kwh": baseline["total_kwh"],
            "ai_kwh": ai["total_kwh"],
            "saved_kwh": round(baseline["total_kwh"] - ai["total_kwh"], 3),
            "reduction_pct": _pct_change(baseline["total_kwh"], ai["total_kwh"]),
        },
        "peak_demand": {
            "baseline_kw": baseline["peak_demand_kw"],
            "ai_kw": ai["peak_demand_kw"],
            "reduction_pct": _pct_change(
                baseline["peak_demand_kw"], ai["peak_demand_kw"]
            ),
        },
        "peak_window_energy": {
            "baseline_kwh": baseline["peak_window_kwh"],
            "ai_kwh": ai["peak_window_kwh"],
            "reduction_pct": _pct_change(
                baseline["peak_window_kwh"], ai["peak_window_kwh"]
            ),
        },
        "cost": {
            "baseline_usd": baseline["cost_usd"],
            "ai_usd": ai["cost_usd"],
            "reduction_pct": _pct_change(baseline["cost_usd"], ai["cost_usd"]),
        },
        "carbon": {
            "baseline_kg": baseline["carbon_kg"],
            "ai_kg": ai["carbon_kg"],
            "reduction_pct": _pct_change(baseline["carbon_kg"], ai["carbon_kg"]),
        },
        "comfort": {
            "baseline_pmv_exceedance_hours": b_comfort.get("pmv_exceedance_hours"),
            "ai_pmv_exceedance_hours": a_comfort.get("pmv_exceedance_hours"),
            "baseline_pct_within_ashrae55": b_comfort.get("pct_hours_within_ashrae55"),
            "ai_pct_within_ashrae55": a_comfort.get("pct_hours_within_ashrae55"),
            "comfort_maintained": comfort_held,
        },
        "verdict": {
            "energy_saved": energy_saved,
            "comfort_maintained": comfort_held,
            "passes": energy_saved and comfort_held,
        },
    }
