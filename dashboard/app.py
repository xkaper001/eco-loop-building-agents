"""Streamlit dashboard: the live loop, and the baseline-vs-AI result.

Run with `streamlit run dashboard/app.py`. The Live loop tab tails the artefacts
the supervisor writes while a simulation is running, so it can be left open
during `ecoloop ai` to show data moving from EnergyPlus to the agent and control
actions coming back.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from ecoloop import config
from ecoloop.analysis import metrics

BASELINE_COLOR = "#2a78d6"
AI_COLOR = "#eb6834"

st.set_page_config(page_title="Eco-Loop Building Agents", layout="wide")


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None  # the supervisor may be mid-write


st.title("Eco-Loop Building Agents")
_llm = config.llm_settings()
st.caption(
    f"{_llm['model']} closing the loop around an EnergyPlus model of a DOE "
    "reference small office, Chicago TMY3."
)

tab_results, tab_live, tab_decisions = st.tabs(
    ["Savings", "Live loop", "Agent decisions"]
)

# --- savings -----------------------------------------------------------------

with tab_results:
    baseline_csv = config.RESULTS_DIR / "baseline.csv"
    ai_csv = config.RESULTS_DIR / "ai.csv"

    if not (baseline_csv.exists() and ai_csv.exists()):
        st.info("Run `ecoloop baseline` and `ecoloop ai`, then reload.")
    else:
        base_m = metrics.compute(baseline_csv, "baseline")
        ai_m = metrics.compute(ai_csv, "ai")
        cmp = metrics.compare(base_m, ai_m)

        cols = st.columns(5)
        cols[0].metric("Energy", f"{ai_m['total_kwh']:,.0f} kWh",
                       f"{cmp['energy']['reduction_pct']:+.1f}%", delta_color="inverse")
        cols[1].metric("Peak demand", f"{ai_m['peak_demand_kw']:,.1f} kW",
                       f"{cmp['peak_demand']['reduction_pct']:+.1f}%",
                       delta_color="inverse")
        cols[2].metric("Cost", f"${ai_m['cost_usd']:,.0f}",
                       f"{cmp['cost']['reduction_pct']:+.1f}%", delta_color="inverse")
        cols[3].metric("Carbon", f"{ai_m['carbon_kg']:,.0f} kg",
                       f"{cmp['carbon']['reduction_pct']:+.1f}%", delta_color="inverse")
        cols[4].metric(
            "Within ASHRAE 55",
            f"{cmp['comfort']['ai_pct_within_ashrae55']:.1f}%",
            f"{cmp['comfort']['ai_pct_within_ashrae55'] - cmp['comfort']['baseline_pct_within_ashrae55']:+.1f} pts",
        )

        base_df, ai_df = pd.read_csv(baseline_csv), pd.read_csv(ai_csv)
        cumulative = pd.DataFrame({
            "Baseline": base_df["electricity_kwh"].cumsum(),
            "AI closed loop": ai_df["electricity_kwh"].cumsum(),
        })
        st.subheader("Cumulative electricity (kWh)")
        st.line_chart(cumulative, color=[BASELINE_COLOR, AI_COLOR], height=340)

        step_h = base_m["timestep_hours"]
        profile = pd.DataFrame({
            "Baseline": base_df.groupby("hour")["electricity_kwh"].mean() / step_h,
            "AI closed loop": ai_df.groupby("hour")["electricity_kwh"].mean() / step_h,
        })
        st.subheader("Average demand by hour of day (kW)")
        st.line_chart(profile, color=[BASELINE_COLOR, AI_COLOR], height=320)

        with st.expander("Full comparison JSON"):
            st.json(cmp)

# --- live --------------------------------------------------------------------

with tab_live:
    st.caption("Leave this open while `ecoloop ai` runs, then press Refresh.")
    if st.button("Refresh", type="primary"):
        st.rerun()

    decisions = _read_json(config.RESULTS_DIR / "ai_decisions.json") or []
    guard_events = _read_json(config.RESULTS_DIR / "ai_guard_events.json") or []

    # Read defensively: the log may be mid-write, or come from an older run whose
    # rows had a different shape. A dashboard must never be the thing that breaks.
    latencies = [d.get("latency_s") for d in decisions]
    latencies = [v for v in latencies if isinstance(v, (int, float))]
    succeeded = [d for d in decisions if d.get("ok")]

    cols = st.columns(4)
    cols[0].metric("Control windows", len(decisions))
    cols[1].metric("Succeeded", f"{len(succeeded)}/{len(decisions)}" if decisions else "—")
    cols[2].metric(
        "Mean LLM latency",
        f"{sum(latencies) / len(latencies):.2f}s" if latencies else "—",
    )
    cols[3].metric("Guard interventions", len(guard_events))

    if decisions:
        latest = decisions[-1]
        st.subheader(
            f"Latest decision — window {latest.get('window', '?')}, "
            f"{latest.get('month', 0):02d}-{latest.get('day', 0):02d} "
            f"{latest.get('hour', 0):02d}:00"
        )
        if latest.get("error"):
            st.warning(f"Last window reported: {latest['error']}")
        st.write(latest.get("reasoning") or "_no reasoning recorded_")
        if latest.get("setpoints"):
            st.dataframe(
                pd.DataFrame(latest["setpoints"]).T.rename(
                    columns={"heat_sp_c": "Heating °C", "cool_sp_c": "Cooling °C"}
                ),
                use_container_width=True,
            )

        if latencies:
            st.subheader("LLM latency per window (s)")
            st.line_chart(
                pd.DataFrame({"latency_s": latencies}), color=[AI_COLOR], height=220
            )

    ai_csv = config.RESULTS_DIR / "ai.csv"
    if ai_csv.exists():
        df = pd.read_csv(ai_csv).tail(288)
        st.subheader("Core zone: temperature vs agent setpoints (last 48h)")
        st.line_chart(
            df.set_index("sim_time_hours")[
                ["Core_ZN.air_temp_c", "Core_ZN.heat_sp_c",
                 "Core_ZN.cool_sp_c", "outdoor_temp_c"]
            ],
            height=340,
        )

# --- decisions ---------------------------------------------------------------

with tab_decisions:
    decisions = _read_json(config.RESULTS_DIR / "ai_decisions.json")
    if not decisions:
        st.info("No decision log yet. Run `ecoloop ai`.")
    else:
        frame = pd.DataFrame(decisions)
        wanted = ["window", "month", "day", "hour", "latency_s", "ok",
                  "tool_calls", "reasoning", "error"]
        st.dataframe(
            frame[[c for c in wanted if c in frame.columns]],
            use_container_width=True,
            height=560,
        )
        guard_events = _read_json(config.RESULTS_DIR / "ai_guard_events.json") or []
        if guard_events:
            st.subheader("Safety guard interventions")
            st.dataframe(pd.DataFrame(guard_events), use_container_width=True)
