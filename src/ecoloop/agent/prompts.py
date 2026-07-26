"""Prompt construction.

Two properties matter more than wording here:

*Fixed size.* The window digest is built from aggregates and a six-point
downsample, never raw time series. A one-week run and a one-year run produce the
same number of prompt tokens, so latency and cost per call do not grow with the
horizon.

*Stable prefix.* The system prompt is a module-level constant and is sent
byte-identical on every call, so the provider's prompt cache can hit on it. Only
the trailing observation block changes between windows.
"""

from __future__ import annotations

import json
from statistics import mean

from .. import config
from ..sim.buses import Snapshot

SYSTEM_PROMPT = """You control HVAC setpoints for a 5-zone small office \
simulated in EnergyPlus. Every {window} simulated hours you set heating and \
cooling setpoints for: {zones}.

Priorities: (1) keep occupied zones at |PMV| <= {pmv_target}; (2) cut \
electricity, especially in the peak tariff/carbon window; (3) avoid abrupt swings.

What saves energy here:
- Unoccupied (occ=0): set back hard — heat {unocc_heat}, cool {unocc_cool}. This \
is the biggest single win, overnight and at weekends.
- Pre-cool to ~{precool} before the afternoon peak while power is cheap and \
clean, then raise cooling to ~{coast} and coast through the peak on thermal mass.
- Mild weather: widen the deadband and let zones drift rather than holding tight.
- Negative pmv means too cold — raise heating. Positive means too warm — lower \
cooling.

A deterministic guard clamps your setpoints to the comfort envelope (occupied \
heat {occ_heat}, cool {occ_cool}), enforces a {deadband} C minimum deadband, \
limits the rate of change, and reverts any zone that breaches comfort twice in a \
row. You cannot make the building unsafe, so propose what you believe is optimal, \
not what is timid.

Respond with exactly one set_zone_setpoints call. Do not call observation tools — \
the state you need is in the message."""


def system_prompt() -> str:
    b = config.COMFORT
    return SYSTEM_PROMPT.format(
        window=config.CONTROL_WINDOW_HOURS,
        zones=", ".join(config.CONDITIONED_ZONES),
        pmv_target=b.pmv_target,
        unocc_heat=f"{b.unoccupied_heat_min_c:.0f}-{b.unoccupied_heat_max_c:.0f}C",
        unocc_cool=f"{b.unoccupied_cool_min_c:.0f}-{b.unoccupied_cool_max_c:.0f}C",
        occ_heat=f"{b.occupied_heat_min_c:.0f}-{b.occupied_heat_max_c:.0f}C",
        occ_cool=f"{b.occupied_cool_min_c:.0f}-{b.occupied_cool_max_c:.0f}C",
        precool=f"{b.occupied_cool_min_c:.0f}C",
        coast=f"{b.occupied_cool_max_c:.0f}C",
        deadband=f"{b.min_deadband_c:.0f}",
    )


def _downsample(values: list[float], points: int = 6) -> list[float]:
    """Evenly spaced sample of a series -- shape without the volume."""
    if not values:
        return []
    if len(values) <= points:
        return [round(v, 2) for v in values]
    step = (len(values) - 1) / (points - 1)
    return [round(values[int(round(i * step))], 2) for i in range(points)]


def window_digest(history: list[Snapshot], guard_events: list[dict]) -> dict:
    """Compress a control window's worth of timesteps into a fixed-size summary."""
    if not history:
        return {"note": "no history yet"}

    latest = history[-1]
    zones: dict[str, dict] = {}

    for zone in config.CONDITIONED_ZONES:
        temps = [s.zones.get(zone, {}).get("air_temp_c", 0.0) for s in history]
        pmvs = [s.zones.get(zone, {}).get("pmv", 0.0) for s in history]
        occ = [s.zones.get(zone, {}).get("occupants", 0.0) for s in history]
        occupied_pmvs = [
            p for p, o in zip(pmvs, occ) if o > config.COMFORT.occupancy_threshold
        ]
        sp = latest.setpoints.get(zone, {})
        # A compact fixed-width row rather than nested JSON: the same facts at
        # roughly a third of the tokens, which matters because the provider's
        # tokens-per-minute limit -- not its speed -- is what paces a long run.
        zones[zone] = (
            f"T={temps[-1]:.1f} (range {min(temps):.1f}-{max(temps):.1f}), "
            f"occ={occ[-1]:.0f}/{max(occ):.0f}, "
            f"pmv={_fmt(mean(occupied_pmvs) if occupied_pmvs else None)}"
            f"/worst {_fmt(max(occupied_pmvs, key=abs) if occupied_pmvs else None)}, "
            f"sp={sp.get('heat_sp_c', '?')}-{sp.get('cool_sp_c', '?')}"
        )

    window_kwh = sum(s.meters_kwh.get("electricity_j", 0.0) for s in history)
    outdoor = [s.site.get("outdoor_temp_c", 0.0) for s in history]

    return {
        "when": f"{latest.month:02d}-{latest.day_of_month:02d} {latest.hour:02d}h",
        "outdoor_c": f"{outdoor[-1]:.1f} (range {min(outdoor):.1f}-{max(outdoor):.1f})",
        "window_kwh": round(window_kwh, 2),
        "zones": zones,
        "guard": [f"{e['zone']}: {e['kind']}" for e in guard_events[-3:]],
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}"


def user_message(digest: dict, grid: dict, window_index: int) -> str:
    # A digest with no zones means no usable history; ask for a safe opening
    # policy rather than raising and forfeiting the window.
    if not digest.get("zones"):
        return (
            f"Window {window_index}. The building has just started and no "
            "sensor history is available yet. Publish a sensible opening policy "
            "with set_zone_setpoints: comfort setpoints for occupied zones, "
            "setback for unoccupied ones."
        )

    current = grid["current"]
    upcoming = ", ".join(
        f"{g['hour']:02d}h {g['carbon_gco2_per_kwh']:.0f}g/"
        f"${g['tariff_usd_per_kwh']:.3f}{'*' if g['is_peak_window'] else ''}"
        for g in grid["next_4_hours"]
    )
    zone_lines = "\n".join(f"  {z}: {row}" for z, row in digest["zones"].items())
    guard_note = (
        f"\nGuard interventions: {'; '.join(digest['guard'])}"
        if digest["guard"] else ""
    )
    return (
        f"Window {window_index} — {digest['when']}. "
        f"Outdoor {digest['outdoor_c']} C. Last window used {digest['window_kwh']} kWh.\n"
        f"Zones (T=air temp C, occ=people now/peak, pmv=mean/worst, sp=heat-cool):\n"
        f"{zone_lines}\n"
        f"Grid now: {current['carbon_gco2_per_kwh']:.0f} gCO2/kWh, "
        f"${current['tariff_usd_per_kwh']:.3f}/kWh"
        f"{', PEAK WINDOW' if current['is_peak_window'] else ''}.\n"
        f"Next hours (* = peak): {upcoming}{guard_note}\n\n"
        "You have all the state you need above — do not call observation tools. "
        "Call set_zone_setpoints once with setpoints for all five zones."
    )
