"""Tools the agent uses to observe the building and act on it.

The state these tools read is the live simulation's, bound at run start by
:func:`bind_context`. Outside a run they fall back to the last written CSV, so an
MCP client can still inspect the building without a simulation in flight.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .. import config
from ..sim.buses import Policy, PolicyBus, Snapshot, StateBus
from .registry import tool


@dataclass
class BuildingContext:
    """Handles onto the running simulation, injected by the supervisor."""

    state_bus: StateBus
    policy_bus: PolicyBus
    guard: Any = None


_CONTEXT: BuildingContext | None = None


def bind_context(ctx: BuildingContext | None) -> None:
    global _CONTEXT
    _CONTEXT = ctx


def _require_context() -> BuildingContext:
    if _CONTEXT is None:
        raise RuntimeError(
            "No simulation is attached. Start one with `ecoloop ai`, or use "
            "get_building_info for static model details."
        )
    return _CONTEXT


def _summarize_zone(values: dict[str, float]) -> dict[str, float]:
    return {
        "air_temp_c": round(values.get("air_temp_c", 0.0), 2),
        "rh_pct": round(values.get("rh_pct", 0.0), 1),
        "occupants": round(values.get("occupants", 0.0), 2),
        "pmv": round(values.get("pmv", 0.0), 3),
        "ppd_pct": round(values.get("ppd", 0.0), 1),
    }


# --- observation -------------------------------------------------------------


@tool(
    name="get_building_state",
    description=(
        "Read the live building state: per-zone air temperature, humidity, "
        "occupancy, Fanger PMV/PPD comfort, current setpoints, outdoor conditions, "
        "and instantaneous electricity use. Call this before deciding setpoints."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def get_building_state() -> dict:
    ctx = _require_context()
    snapshot: Snapshot | None = ctx.state_bus.get()
    if snapshot is None:
        return {"error": "the simulation has not produced a timestep yet"}

    return {
        "clock": {
            "month": snapshot.month,
            "day": snapshot.day_of_month,
            "hour": snapshot.hour,
            "sim_hours_elapsed": round(snapshot.sim_time_hours, 1),
        },
        "outdoor": {
            "temp_c": round(snapshot.site.get("outdoor_temp_c", 0.0), 2),
            "direct_solar_w_m2": round(snapshot.site.get("solar_w_m2", 0.0), 1),
        },
        "zones": {
            zone: {
                **_summarize_zone(values),
                "heat_sp_c": snapshot.setpoints.get(zone, {}).get("heat_sp_c"),
                "cool_sp_c": snapshot.setpoints.get(zone, {}).get("cool_sp_c"),
            }
            for zone, values in snapshot.zones.items()
        },
        "power_kwh_this_timestep": {
            k.replace("_j", ""): round(v, 4) for k, v in snapshot.meters_kwh.items()
        },
        "guard_events": ctx.guard.recent_events(6) if ctx.guard else [],
    }


@tool(
    name="get_grid_signal",
    description=(
        "Get the electricity grid context for an hour of the day: marginal carbon "
        "intensity in gCO2/kWh, the time-of-use tariff in USD/kWh, and whether the "
        "hour falls inside the utility peak-demand window. Use it to decide when to "
        "pre-cool, coast, or set back."
    ),
    parameters={
        "type": "object",
        "properties": {
            "hour": {
                "type": "integer",
                "description": "Hour of day 0-23. Omit for the current simulation hour.",
            }
        },
        "required": [],
    },
)
def get_grid_signal(hour: int | None = None) -> dict:
    if hour is None:
        ctx = _require_context()
        snapshot = ctx.state_bus.get()
        hour = snapshot.hour if snapshot else 0
    current = config.grid_signal(int(hour)).as_dict()
    horizon = [config.grid_signal((int(hour) + i) % 24).as_dict() for i in range(1, 5)]
    return {"current": current, "next_4_hours": horizon}


@tool(
    name="get_building_info",
    description=(
        "Static facts about the model: zone names, the comfort envelope the safety "
        "guard enforces, and the setpoint limits any proposal will be clamped to."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def get_building_info() -> dict:
    b = config.COMFORT
    return {
        "model": "DOE Reference Small Office (New2004), Chicago TMY3",
        "conditioned_zones": list(config.CONDITIONED_ZONES),
        "control_window_hours": config.CONTROL_WINDOW_HOURS,
        "guard_envelope_c": {
            "occupied": {
                "heating_setpoint": [b.occupied_heat_min_c, b.occupied_heat_max_c],
                "cooling_setpoint": [b.occupied_cool_min_c, b.occupied_cool_max_c],
            },
            "unoccupied": {
                "heating_setpoint": [b.unoccupied_heat_min_c, b.unoccupied_heat_max_c],
                "cooling_setpoint": [b.unoccupied_cool_min_c, b.unoccupied_cool_max_c],
            },
            "min_deadband_c": b.min_deadband_c,
            "max_change_per_window_c": b.max_ramp_c,
        },
        "comfort_target": f"|PMV| <= {b.pmv_target} during occupied hours (ASHRAE 55)",
        "baseline_setpoints_c": {
            "occupied": [config.BASELINE_HEAT_SP_C, config.BASELINE_COOL_SP_C],
            "unoccupied": [
                config.BASELINE_UNOCC_HEAT_SP_C,
                config.BASELINE_UNOCC_COOL_SP_C,
            ],
        },
    }


# --- action ------------------------------------------------------------------


@tool(
    name="set_zone_setpoints",
    description=(
        "Publish new heating and cooling setpoints into the running simulation. "
        "Zones you omit keep their current policy. Values are clamped by the safety "
        "guard, so proposals outside the comfort envelope are corrected rather than "
        "rejected -- check the returned 'applied' values to see what actually took "
        "effect."
    ),
    parameters={
        "type": "object",
        "properties": {
            "zones": {
                "type": "object",
                "description": (
                    "Map of zone name to {\"heat_sp_c\": number, \"cool_sp_c\": number} "
                    "in degrees Celsius."
                ),
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "heat_sp_c": {"type": "number"},
                        "cool_sp_c": {"type": "number"},
                    },
                },
            },
            "reasoning": {
                "type": "string",
                "description": "One sentence on why these setpoints, for the audit log.",
            },
            "lighting_scale": {
                "type": "number",
                "description": "Lighting power multiplier 0.5-1.0. Defaults to 1.0.",
            },
        },
        "required": ["zones", "reasoning"],
    },
)
def set_zone_setpoints(
    zones: dict, reasoning: str = "", lighting_scale: float = 1.0
) -> dict:
    ctx = _require_context()
    if isinstance(zones, str):
        zones = json.loads(zones)

    unknown = [z for z in zones if z not in config.CONDITIONED_ZONES]
    if unknown:
        return {
            "error": f"unknown zones: {unknown}",
            "valid_zones": list(config.CONDITIONED_ZONES),
        }

    cleaned: dict[str, dict[str, float]] = {}
    for zone, sp in zones.items():
        if not isinstance(sp, dict):
            return {"error": f"zone {zone!r} must map to an object with setpoints"}
        try:
            cleaned[zone] = {
                "heat_sp_c": float(sp["heat_sp_c"]),
                "cool_sp_c": float(sp["cool_sp_c"]),
            }
        except (KeyError, TypeError, ValueError):
            return {
                "error": f"zone {zone!r} needs numeric heat_sp_c and cool_sp_c",
                "received": sp,
            }

    snapshot, version = ctx.state_bus.get_versioned()
    policy = Policy(
        zones=cleaned,
        lighting_scale=float(lighting_scale),
        reasoning=reasoning,
        issued_at_hours=snapshot.sim_time_hours if snapshot else 0.0,
        issued_at_version=version,
        source="llm",
    )
    ctx.policy_bus.publish(policy)

    # Show the agent what the guard will actually do with its numbers.
    applied = {}
    if ctx.guard is not None and snapshot is not None:
        for zone, sp in cleaned.items():
            occupied = ctx.guard.is_occupied(snapshot, zone)
            envelope = ctx.guard._clamp_envelope(dict(sp), occupied, zone, snapshot)
            applied[zone] = envelope

    return {
        "status": "published",
        "requested": cleaned,
        "applied_after_guard": applied,
        "note": "Setpoints take effect on the next simulation timestep.",
    }
