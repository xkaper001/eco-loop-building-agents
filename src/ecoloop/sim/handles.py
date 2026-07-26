"""Resolve EnergyPlus sensor/meter/actuator handles once, then reuse them.

Handle lookup is a string search through EnergyPlus internals. Doing it on every
timestep is wasteful, and -- more importantly -- a typo would surface as a silent
0.0 reading mid-run. Resolving everything up front means a bad name fails loudly
at startup with the list of valid alternatives, not quietly during the demo.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .. import config


class HandleResolutionError(RuntimeError):
    """Raised when a required handle cannot be resolved."""


@dataclass
class Handles:
    """Every handle the control loop needs, resolved against a live E+ state."""

    #: label -> {key -> handle}
    variables: dict[str, dict[str, int]] = field(default_factory=dict)
    #: label -> handle
    meters: dict[str, int] = field(default_factory=dict)
    #: zone -> {"heat": handle, "cool": handle}
    setpoints: dict[str, dict[str, int]] = field(default_factory=dict)
    #: schedule name -> handle
    schedules: dict[str, int] = field(default_factory=dict)


def request_variables(exchange, state) -> None:
    """Ask EnergyPlus to report our sensors. Must run *before* run_energyplus().

    Variables not named in the IDF's Output:Variable objects are not computed at
    all unless requested here, and their handles would resolve to -1.
    """
    for spec in config.SENSORS:
        for key in _keys_for(spec):
            exchange.request_variable(state, spec.variable, key)


def _keys_for(spec: config.SensorSpec) -> list[str]:
    if spec.scope == "zone":
        return list(config.CONDITIONED_ZONES)
    if spec.scope == "people":
        return [config.PEOPLE_OBJECTS[z] for z in config.CONDITIONED_ZONES]
    return ["Environment"]


def resolve(exchange, state) -> Handles:
    """Resolve every handle, raising with diagnostics if any is missing."""
    handles = Handles()
    missing: list[str] = []

    for spec in config.SENSORS:
        handles.variables[spec.label] = {}
        for key in _keys_for(spec):
            h = exchange.get_variable_handle(state, spec.variable, key)
            if h < 0:
                missing.append(f"variable {spec.variable!r} key={key!r}")
            handles.variables[spec.label][key] = h

    for label, meter in config.METERS.items():
        h = exchange.get_meter_handle(state, meter)
        if h < 0:
            missing.append(f"meter {meter!r}")
        handles.meters[label] = h

    for zone in config.CONDITIONED_ZONES:
        heat = exchange.get_actuator_handle(
            state, "Zone Temperature Control", "Heating Setpoint", zone
        )
        cool = exchange.get_actuator_handle(
            state, "Zone Temperature Control", "Cooling Setpoint", zone
        )
        if heat < 0:
            missing.append(f"actuator Zone Temperature Control/Heating Setpoint/{zone}")
        if cool < 0:
            missing.append(f"actuator Zone Temperature Control/Cooling Setpoint/{zone}")
        handles.setpoints[zone] = {"heat": heat, "cool": cool}

    for name in (config.LIGHTING_SCHEDULE, config.HVAC_AVAILABILITY_SCHEDULE):
        h = exchange.get_actuator_handle(state, "Schedule:Compact", "Schedule Value", name)
        if h < 0:
            missing.append(f"actuator Schedule:Compact/Schedule Value/{name}")
        handles.schedules[name] = h

    if missing:
        raise HandleResolutionError(
            "EnergyPlus handles could not be resolved:\n  "
            + "\n  ".join(missing)
            + "\n\nDump the valid names with "
            "exchange.list_available_api_data_csv(state) and correct config.py."
        )
    return handles


def read_snapshot(exchange, state, handles: Handles, applied_setpoints: dict):
    """Read every sensor and meter into a :class:`~ecoloop.sim.buses.Snapshot`."""
    from .buses import Snapshot

    zone_data: dict[str, dict[str, float]] = {}
    for zone in config.CONDITIONED_ZONES:
        people_key = config.PEOPLE_OBJECTS[zone]
        entry: dict[str, float] = {}
        for spec in config.SENSORS:
            if spec.scope == "zone":
                key = zone
            elif spec.scope == "people":
                key = people_key
            else:
                continue
            entry[spec.label] = exchange.get_variable_value(
                state, handles.variables[spec.label][key]
            )
        zone_data[zone] = entry

    site = {
        spec.label: exchange.get_variable_value(
            state, handles.variables[spec.label]["Environment"]
        )
        for spec in config.SENSORS
        if spec.scope == "site"
    }

    meters = {
        label: exchange.get_meter_value(state, h) / config.JOULES_PER_KWH
        for label, h in handles.meters.items()
    }

    return Snapshot(
        sim_time_hours=exchange.current_sim_time(state),
        day_of_year=exchange.day_of_year(state),
        month=exchange.month(state),
        day_of_month=exchange.day_of_month(state),
        hour=int(exchange.current_time(state)) % 24,
        zones=zone_data,
        site=site,
        meters_kwh=meters,
        setpoints={z: dict(v) for z, v in applied_setpoints.items()},
    )
