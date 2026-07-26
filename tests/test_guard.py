"""The guard is the only thing standing between an LLM and an uncomfortable
building, so it is tested against adversarial policies rather than plausible ones."""

from __future__ import annotations

import math

import pytest

from ecoloop import config
from ecoloop.agent.guard import Guard, baseline_setpoints
from ecoloop.sim.buses import Policy, Snapshot


def snapshot(*, occupants: float = 5.0, pmv: float = 0.0, hour: int = 12) -> Snapshot:
    return Snapshot(
        sim_time_hours=float(hour),
        day_of_year=200,
        hour=hour,
        month=7,
        day_of_month=18,
        zones={
            z: {"air_temp_c": 23.0, "rh_pct": 45.0, "occupants": occupants,
                "pmv": pmv, "ppd": 5.0}
            for z in config.CONDITIONED_ZONES
        },
        site={"outdoor_temp_c": 30.0, "solar_w_m2": 500.0},
        meters_kwh={"electricity_j": 1.0},
        setpoints={},
    )


def policy(**zone_setpoints) -> Policy:
    return Policy(
        zones={z: dict(zone_setpoints) for z in config.CONDITIONED_ZONES},
        source="llm",
    )


def test_occupied_setpoints_clamped_into_envelope():
    guard = Guard()
    # An agent chasing energy proposes a freezing, sweltering, useless building.
    result = guard.apply(policy(heat_sp_c=5.0, cool_sp_c=40.0), snapshot())
    b = config.COMFORT
    for sp in result.values():
        assert sp["heat_sp_c"] >= b.occupied_heat_min_c
        assert sp["cool_sp_c"] <= b.occupied_cool_max_c


def test_inverted_setpoints_get_a_deadband():
    """Heating above cooling would make the building heat and cool at once."""
    guard = Guard()
    result = guard.apply(policy(heat_sp_c=26.0, cool_sp_c=20.0), snapshot())
    for sp in result.values():
        assert sp["cool_sp_c"] - sp["heat_sp_c"] >= config.COMFORT.min_deadband_c - 1e-9


def test_nan_and_garbage_fall_back_to_baseline():
    guard = Guard()
    bad = Policy(
        zones={z: {"heat_sp_c": float("nan"), "cool_sp_c": float("inf")}
               for z in config.CONDITIONED_ZONES},
        source="llm",
    )
    result = guard.apply(bad, snapshot())
    for sp in result.values():
        assert math.isfinite(sp["heat_sp_c"]) and math.isfinite(sp["cool_sp_c"])
        assert sp["cool_sp_c"] - sp["heat_sp_c"] >= config.COMFORT.min_deadband_c - 1e-9


def test_missing_zones_fall_back_rather_than_going_uncontrolled():
    guard = Guard()
    partial = Policy(zones={"Core_ZN": {"heat_sp_c": 20.0, "cool_sp_c": 25.0}},
                     source="llm")
    result = guard.apply(partial, snapshot())
    assert set(result) == set(config.CONDITIONED_ZONES)
    expected = baseline_setpoints(occupied=True)
    assert result["Perimeter_ZN_1"]["heat_sp_c"] == expected["heat_sp_c"]


def test_no_policy_at_all_still_controls_the_building():
    """The first window, and any LLM outage, lands here."""
    guard = Guard()
    result = guard.apply(None, snapshot())
    expected = baseline_setpoints(occupied=True)
    assert all(sp == expected for sp in result.values())


def test_ramp_limit_caps_movement_per_timestep():
    guard = Guard()
    guard.apply(policy(heat_sp_c=21.0, cool_sp_c=24.0), snapshot())
    result = guard.apply(policy(heat_sp_c=19.0, cool_sp_c=26.0), snapshot())
    for sp in result.values():
        assert abs(sp["cool_sp_c"] - 24.0) <= config.COMFORT.max_ramp_c + 1e-9
        assert abs(sp["heat_sp_c"] - 21.0) <= config.COMFORT.max_ramp_c + 1e-9


def test_unoccupied_zones_allow_deep_setback():
    guard = Guard()
    result = guard.apply(policy(heat_sp_c=13.0, cool_sp_c=31.0),
                         snapshot(occupants=0.0))
    for sp in result.values():
        assert sp["heat_sp_c"] < config.COMFORT.occupied_heat_min_c
        assert sp["cool_sp_c"] > config.COMFORT.occupied_cool_max_c


def test_sustained_pmv_breach_trips_zone_back_to_baseline():
    guard = Guard()
    hot = snapshot(pmv=1.4)
    aggressive = policy(heat_sp_c=19.0, cool_sp_c=26.0)

    guard.apply(aggressive, hot)          # first breach: still trusts the agent
    result = guard.apply(aggressive, hot)  # second consecutive breach: trips

    expected = baseline_setpoints(occupied=True)
    assert result["Core_ZN"]["cool_sp_c"] == pytest.approx(expected["cool_sp_c"], abs=1.6)
    assert any(e.kind == "pmv_trip" for e in guard.events)


def test_single_pmv_excursion_does_not_trip():
    """Recovering from overnight setback briefly exceeds PMV; that is not a fault."""
    guard = Guard()
    guard.apply(policy(heat_sp_c=20.0, cool_sp_c=25.0), snapshot(pmv=1.2))
    assert "Core_ZN" not in guard.tripped


def test_unoccupied_pmv_is_not_a_comfort_failure():
    guard = Guard()
    guard.apply(policy(heat_sp_c=15.0, cool_sp_c=30.0),
                snapshot(occupants=0.0, pmv=2.5))
    guard.apply(policy(heat_sp_c=15.0, cool_sp_c=30.0),
                snapshot(occupants=0.0, pmv=2.5))
    assert not guard.tripped
