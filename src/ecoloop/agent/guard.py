"""Deterministic safety layer. Runs every timestep; owns thermal comfort.

The LLM proposes, the guard disposes. Every policy -- whether authored by the
model, stale from a previous window, or absent entirely -- passes through
:meth:`Guard.apply` before it reaches an actuator.

This split is what makes the agent safe to be adventurous. The model can chase
carbon and tariff signals aggressively because it is structurally incapable of
producing a setpoint that violates the comfort envelope, and because an LLM
outage degrades to baseline scheduling rather than to an uncontrolled building.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .. import config
from ..sim.buses import Policy, Snapshot


def baseline_setpoints(occupied: bool) -> dict[str, float]:
    """Standard rule-based schedule -- the comparison baseline and the fallback."""
    if occupied:
        return {
            "heat_sp_c": config.BASELINE_HEAT_SP_C,
            "cool_sp_c": config.BASELINE_COOL_SP_C,
        }
    return {
        "heat_sp_c": config.BASELINE_UNOCC_HEAT_SP_C,
        "cool_sp_c": config.BASELINE_UNOCC_COOL_SP_C,
    }


def _finite(value: float, fallback: float) -> float:
    """Coerce NaN/inf/non-numeric from the model into a safe number."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return fallback
    return v if math.isfinite(v) else fallback


@dataclass
class GuardEvent:
    """A record of the guard overriding the agent, fed back into the next prompt."""

    sim_time_hours: float
    zone: str
    kind: str
    detail: str

    def as_dict(self) -> dict:
        return {
            "sim_time_hours": round(self.sim_time_hours, 2),
            "zone": self.zone,
            "kind": self.kind,
            "detail": self.detail,
        }


@dataclass
class Guard:
    """Clamps, ramp-limits, and comfort-trips every policy before actuation."""

    bounds: config.ComfortBounds = field(default_factory=lambda: config.COMFORT)
    #: Last setpoints actually written, per zone -- the anchor for ramp limiting.
    last_applied: dict[str, dict[str, float]] = field(default_factory=dict)
    #: Consecutive timesteps each zone has been outside the PMV limit.
    _pmv_breach_streak: dict[str, int] = field(default_factory=dict)
    events: list[GuardEvent] = field(default_factory=list)
    #: Zones currently tripped back to baseline by a PMV breach.
    tripped: set[str] = field(default_factory=set)

    def is_occupied(self, snapshot: Snapshot, zone: str) -> bool:
        occ = snapshot.zones.get(zone, {}).get("occupants", 0.0)
        return occ > self.bounds.occupancy_threshold

    def apply(self, policy: Policy | None, snapshot: Snapshot) -> dict[str, dict[str, float]]:
        """Return the setpoints to actuate this timestep, for every zone.

        Order matters: comfort trips beat the policy, the occupancy envelope beats
        the model's numbers, the deadband beats the envelope, and the ramp limit
        applies last so no single step can jump more than `max_ramp_c`.
        """
        result: dict[str, dict[str, float]] = {}

        for zone in config.CONDITIONED_ZONES:
            occupied = self.is_occupied(snapshot, zone)
            fallback = baseline_setpoints(occupied)

            tripped = self._update_pmv_trip(snapshot, zone)

            if tripped or policy is None or zone not in policy.zones:
                proposed = dict(fallback)
            else:
                requested = policy.zones[zone]
                proposed = {
                    "heat_sp_c": _finite(
                        requested.get("heat_sp_c"), fallback["heat_sp_c"]
                    ),
                    "cool_sp_c": _finite(
                        requested.get("cool_sp_c"), fallback["cool_sp_c"]
                    ),
                }

            clamped = self._clamp_envelope(proposed, occupied, zone, snapshot)
            limited = self._limit_ramp(clamped, zone)
            self.last_applied[zone] = limited
            result[zone] = limited

        return result

    # --- individual rules ----------------------------------------------------

    def _update_pmv_trip(self, snapshot: Snapshot, zone: str) -> bool:
        """Track PMV breaches; trip a zone to baseline after a sustained breach.

        A single-timestep excursion is normal during recovery from setback, so a
        trip requires `pmv_breach_timesteps` consecutive breaches. The trip clears
        as soon as comfort is restored.
        """
        zone_state = snapshot.zones.get(zone, {})
        if not self.is_occupied(snapshot, zone):
            self._pmv_breach_streak[zone] = 0
            self.tripped.discard(zone)
            return False

        pmv = zone_state.get("pmv", 0.0)
        if abs(pmv) > self.bounds.pmv_limit:
            streak = self._pmv_breach_streak.get(zone, 0) + 1
            self._pmv_breach_streak[zone] = streak
            if streak >= self.bounds.pmv_breach_timesteps:
                if zone not in self.tripped:
                    self.tripped.add(zone)
                    self._record(
                        snapshot, zone, "pmv_trip",
                        f"PMV {pmv:+.2f} exceeded +/-{self.bounds.pmv_limit} for "
                        f"{streak} timesteps; reverted to baseline setpoints",
                    )
                return True
            return zone in self.tripped

        self._pmv_breach_streak[zone] = 0
        if zone in self.tripped:
            self.tripped.discard(zone)
            self._record(snapshot, zone, "pmv_recovered", f"PMV back to {pmv:+.2f}")
        return False

    def _clamp_envelope(
        self, sp: dict[str, float], occupied: bool, zone: str, snapshot: Snapshot
    ) -> dict[str, float]:
        b = self.bounds
        if occupied:
            heat_lo, heat_hi = b.occupied_heat_min_c, b.occupied_heat_max_c
            cool_lo, cool_hi = b.occupied_cool_min_c, b.occupied_cool_max_c
        else:
            heat_lo, heat_hi = b.unoccupied_heat_min_c, b.unoccupied_heat_max_c
            cool_lo, cool_hi = b.unoccupied_cool_min_c, b.unoccupied_cool_max_c

        heat = min(max(sp["heat_sp_c"], heat_lo), heat_hi)
        cool = min(max(sp["cool_sp_c"], cool_lo), cool_hi)

        if heat != sp["heat_sp_c"] or cool != sp["cool_sp_c"]:
            self._record(
                snapshot, zone, "envelope_clamp",
                f"requested {sp['heat_sp_c']:.1f}/{sp['cool_sp_c']:.1f} -> "
                f"{heat:.1f}/{cool:.1f} ({'occupied' if occupied else 'unoccupied'})",
            )

        # Never allow simultaneous heating and cooling: widen by pushing heating down.
        if cool - heat < b.min_deadband_c:
            heat = cool - b.min_deadband_c
            self._record(
                snapshot, zone, "deadband_widen",
                f"heating setpoint lowered to {heat:.1f} to hold a "
                f"{b.min_deadband_c:.1f}C deadband",
            )
        return {"heat_sp_c": round(heat, 2), "cool_sp_c": round(cool, 2)}

    def _limit_ramp(self, sp: dict[str, float], zone: str) -> dict[str, float]:
        """Cap per-timestep setpoint movement to avoid demand spikes."""
        prev = self.last_applied.get(zone)
        if prev is None:
            return sp
        max_ramp = self.bounds.max_ramp_c
        out = {}
        for key in ("heat_sp_c", "cool_sp_c"):
            delta = sp[key] - prev[key]
            if delta > max_ramp:
                out[key] = round(prev[key] + max_ramp, 2)
            elif delta < -max_ramp:
                out[key] = round(prev[key] - max_ramp, 2)
            else:
                out[key] = sp[key]
        return out

    def _record(self, snapshot: Snapshot, zone: str, kind: str, detail: str) -> None:
        # Bound the log so a pathological run cannot exhaust memory.
        if len(self.events) < 5000:
            self.events.append(
                GuardEvent(snapshot.sim_time_hours, zone, kind, detail)
            )

    def recent_events(self, limit: int = 8) -> list[dict]:
        return [e.as_dict() for e in self.events[-limit:]]


def baseline_policy(snapshot: Snapshot) -> Policy:
    """The rule-based schedule expressed as a Policy, for the baseline run."""
    zones = {}
    for zone in config.CONDITIONED_ZONES:
        occ = snapshot.zones.get(zone, {}).get("occupants", 0.0)
        zones[zone] = baseline_setpoints(occ > config.COMFORT.occupancy_threshold)
    return Policy(
        zones=zones,
        lighting_scale=1.0,
        reasoning="Static rule-based schedule",
        issued_at_hours=snapshot.sim_time_hours,
        source="baseline",
    )
