"""EnergyPlus lifecycle and the closed-loop callback.

One callback drives everything. On each zone timestep it:

  1. reads every sensor and meter into a Snapshot,
  2. publishes that Snapshot for the agent thread,
  3. takes whatever Policy was last published (without ever waiting),
  4. runs it through the deterministic Guard,
  5. writes the resulting setpoints straight back into the running simulation.

Step 5 is the forward injection the brief asks for: setpoints land in the active
EnergyPlus instance mid-run, not in a rewritten IDF for some later re-run.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .. import config
from ..agent.guard import Guard, baseline_policy
from . import handles as handles_mod
from .buses import Policy, PolicyBus, Snapshot, StateBus, WindowGate


@dataclass
class RunStats:
    """Instrumentation for the robustness claim -- callback cost, stalls, coverage."""

    timesteps: int = 0
    #: Time spent in our own control code, excluding any wait on the agent.
    callback_time_s: float = 0.0
    max_callback_ms: float = 0.0
    policies_applied: int = 0
    llm_policies_seen: int = 0
    stale_policy_expiries: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        mean_ms = (self.callback_time_s / self.timesteps * 1000) if self.timesteps else 0.0
        return {
            "timesteps": self.timesteps,
            "mean_control_ms": round(mean_ms, 3),
            "max_control_ms": round(self.max_callback_ms, 3),
            "total_control_s": round(self.callback_time_s, 2),
            "llm_policies_applied": self.llm_policies_seen,
            "stale_policy_expiries": self.stale_policy_expiries,
            "errors": self.errors,
        }


class SimulationRunner:
    """Runs one EnergyPlus simulation with a control loop attached."""

    def __init__(
        self,
        idf_path: Path,
        output_dir: Path,
        *,
        mode: str = "baseline",
        state_bus: StateBus | None = None,
        policy_bus: PolicyBus | None = None,
        on_timestep: Callable[[Snapshot, dict], None] | None = None,
        weather: Path | None = None,
        gate: WindowGate | None = None,
        window_hours: float = config.CONTROL_WINDOW_HOURS,
    ) -> None:
        self.idf_path = Path(idf_path)
        self.output_dir = Path(output_dir)
        self.weather = Path(weather or config.WEATHER_EPW)
        self.mode = mode
        self.state_bus = state_bus or StateBus()
        self.policy_bus = policy_bus or PolicyBus()
        self.on_timestep = on_timestep
        #: When set, the simulation pauses at each window boundary for the agent.
        self.gate = gate
        self.window_hours = window_hours
        self._window_steps = max(1, int(window_hours * config.TIMESTEPS_PER_HOUR))
        self._steps_since_window = 0
        # A policy survives about one and a half control windows without a
        # refresh before the baseline schedule takes back over.
        self._max_policy_age_steps = int(
            window_hours * config.TIMESTEPS_PER_HOUR * 1.5
        )

        self.guard = Guard()
        self.stats = RunStats()
        self.rows: list[dict] = []

        self._handles: handles_mod.Handles | None = None
        self._applied: dict[str, dict[str, float]] = {}
        self._last_policy_version = 0

    # --- callback ------------------------------------------------------------

    def _callback(self, state) -> None:
        started = time.perf_counter()
        waited_before = self.gate.total_wait_s if self.gate else 0.0
        try:
            self._step(state)
        except Exception as exc:  # never let a control bug kill the simulation
            msg = f"{type(exc).__name__}: {exc}"
            if msg not in self.stats.errors:
                self.stats.errors.append(msg)
        finally:
            waited = (self.gate.total_wait_s - waited_before) if self.gate else 0.0
            elapsed = time.perf_counter() - started - waited
            self.stats.callback_time_s += elapsed
            self.stats.max_callback_ms = max(self.stats.max_callback_ms, elapsed * 1000)

    def _step(self, state) -> None:
        ex = self.api.exchange
        if not ex.api_data_fully_ready(state):
            return
        if self._handles is None:
            self._handles = handles_mod.resolve(ex, state)
        if ex.warmup_flag(state):
            return

        snapshot = handles_mod.read_snapshot(ex, state, self._handles, self._applied)
        self.state_bus.publish(snapshot)

        if self.gate is not None:
            self._maybe_await_agent(snapshot)

        if self.mode == "baseline":
            policy = baseline_policy(snapshot)
        else:
            # Never blocks: whatever the agent last published, or None on the
            # very first window before the first LLM response has landed.
            policy, version = self.policy_bus.get_versioned()
            if version != self._last_policy_version:
                self._last_policy_version = version
                if policy is not None and policy.source == "llm":
                    self.stats.llm_policies_seen += 1

            # Expire stale policies. Holding the last decision indefinitely is
            # fine for a few timesteps, but if the agent goes away for good the
            # building would run a January strategy through July. Past the
            # deadline we fall back to the baseline schedule, which is at least
            # seasonally correct.
            if policy is not None:
                age = self.state_bus.version - policy.issued_at_version
                if age > self._max_policy_age_steps:
                    if policy.source == "llm":
                        self.stats.stale_policy_expiries += 1
                    policy = None

        setpoints = self.guard.apply(policy, snapshot)
        self._write_setpoints(ex, state, setpoints)

        if policy is not None and policy.lighting_scale != 1.0:
            ex.set_actuator_value(
                state,
                self._handles.schedules[config.LIGHTING_SCHEDULE],
                max(0.0, min(1.0, policy.lighting_scale))
                * self._baseline_lighting(snapshot),
            )

        self._applied = setpoints
        self.stats.timesteps += 1
        self.stats.policies_applied += 1
        self._record_row(snapshot, setpoints, policy)

        if self.on_timestep is not None:
            self.on_timestep(snapshot, setpoints)

    def _maybe_await_agent(self, snapshot: Snapshot) -> None:
        """At a window boundary, give the agent a bounded chance to decide.

        Windows are counted in timesteps, not read off the simulation clock.
        EnergyPlus restarts `current_sim_time` at zero for every RunPeriod, so a
        deadline held as an absolute clock value is never reached again after the
        first environment ends -- which silently switched the agent off for three
        of our four design weeks while the run still looked healthy.

        The wait is deliberately excluded from the callback timing statistics: it
        measures the agent's latency, not the cost of the control code, and
        conflating the two would make the loop look far heavier than it is.
        """
        self._steps_since_window += 1
        if self._steps_since_window < self._window_steps:
            return
        self._steps_since_window = 0
        self.gate.request_decision()

    def _baseline_lighting(self, snapshot: Snapshot) -> float:
        """Lighting fraction implied by occupancy, so dimming stays proportional."""
        occupied = any(
            z.get("occupants", 0.0) > config.COMFORT.occupancy_threshold
            for z in snapshot.zones.values()
        )
        return 0.9 if occupied else 0.1

    def _write_setpoints(self, ex, state, setpoints: dict[str, dict[str, float]]) -> None:
        for zone, sp in setpoints.items():
            h = self._handles.setpoints[zone]
            ex.set_actuator_value(state, h["heat"], sp["heat_sp_c"])
            ex.set_actuator_value(state, h["cool"], sp["cool_sp_c"])

    def _record_row(
        self, snapshot: Snapshot, setpoints: dict, policy: Policy | None
    ) -> None:
        row: dict = {
            "sim_time_hours": round(snapshot.sim_time_hours, 4),
            "day_of_year": snapshot.day_of_year,
            "month": snapshot.month,
            "day": snapshot.day_of_month,
            "hour": snapshot.hour,
            "outdoor_temp_c": round(snapshot.site.get("outdoor_temp_c", 0.0), 3),
            "solar_w_m2": round(snapshot.site.get("solar_w_m2", 0.0), 2),
            "policy_source": policy.source if policy else "none",
        }
        for label, kwh in snapshot.meters_kwh.items():
            row[label.replace("_j", "_kwh")] = round(kwh, 6)
        for zone, values in snapshot.zones.items():
            for label, value in values.items():
                row[f"{zone}.{label}"] = round(value, 4)
            row[f"{zone}.heat_sp_c"] = setpoints[zone]["heat_sp_c"]
            row[f"{zone}.cool_sp_c"] = setpoints[zone]["cool_sp_c"]
        self.rows.append(row)

    # --- lifecycle -----------------------------------------------------------

    def run(self) -> dict:
        config.bootstrap_pyenergyplus()
        from pyenergyplus.api import EnergyPlusAPI

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.api = EnergyPlusAPI()
        state = self.api.state_manager.new_state()

        handles_mod.request_variables(self.api.exchange, state)
        self.api.runtime.callback_end_zone_timestep_after_zone_reporting(
            state, self._callback
        )
        self.api.runtime.set_console_output_status(state, False)

        wall_start = time.perf_counter()
        exit_code = self.api.runtime.run_energyplus(
            state,
            ["-d", str(self.output_dir), "-w", str(self.weather), str(self.idf_path)],
        )
        wall_s = time.perf_counter() - wall_start
        self.api.state_manager.delete_state(state)

        return {
            "mode": self.mode,
            "exit_code": exit_code,
            "wall_seconds": round(wall_s, 2),
            "idf": str(self.idf_path),
            "stats": self.stats.as_dict(),
            "guard_events": len(self.guard.events),
        }

    def write_csv(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.rows:
            raise RuntimeError(
                "No timesteps were recorded -- the simulation produced no usable "
                "output. Check eplusout.err in the run directory."
            )
        fieldnames = list(self.rows[0].keys())
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)
        return path
