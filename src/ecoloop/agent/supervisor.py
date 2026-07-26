"""The agent thread, and the wiring that joins it to the simulation.

The supervisor waits on the :class:`~ecoloop.sim.buses.WindowGate`. When the
simulation reaches a control-window boundary it raises the gate; the supervisor
builds a fixed-size digest of the window just past, hands it to the LLM, and lets
the model publish a new policy through the same `set_zone_setpoints` tool an
external MCP client would call. It never touches an actuator itself.

The pacing is deliberate. EnergyPlus simulates four weeks in under two seconds,
thousands of times faster than any LLM can answer, so a supervisor that never
made the simulation wait would get two or three decisions into a run that had
already finished. The gate makes the simulation pause at window boundaries only,
and only for a bounded time.

Failure stays graceful at every level: a slow agent misses its deadline and the
previous policy carries over, a crashed supervisor still releases the gate, and
an unreachable endpoint drops the gate entirely so the guard controller runs the
simulation to completion on its own.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .. import config
from ..sim.buses import PolicyBus, Snapshot, StateBus, WindowGate
from ..sim.runner import SimulationRunner
from ..tools import building as building_tools
from ..tools import diagnostics  # noqa: F401  (registers its tools on import)
from ..tools.registry import REGISTRY
from . import prompts
from .llm import LLMAgent, LLMUnavailable


class Supervisor(threading.Thread):
    """Waits on the window gate and drives one LLM decision per control window."""

    def __init__(
        self,
        state_bus: StateBus,
        policy_bus: PolicyBus,
        agent: LLMAgent,
        gate: WindowGate,
        *,
        max_calls: int = config.MAX_LLM_CALLS_PER_RUN,
        verbose: bool = True,
    ) -> None:
        # `_stop` would shadow threading.Thread's own internals, so the flag is
        # named explicitly.
        super().__init__(name="ecoloop-supervisor", daemon=True)
        self.state_bus = state_bus
        self.policy_bus = policy_bus
        self.agent = agent
        self.gate = gate
        self.max_calls = max_calls
        self.verbose = verbose

        self._stop_event = threading.Event()
        self._history: list[Snapshot] = []
        self.window_index = 0
        self.decisions: list[dict] = []

    def stop(self) -> None:
        self._stop_event.set()
        self.gate.release()

    def run(self) -> None:
        last_seen_version = 0
        while not self._stop_event.is_set():
            # Keep a rolling history for the digest even between windows.
            snapshot, version = self.state_bus.get_versioned()
            if snapshot is not None and version != last_seen_version:
                last_seen_version = version
                self._history.append(snapshot)
                if len(self._history) > 64:
                    self._history = self._history[-64:]

            if not self.gate.await_request(poll_s=0.02):
                continue
            if self._stop_event.is_set():
                break

            snapshot = self.state_bus.get()
            if snapshot is None:
                self.gate.decision_ready()
                continue

            try:
                if self.agent.stats.calls < self.max_calls:
                    self._decide(snapshot)
            except Exception as exc:
                # A crashed supervisor must not strand the simulation waiting.
                # The record keeps the full shape: every consumer of the decision
                # log reads these keys positionally, and a short row here means a
                # KeyError downstream in the dashboard rather than a visible error.
                self.decisions.append(
                    self._decision_record(
                        snapshot,
                        latency_s=0.0,
                        ok=False,
                        error=f"{type(exc).__name__}: {exc}",
                        tool_calls=[],
                        policy=None,
                    )
                )
            finally:
                self.gate.decision_ready()

    #: Every key the decision log is expected to carry, in display order.
    DECISION_FIELDS = (
        "window", "sim_time_hours", "month", "day", "hour",
        "latency_s", "ok", "error", "tool_calls", "reasoning", "setpoints",
    )

    def _decision_record(
        self,
        snapshot: Snapshot | None,
        *,
        latency_s: float,
        ok: bool,
        error: str,
        tool_calls: list[str],
        policy,
    ) -> dict:
        """Build a decision-log row. Always the same keys, success or failure."""
        return {
            "window": self.window_index,
            "sim_time_hours": round(snapshot.sim_time_hours, 2) if snapshot else 0.0,
            "month": snapshot.month if snapshot else 0,
            "day": snapshot.day_of_month if snapshot else 0,
            "hour": snapshot.hour if snapshot else 0,
            "latency_s": round(latency_s, 3),
            "ok": ok,
            "error": error,
            "tool_calls": list(tool_calls),
            "reasoning": policy.reasoning if policy else "",
            "setpoints": policy.zones if policy else {},
        }

    def _decide(self, snapshot: Snapshot) -> None:
        self.window_index += 1
        guard = building_tools._CONTEXT.guard if building_tools._CONTEXT else None

        # The gate can fire before the polling loop has appended anything -- most
        # reliably on the very first window, which was consequently lost on every
        # run. The snapshot we were handed is history enough to decide from.
        history = self._history or [snapshot]
        digest = prompts.window_digest(
            history, guard.recent_events(5) if guard else []
        )
        grid = building_tools.get_grid_signal(snapshot.hour)

        record = self.agent.run_window(
            prompts.system_prompt(),
            prompts.user_message(digest, grid, self.window_index),
            REGISTRY,
            self.window_index,
            # The control loop needs exactly one tool. Sending the other six
            # schemas every window would spend most of the token budget on
            # capabilities the agent is told not to use.
            tool_names=["set_zone_setpoints"],
        )

        policy = self.policy_bus.get()
        self.decisions.append(
            self._decision_record(
                snapshot,
                latency_s=record.latency_s,
                ok=record.ok,
                error=record.error,
                tool_calls=record.tool_calls,
                policy=policy,
            )
        )

        if self.verbose:
            status = "ok " if record.ok else "FAIL"
            print(
                f"  [window {self.window_index:>3}] {snapshot.month:02d}-"
                f"{snapshot.day_of_month:02d} {snapshot.hour:02d}h  "
                f"{record.latency_s:5.2f}s  {status}  "
                f"{'->'.join(record.tool_calls) or record.error}",
                flush=True,
            )
        self._history = self._history[-8:]


def run_ai_simulation(
    idf_path: Path, *, offline: bool = False, verbose: bool = True
) -> dict:
    """Run the closed loop and write results/ai.csv.

    With ``offline=True`` no LLM is contacted and the deterministic guard runs
    alone. That path exists to prove the robustness claim: the simulation must
    complete identically whether or not the agent is reachable.
    """
    state_bus, policy_bus = StateBus(), PolicyBus()
    gate = WindowGate(timeout_s=config.AGENT_WINDOW_TIMEOUT_S)
    runner = SimulationRunner(
        idf_path,
        config.RESULTS_DIR / "eplus_ai",
        mode="ai",
        state_bus=state_bus,
        policy_bus=policy_bus,
        # Offline runs are never paced: with no agent to wait for, the gate
        # would only add latency.
        gate=None if offline else gate,
    )

    building_tools.bind_context(
        building_tools.BuildingContext(
            state_bus=state_bus, policy_bus=policy_bus, guard=runner.guard
        )
    )

    supervisor: Supervisor | None = None
    agent: LLMAgent | None = None

    if offline:
        print("  offline mode: no LLM, deterministic guard only")
    else:
        try:
            agent = LLMAgent()
            supervisor = Supervisor(state_bus, policy_bus, agent, gate, verbose=verbose)
            supervisor.start()
            print(f"  supervisor started ({agent.describe()}, "
                  f"{config.CONTROL_WINDOW_HOURS}h control window)")
        except LLMUnavailable as exc:
            # Not fatal: the guard alone still produces a valid, complete run.
            # Drop the gate too, or the simulation would wait on nobody.
            runner.gate = None
            print(f"  WARNING: {exc}\n  continuing with the guard controller alone")

    try:
        result = runner.run()
    finally:
        if supervisor is not None:
            supervisor.stop()
            supervisor.join(timeout=5.0)
        building_tools.bind_context(None)

    csv_path = runner.write_csv(config.RESULTS_DIR / "ai.csv")
    result["csv"] = str(csv_path)
    result["offline"] = offline

    if agent is not None:
        result["llm"] = agent.stats.as_dict()
        result["gate"] = gate.as_dict()
    if supervisor is not None:
        result["windows"] = supervisor.window_index
        decisions_path = config.RESULTS_DIR / "ai_decisions.json"
        decisions_path.write_text(json.dumps(supervisor.decisions, indent=2))
        result["decisions"] = str(decisions_path)

    guard_path = config.RESULTS_DIR / "ai_guard_events.json"
    guard_path.write_text(
        json.dumps([e.as_dict() for e in runner.guard.events], indent=2)
    )
    result["guard_events_log"] = str(guard_path)
    return result
