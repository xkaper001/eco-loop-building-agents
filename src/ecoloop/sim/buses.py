"""Lock-guarded latest-value cells connecting the EnergyPlus thread to the agent thread.

EnergyPlus runtime callbacks execute synchronously on the simulation thread. If a
callback blocked on a network round-trip to the LLM, the simulation would stall on
every control window. Instead the callback only ever *publishes* a snapshot and
*reads* whatever policy was last published -- never waiting on either.

The consequence is that a slow, failing, or rate-limited LLM degrades to "the
previous policy stays in force" rather than to a stalled or crashed simulation.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Snapshot:
    """One timestep of building state, published by the simulation thread."""

    sim_time_hours: float
    day_of_year: int
    hour: int
    month: int
    day_of_month: int
    zones: dict[str, dict[str, float]] = field(default_factory=dict)
    site: dict[str, float] = field(default_factory=dict)
    meters_kwh: dict[str, float] = field(default_factory=dict)
    setpoints: dict[str, dict[str, float]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sim_time_hours": round(self.sim_time_hours, 3),
            "day_of_year": self.day_of_year,
            "month": self.month,
            "day_of_month": self.day_of_month,
            "hour": self.hour,
            "zones": self.zones,
            "site": self.site,
            "meters_kwh": self.meters_kwh,
            "setpoints": self.setpoints,
        }


@dataclass
class Policy:
    """A supervisory control decision. The only thing the LLM is allowed to emit."""

    #: zone name -> {"heat_sp_c": float, "cool_sp_c": float}
    zones: dict[str, dict[str, float]]
    lighting_scale: float = 1.0
    reasoning: str = ""
    #: Simulation hour at which this policy was published.
    issued_at_hours: float = 0.0
    #: StateBus version when published. Unlike the simulation clock, this counts
    #: monotonically across the whole run, so it survives RunPeriod rollovers and
    #: gives a reliable measure of how stale a policy has become.
    issued_at_version: int = 0
    #: "llm", "guard-fallback", or "baseline".
    source: str = "baseline"

    def as_dict(self) -> dict[str, Any]:
        return {
            "zones": self.zones,
            "lighting_scale": self.lighting_scale,
            "reasoning": self.reasoning,
            "issued_at_hours": round(self.issued_at_hours, 3),
            "source": self.source,
        }


class LatestValue:
    """A thread-safe single-slot mailbox. Readers never block on writers' work."""

    def __init__(self, initial: Any = None) -> None:
        self._lock = threading.Lock()
        self._value = initial
        self._version = 0

    def publish(self, value: Any) -> int:
        with self._lock:
            self._value = value
            self._version += 1
            return self._version

    def get(self) -> Any:
        with self._lock:
            return self._value

    def get_versioned(self) -> tuple[Any, int]:
        with self._lock:
            return self._value, self._version

    @property
    def version(self) -> int:
        with self._lock:
            return self._version


class StateBus(LatestValue):
    """Simulation thread -> agent thread. Carries the newest :class:`Snapshot`."""


class PolicyBus(LatestValue):
    """Agent thread -> simulation thread. Carries the newest :class:`Policy`."""


class WindowGate:
    """Paces the simulation against the agent at control-window boundaries.

    EnergyPlus is roughly three thousand times faster than real time -- four
    simulated weeks complete in under two seconds. A control loop that never
    waits would therefore finish the entire run before the agent returned its
    second decision, and the "agent" would be decorative.

    So the simulation waits, but only at window boundaries and only for a bounded
    time. Ordinary timesteps still read the last published policy without
    blocking. If the agent misses its deadline the simulation proceeds on the
    previous policy and records a miss, so a slow or unreachable LLM costs
    control quality rather than the run.
    """

    def __init__(self, timeout_s: float = 10.0) -> None:
        self.timeout_s = timeout_s
        self._request = threading.Event()
        self._response = threading.Event()
        self.requests = 0
        self.timeouts = 0
        self.total_wait_s = 0.0
        self.max_wait_s = 0.0

    # -- simulation thread ---------------------------------------------------

    def request_decision(self) -> bool:
        """Ask the agent to decide, and wait up to `timeout_s` for it.

        Returns True if the agent answered in time.
        """
        import time as _time

        self.requests += 1
        self._response.clear()
        self._request.set()

        started = _time.perf_counter()
        answered = self._response.wait(self.timeout_s)
        waited = _time.perf_counter() - started

        self.total_wait_s += waited
        self.max_wait_s = max(self.max_wait_s, waited)
        if not answered:
            self.timeouts += 1
            self._request.clear()
        return answered

    # -- agent thread --------------------------------------------------------

    def await_request(self, poll_s: float = 0.05) -> bool:
        """Block until the simulation asks for a decision."""
        return self._request.wait(poll_s)

    def decision_ready(self) -> None:
        """Signal that a policy has been published."""
        self._request.clear()
        self._response.set()

    def release(self) -> None:
        """Unblock both sides, for shutdown."""
        self._request.clear()
        self._response.set()

    def as_dict(self) -> dict:
        return {
            "windows_requested": self.requests,
            "windows_timed_out": self.timeouts,
            "mean_wait_s": round(self.total_wait_s / self.requests, 3)
            if self.requests
            else 0.0,
            "max_wait_s": round(self.max_wait_s, 3),
        }
