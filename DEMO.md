# 3-Minute PoC Demonstration — Recording Script

The brief asks the video to show **data transferring live from EnergyPlus to the
LLM** and **control actions updating model parameters automatically**. Everything
below is on screen, not narrated over slides.

## Before recording

```bash
uv run ecoloop baseline      # so the comparison has something to compare against
uv run ecoloop report        # pre-build, in case the live run is slow
```

Open two terminal panes and one browser tab:

- **Pane A** — where `ecoloop ai` runs (the loop, live)
- **Pane B** — `tail -f results/ai_decisions.json`, or the MCP server
- **Browser** — `uv run streamlit run dashboard/app.py`

---

## 0:00–0:25 — The problem and the claim

> Buildings are 40% of global energy. Building management systems run fixed
> schedules that ignore weather, occupancy, and the grid. We put an open-weights
> LLM in the control loop of a real physics simulation — and it has to prove it
> saved energy without making anyone uncomfortable.

Show `ARCHITECTURE.md` §1 diagram briefly.

## 0:25–1:15 — The loop running live

Pane A: `uv run ecoloop ai`

Point at the scrolling window log:

```
[window  14] 01-17 12h   0.86s  ok   set_zone_setpoints
```

> Every four simulated hours the simulation pauses, hands the agent a digest of
> the building's state, and waits — briefly — for a decision. That's EnergyPlus
> sensor data going out and a setpoint coming back, about one second per round
> trip.

Cut to the Streamlit **Live loop** tab. Show the latest decision panel with the
model's own reasoning text and the per-zone setpoint table.

> This is the model's reasoning, and these are the setpoints it just published.

## 1:15–1:50 — Forward injection is real

Streamlit **Live loop** tab, the Core zone chart.

> Dotted lines are the agent's setpoints. The solid line is the zone temperature
> responding. These setpoints are written into the *running* EnergyPlus instance
> through its runtime API — we are not editing an IDF and re-running.

Optionally show the one line that does it, in `sim/runner.py`:

```python
exchange.set_actuator_value(state, h["cool"], sp["cool_sp_c"])
```

## 1:50–2:20 — It cannot break the building

Show `results/ai_guard_events.json`, then `agent/guard.py`.

> A deterministic guard sits between the model and the actuators. It clamps to
> the comfort envelope, enforces a deadband, limits the ramp rate, and reverts
> any zone that breaches comfort twice running. That's why the prompt tells the
> model to be bold — it structurally cannot produce an uncomfortable building.

Then, briefly:

```bash
uv run pytest tests/test_guard.py -q
```

> Tested against inverted setpoints, NaN, missing zones, and no policy at all.

## 2:20–2:50 — The numbers

Pane A (or a second terminal):

```bash
uv run ecoloop compare
```

Read the headline figures off the screen: energy reduction, peak demand, cost,
carbon, and comfort — then the verdict line.

Cut to the Streamlit **Savings** tab or `results/savings_report.html` for the
cumulative-energy and hour-of-day charts.

> Same building, same weather, same HVAC. The only difference is who picks the
> setpoints.

## 2:50–3:00 — Agentic surface

One line, fast:

> The tools are declared once and served two ways — in-process for the control
> loop, and over MCP for any external client. And it's OpenAI-API compatible, so
> the same code runs against a self-hosted Llama with one environment variable.

Show `ecoloop mcp` listing its tools, or the MCP client connected.

---

## Two things worth showing if there is room

**Graceful degradation** — the strongest robustness evidence:

```bash
uv run ecoloop ai --offline
```

> No LLM at all. The simulation still completes the full horizon on the guard
> controller. Losing the brain costs control quality, not the run.

**Rate-limit pacing** — `results/ai_decisions.json` latency column, showing the
client pausing before a token-budget breach rather than failing into a 429.
