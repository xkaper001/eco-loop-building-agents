# Eco-Loop Building Agents — System Architecture

A live closed loop between EnergyPlus and an open-weights LLM. The model reads
the simulated building's sensors, reasons about comfort, tariff, and grid carbon,
and injects setpoints back into the **running** simulation — no file rewriting,
no re-runs.

---

## 1. The loop

```
        ┌──────────────────── EnergyPlus process (one thread) ────────────────────┐
        │                                                                         │
        │  callback_end_zone_timestep_after_zone_reporting                        │
        │    1. read sensor + meter handles          ──────┐                      │
        │    2. publish Snapshot                            │                     │
        │    3. at a window boundary: raise WindowGate ─────┼──┐                  │
        │    4. take last published Policy (no wait)        │  │                  │
        │    5. Guard.apply()  ← clamps, ramps, comfort trip │  │                 │
        │    6. set_actuator_value()  ── forward injection ──┘  │                 │
        │                                                       │                 │
        └───────────────────────────────────────────────────────┼─────────────────┘
                                                                │
        ┌──────────────── Supervisor thread ─────────────────────▼─────────────────┐
        │  await gate → build fixed-size digest → LLM tool call                    │
        │  → set_zone_setpoints() → PolicyBus.publish() → release gate             │
        └──────────────────────────────────────────────────────────────────────────┘
```

Steps 1–6 run every simulation timestep (10 minutes of simulated time). The LLM
runs every **4 simulated hours**.

### Why the loop is threaded, and why it still waits

EnergyPlus runtime callbacks are synchronous. A network call inside one would
stall the simulation on every window, so the agent lives on its own thread and
communicates through two single-slot mailboxes (`StateBus`, `PolicyBus`).

But pure non-blocking turned out to be wrong, and the measurement is what showed
it: **EnergyPlus simulates four weeks in 1.4 seconds** — roughly 2,900 timesteps
per second, thousands of times faster than any LLM can answer. A supervisor that
never made the simulation wait got *two* decisions into a run that had already
finished. The agent was decorative.

So the simulation is **paced**, not blocked: `WindowGate` makes it pause at
window boundaries only, and only for a bounded 45 seconds. Ordinary timesteps
still read the last policy without waiting. If the agent misses its deadline the
previous policy carries over and the miss is counted.

This is the single most important design decision in the project, and it was a
correction to our original plan rather than a prediction.

### Forward injection

Setpoints reach the live simulation through per-zone actuators:

```python
exchange.set_actuator_value(state, heat_handle, policy["heat_sp_c"])
```

The stock DOE model shares one `HTGSETP_SCH`/`CLGSETP_SCH` pair across all five
zones, so schedule actuators could only move the whole building together. We use
the per-zone `Zone Temperature Control` actuator instead, which overrides the
thermostat directly and gives the agent genuinely independent zone control.

`Electricity:Facility` has no runtime API handle in EnergyPlus 26.1 — verified
against `list_available_api_data_csv`, not assumed. `ElectricityNet:Facility` is
used instead and is identical here, as the model has no on-site generation.

---

## 2. Tool-calling architecture

Tools are declared **once** in `tools/registry.py` and exposed through two
transports:

| Transport | Used by | Why |
|---|---|---|
| `chat_tools()` | in-process control loop | OpenAI-format schemas, no IPC latency |
| `export_mcp(server)` | `ecoloop mcp` (FastMCP stdio) | any external MCP client |

Declaring them twice would let the two surfaces drift, and a gap between "what
the agent can do" and "what MCP exposes" is exactly the bug that only appears in
a demo.

| Tool | Purpose |
|---|---|
| `get_building_state` | live per-zone temp, humidity, occupancy, PMV/PPD, setpoints |
| `get_grid_signal` | carbon intensity, tariff, peak flag, 4-hour lookahead |
| `get_building_info` | zone names and the guard envelope the agent is clamped to |
| `set_zone_setpoints` | **the only write** — publishes a policy |
| `read_error_log` | compressed EnergyPlus error digest |
| `patch_idf` | whitelisted model correction, writes to `models/generated/` |
| `run_simulation` | verification run after a patch |

**The control loop is sent exactly one tool schema.** Tool schemas are re-sent on
every request; shipping all seven into a loop that only ever calls
`set_zone_setpoints` spent most of the token budget on capabilities the agent is
explicitly told not to use. Narrowing to one cut per-call tokens by roughly a
third. The full set is still live over MCP and for the self-correction track.

### The agent cannot break the building

`set_zone_setpoints` accepts a **closed schema** — zone names, two numbers each,
an optional lighting scale. There is no free-form code path, so there is no
arbitrary-execution surface, and validation is a few lines. `patch_idf` is
restricted to a whitelist of comfort/schedule/sizing objects; envelope and HVAC
plant objects are locked so a confused model cannot silently invalidate the
baseline comparison.

---

## 3. The safety guard

`agent/guard.py` runs **every timestep**, on every policy, regardless of origin.

1. Clamp to the occupancy-dependent envelope (occupied 19–22 °C heating,
   23–26 °C cooling; unoccupied 12–18 / 26–32).
2. Enforce a 2 °C minimum deadband — prevents simultaneous heating and cooling.
3. Rate-limit to 1.5 °C per timestep — prevents demand spikes.
4. Trip a zone back to baseline after |PMV| > 0.5 for two consecutive timesteps,
   and clear the trip once comfort returns.
5. Coerce NaN, infinity, inverted setpoints, and missing zones to safe values.
6. **Expire stale policies.** A policy older than about 1.5 control windows is
   discarded and the baseline schedule takes back over.

The trip threshold started at 0.7 while the scored comfort band is |PMV| ≤ 0.5,
and a real run showed why that gap mattered: the agent degraded comfort
measurably inside 0.5–0.7 without the guard ever intervening. The guard now
defends exactly the band the project is measured on.

Rule 6 came from the same run. When the LLM endpoint exhausted its daily token
quota partway through, the last policy stayed latched — and a **January strategy
ran through July**. Holding the last decision is right for a few timesteps and
wrong forever; staleness is measured against the `StateBus` version counter,
which is monotonic across the whole run and so survives RunPeriod rollovers where
the simulation clock resets.

A single-timestep PMV excursion does **not** trip — recovering from overnight
setback always overshoots briefly, and treating that as a fault would prevent the
setback that produces most of the savings.

The guard is what lets the prompt say *"You cannot make the building unsafe, so
propose what you believe is optimal, not what is timid."* An aggressive agent is
structurally incapable of producing a comfort-losing run, and an LLM outage
degrades to baseline scheduling rather than to an uncontrolled building.

---

## 4. Prompt engineering

**Fixed-size prompts.** The window digest is built from aggregates, never raw
time series: per zone one line with current temperature, its range, occupancy,
mean and worst occupied PMV, and current setpoints. A one-week run and a
one-year run produce the same prompt. Latency and cost per call do not grow with
the horizon.

The digest started as pretty-printed nested JSON at ~2,900 tokens per call.
Flattening it to compact rows brought it to ~1,170. Combined with the
single-tool schema, mean latency fell from **9.9 s to ~1.0 s**.

**Stable prefix.** The system prompt is a module constant, sent byte-identical
every call, so a provider's prompt cache can hit on it. Only the trailing
observation block changes.

**Domain guidance, not just instructions.** The prompt names the levers that
actually save energy in this building — deep unoccupied setback, pre-cooling
before the tariff peak then coasting on thermal mass, widening the deadband in
mild weather — because a general-purpose model does not know a small office's
thermal physics from the state vector alone.

**Feedback.** `set_zone_setpoints` returns `applied_after_guard`, showing what
the guard did with the model's numbers, and recent guard interventions are fed
into the next prompt. The agent can see when it is being overruled.

---

## 5. Latency management

| Mechanism | Effect |
|---|---|
| Threaded supervisor + bounded gate | simulation never stalls indefinitely |
| Fixed-size digest | constant prompt cost at any horizon |
| One tool schema on the hot path | ~⅓ fewer tokens per call |
| `TokenPacer` (client-side TPM throttle) | pauses *before* a request, so 429s mostly stop happening |
| Pacer adopts `x-ratelimit-limit-tokens` | correct for whatever model/endpoint, with no configuration |
| Retry honouring the provider's stated delay | retries when the budget is actually free, not on a guessed schedule |
| Forced `tool_choice` on single-tool windows | the model cannot spend a window describing what it would do |
| `salvage_tool_call` | recovers a decision from a rejected malformed tool call |
| 45 s window timeout | a dead endpoint costs control quality, not the run |
| `MAX_LLM_CALLS_PER_RUN` | a runaway loop cannot burn the quota |

The binding constraint is **tokens per minute, not model speed**. Individual
calls return in well under a second; the pacing is entirely rate-limit driven.
The pacer tracks spend over a sliding minute and waits before sending, which
turned a run full of 429 failures into one with none.

### Choosing the model — measured, not assumed

Four open-weights models on the same endpoint, run against the real control loop:

| Model | Result |
|---|---|
| `llama-3.3-70b-versatile` | best decisions, 0 failures, ~1 s — but only 100k tokens/day on the free tier, and a full run needs ~230k |
| `openai/gpt-oss-120b` | 6/10 windows failed — verbose reasoning truncated its own tool call past `max_tokens` |
| `qwen/qwen3.6-27b` | 3/10 failed — ~1,000 completion tokens of reasoning, often never calling the tool |
| `llama-3.1-8b-instant` | **0 failures** after the fixes below, and a daily allowance large enough to finish |

The two failure modes the larger models exposed were worth fixing rather than
avoiding, because both are properties of the harness, not the model:

- **Truncated tool calls** — `max_tokens` was 700, so a verbose model's JSON was
  cut mid-object and the provider rejected the whole request. Raised to 1,200.
- **Prose instead of action** — with `tool_choice="auto"` a model may answer in
  text. Windows offering exactly one tool now *require* it.

`salvage_tool_call` covers the residual case where a model emits a valid decision
in the wrong envelope (Llama 3.1 8B favours `<function=name>{...}`). The provider
rejects it but returns the raw generation; we parse the arguments out and
dispatch them through the ordinary registry path, so the guard still applies.
Re-rolling instead would cost a retry and might fail identically.

`llama-3.1-8b-instant` is therefore the default. `llama-3.3-70b-versatile` is a
strictly better controller and a one-variable swap wherever the quota allows.

---

## 6. Handling lengthy simulation logs

A single EnergyPlus run emits an `eplusout.err` of hundreds to thousands of
lines, mostly the same warning repeated once per timestep. Feeding it raw would
blow the context window and bury the one line that matters.

`summarize_error_log` produces a **fixed-size digest**:

1. Classify each line as fatal / severe / warning.
2. Normalise it into a signature — strip numbers, quoted names, object refs.
3. Group by signature, keeping an occurrence count and one example.
4. Rank by severity, then frequency; keep the top *N* (default 12).

500 identical-but-for-the-number warnings collapse to one entry with
`count: 500`. The digest is the same size for a one-day run and a one-year run —
the same property that keeps the control prompt flat.

Time series get the same treatment: aggregates and a downsample, never raw
arrays.

---

## 7. Provider independence

The client targets the **OpenAI chat-completions API**, not any vendor SDK,
because that interface is the lingua franca for open-weights serving. Groq is
only the default endpoint. Switching to a self-hosted model is configuration,
not code:

```bash
LLM_BASE_URL=http://localhost:11434/v1   # Ollama
LLM_MODEL=llama3.3

LLM_BASE_URL=http://localhost:8000/v1    # vLLM
LLM_MODEL=meta-llama/Llama-3.3-70B-Instruct
```

A local endpoint needs no API key, and `LLM_TOKENS_PER_MINUTE` can be set high to
disable pacing where nothing is metered. The only requirement is tool-calling
support.

---

## 8. Robustness

Graceful degradation is layered, and each layer is exercised:

| Failure | Behaviour |
|---|---|
| LLM slow past the deadline | previous policy holds; miss counted |
| LLM returns nonsense (NaN, inverted, unknown zones) | guard coerces; unit-tested |
| LLM emits a malformed tool call | decision salvaged from the rejection |
| Rate limited | pacer waits, retry honours the stated delay |
| **Daily quota exhausted mid-run** | policies expire; baseline schedule resumes |
| Supervisor thread crashes | gate released in `finally`; guard finishes the run |
| No API key / endpoint down | gate dropped entirely; run completes on the guard |
| Exception inside the control callback | caught and recorded; simulation continues |

The quota row is not hypothetical. On one full run the endpoint's daily token
allowance ran out at window 33 and **every one of the remaining 135 windows
failed** — and the simulation still finished all 4,032 timesteps with exit code
0 and a complete result set. That is the degradation path being exercised for
real rather than described.

`ecoloop ai --offline` runs the whole horizon with no LLM at all and must
complete identically to the baseline. That is a standing regression test for the
claim that the loop survives losing its brain.

---

## 9. Measurement

Baseline and AI runs are identical in every respect — same IDF, same weather,
same envelope, same HVAC, same internal gains — except who chooses the setpoints.

`analysis/metrics.py` computes both from the same per-timestep CSV: total kWh,
end-use breakdown, peak kW, peak-window energy, TOU cost, carbon, and comfort.

**Comfort is scored only during occupied hours.** PMV in an empty room is not a
comfort failure, and counting it would flatter the agent.

Tariff and carbon curves are fixed diurnal profiles in `config.py` rather than a
live API, so there is no network dependency during the demo and judges reproduce
the numbers exactly.

---

## 10. Repository map

```
src/ecoloop/
  config.py            paths, run periods, comfort envelope, grid curves, LLM settings
  idf_prep.py          eppy: seasonal run periods, Fanger PMV, weather-run-period fix
  sim/
    buses.py           StateBus, PolicyBus, WindowGate
    handles.py         handle resolution (fails loudly at startup, not mid-run)
    runner.py          EnergyPlus lifecycle + the control callback
  agent/
    guard.py           the deterministic safety layer
    prompts.py         fixed-size digest + stable system prompt
    llm.py             OpenAI-compatible client, TokenPacer, retry policy
    supervisor.py      the agent thread and gate handshake
  tools/
    registry.py        one declaration, two transports
    building.py        observation + the single write tool
    diagnostics.py     log compression, whitelisted patching, verification
  analysis/
    metrics.py         energy, cost, carbon, comfort
    report.py          standalone HTML report
  mcp_server.py        FastMCP stdio server
dashboard/app.py       Streamlit live view
```
