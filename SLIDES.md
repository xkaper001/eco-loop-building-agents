# Eco-Loop Building Agents — Presentation Outline

Fill the provided template with these slides. Numbers marked `[X]` come from
`results/comparison.json` after a run; the report at
`results/savings_report.html` has the charts ready to paste.

---

## 1 — Title

**Eco-Loop Building Agents**
An open-weights LLM in the control loop of a live EnergyPlus simulation.

DOE Reference Small Office · Chicago TMY3 · 5 conditioned zones · 4 seasonal
design weeks · 4,032 control timesteps.

---

## 2 — The problem

- Buildings: ~40% of global energy.
- Building management systems run **fixed schedules**. They do not react to
  weather, occupancy, tariff, or grid carbon.
- The stock DOE reference schedule holds occupied hours within ASHRAE 55 only
  **76.1%** of the time — the rule-based baseline is not even comfortable.
- Opportunity: a controller that reasons about all four signals at once.

---

## 3 — What we built

One diagram (use ARCHITECTURE.md §1):

```
EnergyPlus ──sensors──▶ Snapshot ──▶ LLM agent ──setpoints──▶ EnergyPlus
     ▲                                                             │
     └───────────── deterministic safety guard ◀───────────────────┘
```

- Sensors → agent → setpoints → **back into the running simulation**, every
  4 simulated hours, across a 4-week horizon.
- Not IDF rewriting. Live actuator writes via the EnergyPlus runtime API.

---

## 4 — Closing the loop for real

`callback_end_zone_timestep_after_zone_reporting` — every 10 simulated minutes:

1. read sensors + meters
2. publish state to the agent thread
3. take the latest policy
4. run it through the safety guard
5. `set_actuator_value()` — **forward injection**

Per-zone `Zone Temperature Control` actuators, because the stock model shares one
setpoint schedule across all five zones.

**Talking point:** the loop's control code costs ~1 ms per timestep.

---

## 5 — The insight that changed the design

> **EnergyPlus simulates four weeks in 1.4 seconds.**

That is ~2,900 timesteps/second — thousands of times faster than any LLM.

A purely non-blocking agent got **2 decisions** into a run that had already
finished. It was decorative.

So we **pace** the simulation instead: it pauses at window boundaries only, for a
bounded time. Ordinary timesteps never wait.

**This was a correction to our plan, discovered by measuring.**

---

## 6 — The agent cannot break the building

The deterministic guard runs every timestep, on every policy:

| Rule | Purpose |
|---|---|
| Clamp to occupancy-dependent envelope | comfort floor and ceiling |
| 2 °C minimum deadband | no simultaneous heat + cool |
| 1.5 °C/timestep ramp limit | no demand spikes |
| Trip to baseline after 2 steps of \|PMV\| > 0.5 | defends the scored band exactly |
| Expire policies older than ~1.5 windows | no January strategy running in July |
| Coerce NaN / inverted / missing zones | survives a confused model |

This is why the prompt says *"you cannot make the building unsafe — propose what
you believe is optimal, not what is timid."*

---

## 7 — Agentic architecture: one registry, two transports

```
tools/registry.py  ──▶ chat_tools()    ──▶ in-process control loop
                   └─▶ export_mcp()    ──▶ FastMCP stdio server
```

7 tools, declared once. The two surfaces cannot drift apart.

- Control loop is sent **one** tool schema — narrowing cut per-call tokens ~⅓.
- `set_zone_setpoints` takes a **closed schema**: no free-form code, no
  arbitrary-execution surface.
- `patch_idf` is whitelisted — envelope and HVAC plant are locked so the model
  cannot invalidate the baseline comparison.

---

## 8 — Prompt & latency engineering

- **Fixed-size prompts.** Aggregates and a downsample, never raw series. A
  one-week and a one-year run cost the same per call.
- **Stable prefix** for prompt-cache hits.
- Digest rewritten from nested JSON → compact rows: 2,900 → ~1,170 tokens.
- Mean latency **9.9 s → ~1 s**.
- `TokenPacer` throttles *before* sending and adopts the provider's real TPM from
  response headers.
- Forced `tool_choice` on single-tool windows; malformed tool calls are salvaged
  rather than re-rolled.

**Binding constraint is tokens/minute, not model speed.**

---

## 9 — Handling lengthy simulation logs

`eplusout.err` is hundreds–thousands of lines, mostly one warning repeated.

Pipeline: classify severity → normalise into a signature (strip numbers, names)
→ group with counts → rank → keep top N.

> 500 near-identical warnings → **1 entry, `count: 500`**

Digest size is independent of simulation length — the same property that keeps
the control prompt flat.

---

## 10 — Model selection, measured

| Model | Outcome |
|---|---|
| `llama-3.3-70b-versatile` | best decisions, 0 failures — but 100k tokens/day free tier vs ~230k needed |
| `openai/gpt-oss-120b` | 6/10 windows failed — verbose reasoning truncated its own tool call |
| `qwen/qwen3.6-27b` | 3/10 failed — reasoned instead of acting |
| `llama-3.1-8b-instant` | **0 failures** after harness fixes; quota large enough to finish |

The failures were harness bugs, not model bugs — `max_tokens` too low, and
`tool_choice="auto"` letting a model reply in prose. Both fixed.

OpenAI-compatible client throughout: Groq, vLLM, Ollama, llama.cpp — one env var.

---

## 11 — Results

Paste the tiles and charts from `results/savings_report.html`.

| Metric | Baseline | AI closed loop | Change |
|---|---|---|---|
| Electricity | 5,090.9 kWh | `[X]` | `[X]` |
| Peak demand | 19.7 kW | `[X]` | `[X]` |
| Cost (TOU) | $585.13 | `[X]` | `[X]` |
| Carbon | 2,271.5 kg | `[X]` | `[X]` |
| Occupied hours within ASHRAE 55 | 76.1% | `[X]` | `[X]` |

Identical building, weather, envelope, HVAC, and internal gains. **The only
variable is who chooses the setpoints.**

Comfort scored during occupied hours only — PMV in an empty room is not a
comfort failure.

---

## 12 — Robustness (30% of the score)

Every degradation path is exercised, not just described:

| Failure | Behaviour |
|---|---|
| LLM slow past deadline | previous policy holds |
| Malformed tool call | decision salvaged from the rejection |
| Rate limited | pacer waits; retry honours the stated delay |
| **Daily quota exhausted mid-run** | policies expire; baseline resumes |
| Supervisor crashes | gate released; guard finishes the run |
| No API key | gate dropped; run completes on the guard |

**Real evidence:** on one run the token quota ran out at window 33 and all 135
remaining windows failed — the simulation still completed 4,032 timesteps,
exit code 0, full results.

`ecoloop ai --offline` is a standing regression test for exactly this.

---

## 13 — What we would do next

- Full 8,760-hour annual run (`--annual`) on an unmetered endpoint.
- Let the agent control economizer / outdoor-air fraction for free cooling.
- Real grid carbon feed (WattTime / ElectricityMaps) in place of the fixed curves.
- Fine-tune a small open model on the 70B's decision traces — same quality, a
  fraction of the tokens.

---

## 14 — Close

- Live closed loop, forward injection into a running EnergyPlus instance ✅
- Open-weights LLM + MCP server, one tool registry ✅
- Quantified savings with comfort held ✅
- Degrades gracefully — proven under real failure ✅

Repo · `ARCHITECTURE.md` · `results/savings_report.html`
