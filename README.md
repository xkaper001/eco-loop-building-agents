# Eco-Loop Building Agents

An open-weights LLM autonomously controlling a building energy simulation in a
live closed loop. The agent reads EnergyPlus sensors mid-run, reasons about
comfort, electricity tariff, and grid carbon intensity, and injects setpoints
back into the **running** simulation — no file rewriting, no re-runs.

Building: DOE Reference Small Office (New2004), Chicago TMY3, five conditioned
zones, simulated across four seasonal design weeks.

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for the design and the reasoning
behind it.

---

## Quick start

### 1. EnergyPlus

Install EnergyPlus 26.1 from the
[NREL releases page](https://github.com/NREL/EnergyPlus/releases) (macOS arm64,
macOS x86_64, Linux, or Windows). The default expected path is
`/Applications/EnergyPlus-26-1-0`; change `ENERGYPLUS_DIR` in
`src/ecoloop/config.py` if yours differs.

`pyenergyplus` is a ctypes wrapper over `libenergyplusapi`, so it is not
pip-installable — it is imported from the install directory.

### 2. Dependencies

```bash
uv sync
```

### 3. LLM endpoint

```bash
cp .env.example .env
# then edit .env
```

Any OpenAI-compatible endpoint with tool calling works. The default targets Groq:

```bash
LLM_API_KEY=gsk_...
```

Self-hosted works identically, with no key:

```bash
LLM_BASE_URL=http://localhost:11434/v1     # Ollama
LLM_MODEL=llama3.3
```

### 4. Run it

```bash
uv run ecoloop baseline    # rule-based baseline
uv run ecoloop ai          # LLM closed loop
uv run ecoloop compare     # savings, comfort, verdict
uv run ecoloop report      # standalone HTML report
```

```bash
uv run streamlit run dashboard/app.py    # live dashboard
```

---

## Commands

| Command | What it does |
|---|---|
| `ecoloop prepare` | build the instrumented IDF (seasonal run periods, Fanger PMV) |
| `ecoloop baseline` | run the stock rule-based schedule |
| `ecoloop ai` | run the LLM closed loop |
| `ecoloop ai --offline` | run with no LLM — the guard controller alone |
| `ecoloop ai --annual` | full 8760-hour year instead of four design weeks |
| `ecoloop compare` | baseline vs AI: energy, peak, cost, carbon, comfort |
| `ecoloop report` | self-contained HTML savings report |
| `ecoloop mcp` | serve the building tools over MCP (stdio) |

---

## MCP server

The same tools the in-process agent uses are exposed over MCP, from one
registry — so the two surfaces cannot drift apart.

```json
{
  "mcpServers": {
    "ecoloop": {
      "command": "uv",
      "args": ["run", "ecoloop", "mcp"],
      "cwd": "/path/to/this/repo"
    }
  }
}
```

Tools: `get_building_state`, `get_grid_signal`, `get_building_info`,
`set_zone_setpoints`, `read_error_log`, `patch_idf`, `run_simulation`.

`get_building_state` and `set_zone_setpoints` need a live simulation (start one
with `ecoloop ai`); the rest work any time.

---

## Outputs

| Path | Contents |
|---|---|
| `results/baseline.csv`, `results/ai.csv` | per-timestep sensors, setpoints, meters |
| `results/comparison.json` | the savings numbers |
| `results/ai_decisions.json` | every LLM decision, with latency and reasoning |
| `results/ai_guard_events.json` | every safety-guard intervention |
| `results/savings_report.html` | standalone report |
| `models/prepared/`, `models/generated/` | instrumented and runtime-patched IDFs |

---

## Tests

```bash
uv run pytest
```

Covers the guard against adversarial policies (inverted setpoints, NaN, missing
zones, no policy at all), log-compression determinism, and tool dispatch.

The robustness claim has its own check — this must complete a full horizon with
no LLM at all:

```bash
uv run ecoloop ai --offline
```

---

## Configuration

Everything tunable lives in `src/ecoloop/config.py`: the comfort envelope, the
control window, run periods, and the tariff and carbon curves. Environment
overrides: `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_TOKENS_PER_MINUTE`.
