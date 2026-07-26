"""Command line entry point: `ecoloop baseline | ai | compare | report | mcp`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config, idf_prep


def _prepared_idf(annual: bool = False) -> Path:
    periods = config.ANNUAL if annual else config.DESIGN_WEEKS
    name = "small_office_annual.idf" if annual else "small_office_design_weeks.idf"
    return idf_prep.prepare(dest=config.PREPARED_DIR / name, periods=periods)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def cmd_baseline(args: argparse.Namespace) -> int:
    from .sim.runner import SimulationRunner

    idf = _prepared_idf(args.annual)
    print(f"Baseline run -> {idf.name}")
    runner = SimulationRunner(
        idf, config.RESULTS_DIR / "eplus_baseline", mode="baseline"
    )
    result = runner.run()
    csv_path = runner.write_csv(config.RESULTS_DIR / "baseline.csv")
    result["csv"] = str(csv_path)

    from .analysis import metrics

    result["metrics"] = metrics.compute(csv_path, "baseline")
    _write_json(config.RESULTS_DIR / "baseline_metrics.json", result)

    m = result["metrics"]
    print(f"  exit code       : {result['exit_code']}")
    print(f"  wall time       : {result['wall_seconds']}s")
    print(f"  timesteps       : {m['timesteps']}")
    print(f"  total kWh       : {m['total_kwh']}")
    print(f"  peak demand kW  : {m['peak_demand_kw']}")
    print(f"  cost USD        : {m['cost_usd']}")
    print(f"  carbon kg       : {m['carbon_kg']}")
    print(f"  PMV within 55   : {m['comfort'].get('pct_hours_within_ashrae55')}%")
    print(f"  -> {csv_path}")
    return 0 if result["exit_code"] == 0 else 1


def cmd_ai(args: argparse.Namespace) -> int:
    from .agent.supervisor import run_ai_simulation

    idf = _prepared_idf(args.annual)
    print(f"AI closed-loop run -> {idf.name}")
    result = run_ai_simulation(idf, offline=args.offline)

    from .analysis import metrics

    csv_path = Path(result["csv"])
    result["metrics"] = metrics.compute(csv_path, "ai")
    _write_json(config.RESULTS_DIR / "ai_metrics.json", result)

    m = result["metrics"]
    stats = result["stats"]
    print(f"  exit code       : {result['exit_code']}")
    print(f"  wall time       : {result['wall_seconds']}s")
    print(f"  timesteps       : {m['timesteps']}")
    print(f"  LLM policies    : {stats['llm_policies_applied']}")
    print(f"  max control ms  : {stats['max_control_ms']}")
    if result.get("llm"):
        llm = result["llm"]
        print(f"  LLM calls       : {llm['calls']} "
              f"({llm['failures']} failed), mean {llm['mean_latency_s']}s")
    if result.get("gate"):
        g = result["gate"]
        print(f"  windows         : {g['windows_requested']} requested, "
              f"{g['windows_timed_out']} timed out")
    print(f"  total kWh       : {m['total_kwh']}")
    print(f"  peak demand kW  : {m['peak_demand_kw']}")
    print(f"  PMV within 55   : {m['comfort'].get('pct_hours_within_ashrae55')}%")
    print(f"  -> {csv_path}")
    return 0 if result["exit_code"] == 0 else 1


def cmd_compare(args: argparse.Namespace) -> int:
    from .analysis import metrics

    baseline_csv = config.RESULTS_DIR / "baseline.csv"
    ai_csv = config.RESULTS_DIR / "ai.csv"
    for path in (baseline_csv, ai_csv):
        if not path.exists():
            print(f"missing {path}; run `ecoloop baseline` and `ecoloop ai` first")
            return 1

    baseline = metrics.compute(baseline_csv, "baseline")
    ai = metrics.compute(ai_csv, "ai")
    result = metrics.compare(baseline, ai)
    _write_json(
        config.RESULTS_DIR / "comparison.json",
        {"baseline": baseline, "ai": ai, "comparison": result},
    )

    e, c = result["energy"], result["comfort"]
    print("\n=== Baseline vs AI closed loop ===")
    print(f"  energy      {e['baseline_kwh']:>10.1f} -> {e['ai_kwh']:>10.1f} kWh   "
          f"{e['reduction_pct']:+.2f}%")
    print(f"  peak demand {result['peak_demand']['baseline_kw']:>10.1f} -> "
          f"{result['peak_demand']['ai_kw']:>10.1f} kW    "
          f"{result['peak_demand']['reduction_pct']:+.2f}%")
    print(f"  cost        {result['cost']['baseline_usd']:>10.2f} -> "
          f"{result['cost']['ai_usd']:>10.2f} USD   "
          f"{result['cost']['reduction_pct']:+.2f}%")
    print(f"  carbon      {result['carbon']['baseline_kg']:>10.1f} -> "
          f"{result['carbon']['ai_kg']:>10.1f} kg    "
          f"{result['carbon']['reduction_pct']:+.2f}%")
    print(f"  comfort     {c['baseline_pct_within_ashrae55']}% -> "
          f"{c['ai_pct_within_ashrae55']}% of occupied hours within ASHRAE 55")
    print(f"\n  VERDICT: {'PASS' if result['verdict']['passes'] else 'REVIEW'}"
          f" (energy_saved={result['verdict']['energy_saved']}, "
          f"comfort_maintained={result['verdict']['comfort_maintained']})\n")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .analysis import report

    path = report.build()
    print(f"report -> {path}")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import main as mcp_main

    mcp_main()
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    path = _prepared_idf(args.annual)
    print(json.dumps(idf_prep.summarize(path), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ecoloop",
        description="Eco-Loop Building Agents: closed-loop LLM control of EnergyPlus",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, fn, help_text):
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=fn)
        return p

    for name, fn, help_text in (
        ("prepare", cmd_prepare, "build the instrumented IDF"),
        ("baseline", cmd_baseline, "run the rule-based baseline simulation"),
    ):
        p = add(name, fn, help_text)
        p.add_argument("--annual", action="store_true", help="use the full 8760h year")

    p_ai = add("ai", cmd_ai, "run the LLM closed-loop simulation")
    p_ai.add_argument("--annual", action="store_true", help="use the full 8760h year")
    p_ai.add_argument(
        "--offline",
        action="store_true",
        help="disable the LLM and run the deterministic guard alone (robustness test)",
    )

    add("compare", cmd_compare, "compare baseline against the AI run")
    add("report", cmd_report, "build the standalone HTML savings report")
    add("mcp", cmd_mcp, "serve the building tools over MCP (stdio)")

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
