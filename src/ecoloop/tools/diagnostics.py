"""Self-correction tools: read EnergyPlus errors, patch the IDF, re-verify.

The important part here is what does *not* reach the model. A single EnergyPlus
run emits an eplusout.err of a few hundred to a few thousand lines, most of it the
same warning repeated once per timestep. Feeding that raw would blow the context
window, cost latency proportional to simulation length, and bury the one line that
matters.

:func:`summarize_error_log` collapses it to a fixed-size digest: classify by
severity, normalise each message into a signature (numbers and object names
stripped), group by signature with a count, then keep the most severe N. The
result is the same size for a one-day run and a one-year run, so prompt latency
stays flat as the horizon grows.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path

from .. import config
from .registry import tool

#: Numbers, quoted names, and object references vary between otherwise identical
#: messages; stripping them is what makes repeated warnings collapse to one entry.
_NORMALISERS = [
    (re.compile(r"[-+]?\d*\.\d+([eE][-+]?\d+)?"), "<num>"),
    (re.compile(r"\b\d+\b"), "<int>"),
    (re.compile(r'"[^"]*"'), "<name>"),
    (re.compile(r"=[A-Z0-9_ :\-]{4,}"), "=<obj>"),
]

_SEVERITY_PATTERNS = OrderedDict(
    [
        ("fatal", re.compile(r"\*\*\s*Fatal\s*\*\*", re.IGNORECASE)),
        ("severe", re.compile(r"\*\*\s*Severe\s*\*\*", re.IGNORECASE)),
        ("warning", re.compile(r"\*\*\s*Warning\s*\*\*", re.IGNORECASE)),
    ]
)

_SEVERITY_RANK = {"fatal": 0, "severe": 1, "warning": 2}


#: EnergyPlus writes the same warning two ways -- "  ** Warning ** text" and
#: "*********  ** Warning ** text" for continuation lines. Stripping only the
#: first form left the two as separate signatures, so an identical warning was
#: reported twice with half the count each.
_SEVERITY_PREFIX = re.compile(
    r"^[\s*]*\*\*\s*(?:Warning|Severe|Fatal)\s*\*\*\s*", re.IGNORECASE
)
_BARE_ASTERISKS = re.compile(r"^[\s*]+")


def _strip_severity_prefix(line: str) -> str:
    stripped = _SEVERITY_PREFIX.sub("", line)
    if stripped == line:
        stripped = _BARE_ASTERISKS.sub("", line)
    return stripped.strip()


def _signature(message: str) -> str:
    sig = message
    for pattern, replacement in _NORMALISERS:
        sig = pattern.sub(replacement, sig)
    return " ".join(sig.split())[:200]


def summarize_error_log(path: Path, max_entries: int = 12) -> dict:
    """Collapse an eplusout.err into a fixed-size, severity-ranked digest."""
    if not Path(path).exists():
        return {"error": f"no error log at {path}"}

    text = Path(path).read_text(errors="replace")
    counts = {"fatal": 0, "severe": 0, "warning": 0}
    groups: dict[str, dict] = {}

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        severity = next(
            (s for s, p in _SEVERITY_PATTERNS.items() if p.search(stripped)), None
        )
        if severity is None:
            continue
        counts[severity] += 1
        message = _strip_severity_prefix(stripped)
        sig = _signature(message)
        entry = groups.setdefault(
            sig, {"severity": severity, "count": 0, "example": message[:240]}
        )
        entry["count"] += 1
        # Keep the worst severity seen for this signature.
        if _SEVERITY_RANK[severity] < _SEVERITY_RANK[entry["severity"]]:
            entry["severity"] = severity

    ranked = sorted(
        groups.values(),
        key=lambda e: (_SEVERITY_RANK[e["severity"]], -e["count"]),
    )[:max_entries]

    completed = "EnergyPlus Completed Successfully" in text
    return {
        "log": str(path),
        "completed_successfully": completed,
        "counts": counts,
        "distinct_issues": len(groups),
        "showing": len(ranked),
        "issues": ranked,
        "compression": (
            f"{len(text.splitlines())} log lines -> {len(ranked)} grouped entries"
        ),
    }


@tool(
    name="read_error_log",
    description=(
        "Read a compressed digest of the EnergyPlus error log for a run: counts by "
        "severity plus the most serious distinct issues, each with how many times it "
        "occurred. Use this to diagnose a failed or suspicious simulation."
    ),
    parameters={
        "type": "object",
        "properties": {
            "run": {
                "type": "string",
                "description": "Which run's log to read: 'baseline' or 'ai'.",
                "enum": ["baseline", "ai"],
            },
            "max_entries": {
                "type": "integer",
                "description": "How many distinct issues to return (default 12).",
            },
        },
        "required": [],
    },
)
def read_error_log(run: str = "ai", max_entries: int = 12) -> dict:
    directory = config.RESULTS_DIR / f"eplus_{run}"
    return summarize_error_log(directory / "eplusout.err", max_entries=max_entries)


#: Only these object types may be patched. A closed whitelist means a confused or
#: adversarial model cannot rewrite the envelope, the HVAC plant, or the run
#: periods and quietly invalidate the baseline comparison.
PATCHABLE_TYPES = {
    "SCHEDULE:COMPACT",
    "SIZING:ZONE",
    "THERMOSTATSETPOINT:DUALSETPOINT",
    "ZONECONTROL:THERMOSTAT",
    "PEOPLE",
    "LIGHTS",
    "DESIGNSPECIFICATION:OUTDOORAIR",
}


@tool(
    name="patch_idf",
    description=(
        "Write a corrected copy of the building model with one field changed, saved "
        "as a new file under models/generated/ so the original is never mutated. "
        "Only comfort, schedule, and sizing objects can be patched; envelope and "
        "HVAC plant objects are locked so the baseline comparison stays valid."
    ),
    parameters={
        "type": "object",
        "properties": {
            "object_type": {
                "type": "string",
                "description": "IDF object type, e.g. 'People' or 'Schedule:Compact'.",
            },
            "object_name": {"type": "string", "description": "Name of the object."},
            "field_name": {
                "type": "string",
                "description": "eppy field name, e.g. 'Thermal_Comfort_Model_1_Type'.",
            },
            "value": {"type": "string", "description": "New value for the field."},
            "reason": {"type": "string", "description": "Why this patch is needed."},
        },
        "required": ["object_type", "object_name", "field_name", "value"],
    },
)
def patch_idf(
    object_type: str,
    object_name: str,
    field_name: str,
    value: str,
    reason: str = "",
) -> dict:
    from eppy.modeleditor import IDF

    key = object_type.upper()
    if key not in PATCHABLE_TYPES:
        return {
            "error": f"{object_type!r} is not patchable",
            "patchable_types": sorted(PATCHABLE_TYPES),
        }

    source = config.PREPARED_DIR / "small_office_design_weeks.idf"
    if not source.exists():
        return {"error": f"prepared model not found at {source}; run `ecoloop prepare`"}

    IDF.setiddname(str(config.IDD_FILE))
    idf = IDF(str(source))

    matches = [
        obj for obj in idf.idfobjects[key] if obj.Name.upper() == object_name.upper()
    ]
    if not matches:
        return {
            "error": f"no {object_type} named {object_name!r}",
            "available": [o.Name for o in idf.idfobjects[key]][:20],
        }

    target = matches[0]
    if field_name not in target.fieldnames:
        return {
            "error": f"{object_type} has no field {field_name!r}",
            "available_fields": list(target.fieldnames)[:40],
        }

    previous = getattr(target, field_name)
    setattr(target, field_name, value)

    config.GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    index = len(list(config.GENERATED_DIR.glob("patched_*.idf"))) + 1
    dest = config.GENERATED_DIR / f"patched_{index:03d}_{key.replace(':', '_')}.idf"
    idf.saveas(str(dest))

    return {
        "status": "patched",
        "path": str(dest),
        "object": f"{object_type}:{object_name}",
        "field": field_name,
        "previous_value": str(previous),
        "new_value": value,
        "reason": reason,
    }


@tool(
    name="run_simulation",
    description=(
        "Run a short verification simulation of a model file and report whether it "
        "completes cleanly, with a compressed error digest. Use this after patch_idf "
        "to confirm a fix actually works. Runs one week, not the full horizon."
    ),
    parameters={
        "type": "object",
        "properties": {
            "idf_path": {
                "type": "string",
                "description": "Path to the model to verify, e.g. one from patch_idf.",
            }
        },
        "required": ["idf_path"],
    },
)
def run_simulation(idf_path: str) -> dict:
    from ..sim.runner import SimulationRunner

    path = Path(idf_path)
    if not path.exists():
        return {"error": f"no such model file: {idf_path}"}

    out = config.RESULTS_DIR / "eplus_verify"
    runner = SimulationRunner(path, out, mode="baseline")
    result = runner.run()
    digest = summarize_error_log(out / "eplusout.err", max_entries=6)
    return {
        "exit_code": result["exit_code"],
        "wall_seconds": result["wall_seconds"],
        "timesteps": result["stats"]["timesteps"],
        "completed_successfully": digest.get("completed_successfully"),
        "error_digest": digest,
    }
