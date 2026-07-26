"""Central configuration: paths, run periods, comfort bounds, grid signals."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

# --- Paths -------------------------------------------------------------------

ENERGYPLUS_DIR = Path("/Applications/EnergyPlus-26-1-0")
PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASELINE_IDF = PROJECT_ROOT / "models" / "baseline" / "RefBldgSmallOfficeNew2004_Chicago.idf"
PREPARED_DIR = PROJECT_ROOT / "models" / "prepared"
GENERATED_DIR = PROJECT_ROOT / "models" / "generated"
WEATHER_EPW = PROJECT_ROOT / "weather" / "USA_IL_Chicago-OHare.Intl.AP.725300_TMY3.epw"
RESULTS_DIR = PROJECT_ROOT / "results"

IDD_FILE = ENERGYPLUS_DIR / "Energy+.idd"


def bootstrap_pyenergyplus() -> None:
    """Put the EnergyPlus install on sys.path so `import pyenergyplus` works.

    pyenergyplus is a ctypes wrapper over libenergyplusapi.dylib, so it is not
    pip-installable -- it must be imported from the EnergyPlus install directory.
    """
    if not ENERGYPLUS_DIR.is_dir():
        raise RuntimeError(
            f"EnergyPlus not found at {ENERGYPLUS_DIR}. "
            "Install from https://github.com/NREL/EnergyPlus/releases or edit ENERGYPLUS_DIR."
        )
    path = str(ENERGYPLUS_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)


# --- Building topology (RefBldgSmallOfficeNew2004_Chicago) --------------------

CONDITIONED_ZONES = [
    "Core_ZN",
    "Perimeter_ZN_1",
    "Perimeter_ZN_2",
    "Perimeter_ZN_3",
    "Perimeter_ZN_4",
]

#: People object name per zone -- the key for Fanger PMV/PPD output variables.
PEOPLE_OBJECTS = {z: f"{z} People" for z in CONDITIONED_ZONES}

#: Building-level schedules we actuate directly.
LIGHTING_SCHEDULE = "BLDG_LIGHT_SCH"
HVAC_AVAILABILITY_SCHEDULE = "HVACOperationSchd"

#: The baseline shares one setpoint schedule pair across all five zones, so
#: per-zone control uses the "Zone Temperature Control" actuator instead of
#: Schedule:Compact actuators.
HEATING_SETPOINT_SCHEDULE = "HTGSETP_SCH"
COOLING_SETPOINT_SCHEDULE = "CLGSETP_SCH"


# --- Run periods -------------------------------------------------------------


@dataclass(frozen=True)
class RunPeriod:
    name: str
    begin_month: int
    begin_day: int
    end_month: int
    end_day: int


#: Four design weeks spanning the seasons. Long enough to prove the loop holds
#: up over an extended horizon without an 8760-hour LLM bill.
DESIGN_WEEKS = [
    RunPeriod("WinterPeak", 1, 15, 1, 21),
    RunPeriod("SpringShoulder", 4, 9, 4, 15),
    RunPeriod("SummerPeak", 7, 16, 7, 22),
    RunPeriod("FallShoulder", 10, 8, 10, 14),
]

ANNUAL = [RunPeriod("Annual", 1, 1, 12, 31)]


# --- Comfort guard bounds ----------------------------------------------------


@dataclass(frozen=True)
class ComfortBounds:
    """Hard limits the deterministic guard enforces on every LLM policy."""

    occupied_heat_min_c: float = 19.0
    occupied_heat_max_c: float = 22.0
    occupied_cool_min_c: float = 23.0
    occupied_cool_max_c: float = 26.0

    unoccupied_heat_min_c: float = 12.0
    unoccupied_heat_max_c: float = 18.0
    unoccupied_cool_min_c: float = 26.0
    unoccupied_cool_max_c: float = 32.0

    #: Minimum gap between heating and cooling setpoints; prevents simultaneous
    #: heating and cooling, which burns energy and trips E+ warnings.
    min_deadband_c: float = 2.0

    #: Max setpoint movement per control window -- avoids thermal whiplash and
    #: the demand spikes that come with it.
    max_ramp_c: float = 1.5

    #: |PMV| above this for `pmv_breach_timesteps` consecutive steps forces the
    #: zone back to baseline setpoints. Set equal to the ASHRAE 55 target so
    #: the guard defends precisely the band the project is scored on -- a
    #: looser trip point leaves a gap where the agent can degrade comfort
    #: measurably without the guard ever intervening.
    pmv_limit: float = 0.5
    pmv_breach_timesteps: int = 2

    #: Reported comfort band. ASHRAE 55 acceptability is |PMV| <= 0.5.
    pmv_target: float = 0.5

    #: Occupancy fraction above which a zone counts as occupied.
    occupancy_threshold: float = 0.05


COMFORT = ComfortBounds()

#: Setpoints used for the baseline run and as the guard's fallback.
BASELINE_HEAT_SP_C = 21.0
BASELINE_COOL_SP_C = 24.0
BASELINE_UNOCC_HEAT_SP_C = 15.6
BASELINE_UNOCC_COOL_SP_C = 26.7


# --- Agent cadence -----------------------------------------------------------

#: Simulated hours between LLM policy refreshes. The deterministic guard runs
#: every timestep regardless, so this only sets how often strategy is rethought.
#: Four design weeks at a 4-hour window is 168 decisions -- six per simulated
#: day, enough to plan a pre-cool and ride out a peak, while staying inside
#: Groq's request limits and keeping a full run to a few minutes.
CONTROL_WINDOW_HOURS = 4

#: How long the simulation will wait at a window boundary for the agent before
#: giving up and carrying on with the previous policy.
#: Generous enough to absorb a rate-limit pause without dropping the window,
#: short enough that a dead endpoint cannot stall a run.
#: Long enough to absorb a full token-budget pause (the pacer can sleep most of
#: a minute on a metered free tier) without dropping the window, short enough
#: that a dead endpoint cannot stall the run.
AGENT_WINDOW_TIMEOUT_S = 75.0

#: Reporting timesteps per hour, from the model's Timestep object.
TIMESTEPS_PER_HOUR = 6

# --- LLM endpoint ------------------------------------------------------------
# Anything speaking the OpenAI chat-completions API with tool calling works:
# Groq, Together, Fireworks, or a self-hosted vLLM / Ollama / llama.cpp server.
# Point LLM_BASE_URL at it and set LLM_MODEL; nothing else in the codebase is
# provider-specific.

#: Default endpoint. Groq's OpenAI-compatible surface, because it is the fastest
#: hosted option for an open-weights model -- but it is only a default.
DEFAULT_LLM_BASE_URL = "https://api.groq.com/openai/v1"

#: Llama 3.1 8B is the default because a full four-week run needs roughly 230k
#: tokens, and on Groq's free tier only the 8B model has a daily allowance that
#: large. llama-3.3-70b-versatile produces better decisions and is a drop-in
#: swap (LLM_MODEL=llama-3.3-70b-versatile) wherever the quota permits.
DEFAULT_LLM_MODEL = "llama-3.1-8b-instant"

#: Env vars checked in order, so an existing GROQ_API_KEY or OPENAI_API_KEY works
#: without renaming anything.
API_KEY_ENV_VARS = ("LLM_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY")

#: Provider tokens-per-minute ceiling the client paces itself against.
#: Groq's free tier is 12k TPM for llama-3.3-70b; raise it for a paid tier,
#: or set it very high for a self-hosted endpoint with no metering.
LLM_TOKENS_PER_MINUTE = int(os.environ.get("LLM_TOKENS_PER_MINUTE", 12000))

LLM_TIMEOUT_S = 30.0
LLM_MAX_RETRIES = 2

#: Ceiling on LLM calls per simulation, so a runaway loop cannot burn the quota.
MAX_LLM_CALLS_PER_RUN = 800


def llm_settings() -> dict:
    """Resolve endpoint, model, and key from the environment."""
    key = next(
        (os.environ[name] for name in API_KEY_ENV_VARS if os.environ.get(name)), None
    )
    return {
        "base_url": os.environ.get("LLM_BASE_URL", DEFAULT_LLM_BASE_URL),
        "model": os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL),
        "api_key": key,
    }


# --- Grid signals ------------------------------------------------------------
# Deterministic embedded curves: no network dependency during the demo, and
# judges get byte-identical results on re-run.

#: Marginal grid carbon intensity by hour of day (gCO2/kWh), coal/gas-heavy
#: midwest profile: overnight wind trough, evening peaker ramp.
CARBON_INTENSITY_GCO2_PER_KWH = [
    380, 365, 355, 350, 355, 375, 420, 460, 470, 455, 435, 425,
    420, 425, 440, 470, 510, 545, 560, 540, 500, 460, 420, 395,
]

#: Time-of-use tariff ($/kWh) by hour of day.
TARIFF_USD_PER_KWH = [
    0.068, 0.068, 0.068, 0.068, 0.068, 0.068, 0.068, 0.095, 0.095, 0.095, 0.095, 0.095,
    0.095, 0.185, 0.185, 0.185, 0.185, 0.185, 0.185, 0.095, 0.095, 0.095, 0.068, 0.068,
]

#: Hours counted as the utility peak-demand window.
PEAK_WINDOW_HOURS = range(13, 19)


@dataclass
class GridSignal:
    hour: int
    carbon_intensity: float
    tariff: float
    is_peak: bool

    def as_dict(self) -> dict:
        return {
            "hour": self.hour,
            "carbon_gco2_per_kwh": self.carbon_intensity,
            "tariff_usd_per_kwh": self.tariff,
            "is_peak_window": self.is_peak,
        }


def grid_signal(hour: int) -> GridSignal:
    h = int(hour) % 24
    return GridSignal(
        hour=h,
        carbon_intensity=float(CARBON_INTENSITY_GCO2_PER_KWH[h]),
        tariff=float(TARIFF_USD_PER_KWH[h]),
        is_peak=h in PEAK_WINDOW_HOURS,
    )


# --- Output variables we request from EnergyPlus ------------------------------


@dataclass(frozen=True)
class SensorSpec:
    """One EnergyPlus output variable, keyed per zone or building-wide."""

    variable: str
    #: "zone" -> one handle per conditioned zone keyed by zone name;
    #: "people" -> one per zone keyed by the People object name;
    #: "site" -> a single handle with key "Environment".
    scope: str
    label: str


SENSORS: list[SensorSpec] = [
    SensorSpec("Zone Mean Air Temperature", "zone", "air_temp_c"),
    SensorSpec("Zone Air Relative Humidity", "zone", "rh_pct"),
    SensorSpec("Zone People Occupant Count", "zone", "occupants"),
    SensorSpec("Zone Thermal Comfort Fanger Model PMV", "people", "pmv"),
    SensorSpec("Zone Thermal Comfort Fanger Model PPD", "people", "ppd"),
    SensorSpec("Site Outdoor Air Drybulb Temperature", "site", "outdoor_temp_c"),
    SensorSpec("Site Direct Solar Radiation Rate per Area", "site", "solar_w_m2"),
]

#: Facility meters, in Joules; converted to kWh downstream.
#: NOTE: "Electricity:Facility" has no runtime API handle in EnergyPlus 26.1
#: (verified against list_available_api_data_csv). "ElectricityNet:Facility"
#: does, and is identical here because the model has no on-site generation.
METERS = {
    "electricity_j": "ElectricityNet:Facility",
    "cooling_j": "Cooling:Electricity",
    "heating_j": "Heating:Electricity",
    "fans_j": "Fans:Electricity",
    "lights_j": "InteriorLights:Electricity",
}

JOULES_PER_KWH = 3.6e6
