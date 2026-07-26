"""Build the instrumented IDF the control loop runs against.

The stock DOE reference model is annual. We swap in four seasonal design weeks --
EnergyPlus treats each RunPeriod as its own environment and runs them in sequence,
so one process covers winter peak, summer peak, and both shoulders. That gives an
extended, multi-season horizon without paying for 8760 hours of LLM calls.

Everything else about the building is left untouched: identical envelope, HVAC,
schedules, and internal gains for both the baseline and the AI run, so the only
variable in the comparison is who is choosing the setpoints.
"""

from __future__ import annotations

from pathlib import Path

from eppy.modeleditor import IDF

from . import config


def _load(idf_path: Path) -> IDF:
    IDF.setiddname(str(config.IDD_FILE))
    return IDF(str(idf_path))


def _set_run_periods(idf: IDF, periods: list[config.RunPeriod]) -> None:
    """Replace all RunPeriod objects with the given list."""
    for existing in list(idf.idfobjects["RUNPERIOD"]):
        idf.removeidfobject(existing)

    for period in periods:
        rp = idf.newidfobject("RUNPERIOD")
        rp.Name = period.name
        rp.Begin_Month = period.begin_month
        rp.Begin_Day_of_Month = period.begin_day
        rp.End_Month = period.end_month
        rp.End_Day_of_Month = period.end_day
        rp.Day_of_Week_for_Start_Day = "Sunday"
        rp.Use_Weather_File_Holidays_and_Special_Days = "No"
        rp.Use_Weather_File_Daylight_Saving_Period = "No"
        rp.Apply_Weekend_Holiday_Rule = "No"
        rp.Use_Weather_File_Rain_Indicators = "Yes"
        rp.Use_Weather_File_Snow_Indicators = "Yes"


def _enable_weather_run_periods(idf: IDF) -> None:
    """Make EnergyPlus actually simulate the RunPeriods.

    The stock reference model ships with weather-file run periods disabled and
    only the sizing design days enabled, so an unmodified run reports two design
    days instead of the four design weeks. Sizing calculations stay on -- the HVAC
    equipment still needs autosizing -- but the design days are no longer reported
    as environments, which would otherwise pollute the energy totals.
    """
    for ctrl in idf.idfobjects["SIMULATIONCONTROL"]:
        ctrl.Do_Zone_Sizing_Calculation = "Yes"
        ctrl.Do_System_Sizing_Calculation = "Yes"
        ctrl.Do_Plant_Sizing_Calculation = "Yes"
        ctrl.Run_Simulation_for_Sizing_Periods = "No"
        ctrl.Run_Simulation_for_Weather_File_Run_Periods = "Yes"


def _verify_fanger(idf: IDF) -> list[str]:
    """Ensure every People object computes Fanger PMV.

    Without this the PMV output variables never resolve and the comfort half of
    the evaluation has no evidence behind it.
    """
    fixed = []
    for people in idf.idfobjects["PEOPLE"]:
        if (people.Thermal_Comfort_Model_1_Type or "").upper() != "FANGER":
            people.Thermal_Comfort_Model_1_Type = "Fanger"
            fixed.append(people.Name)
    return fixed


def prepare(
    source: Path | None = None,
    dest: Path | None = None,
    periods: list[config.RunPeriod] | None = None,
) -> Path:
    """Write the prepared IDF and return its path."""
    source = source or config.BASELINE_IDF
    periods = periods or config.DESIGN_WEEKS
    dest = dest or (config.PREPARED_DIR / "small_office_design_weeks.idf")
    dest.parent.mkdir(parents=True, exist_ok=True)

    idf = _load(source)
    _set_run_periods(idf, periods)
    _enable_weather_run_periods(idf)
    fixed = _verify_fanger(idf)
    if fixed:
        print(f"  enabled Fanger comfort model on: {', '.join(fixed)}")

    idf.saveas(str(dest))
    return dest


def summarize(idf_path: Path) -> dict:
    """Small structural summary, used by the LLM's diagnostic tools."""
    idf = _load(idf_path)
    return {
        "path": str(idf_path),
        "zones": [z.Name for z in idf.idfobjects["ZONE"]],
        "run_periods": [
            {
                "name": rp.Name,
                "begin": f"{rp.Begin_Month}/{rp.Begin_Day_of_Month}",
                "end": f"{rp.End_Month}/{rp.End_Day_of_Month}",
            }
            for rp in idf.idfobjects["RUNPERIOD"]
        ],
        "people_objects": [p.Name for p in idf.idfobjects["PEOPLE"]],
        "schedules": [s.Name for s in idf.idfobjects["SCHEDULE:COMPACT"]],
    }
