"""Log compression, tool dispatch, and the grid signal."""

from __future__ import annotations

from ecoloop import config
from ecoloop.tools import building, diagnostics  # noqa: F401  (registers tools)
from ecoloop.tools.registry import REGISTRY

ERR_LOG = """
Program Version,EnergyPlus, Version 26.1.0
   ** Warning ** Zone Air Temperature deviation from setpoint in Zone=CORE_ZN by 1.234
   ** Warning ** Zone Air Temperature deviation from setpoint in Zone=CORE_ZN by 5.678
   ** Warning ** Zone Air Temperature deviation from setpoint in Zone=PERIMETER_ZN_1 by 2.2
   ** Severe  ** Node connection error for node "SUPPLY INLET"
   ** Warning ** SetPointManager cannot find node
   ************* EnergyPlus Completed Successfully-- 4 Warning; 1 Severe Errors
"""


def test_repeated_warnings_collapse_to_one_entry(tmp_path):
    log = tmp_path / "eplusout.err"
    log.write_text(ERR_LOG)
    digest = diagnostics.summarize_error_log(log)

    assert digest["counts"]["warning"] == 4
    assert digest["counts"]["severe"] == 1
    # The three temperature-deviation lines differ only in numbers and zone name,
    # so they must land in a single grouped entry.
    assert digest["distinct_issues"] < 4
    assert digest["completed_successfully"] is True


def test_severe_issues_rank_above_warnings(tmp_path):
    log = tmp_path / "eplusout.err"
    log.write_text(ERR_LOG)
    digest = diagnostics.summarize_error_log(log)
    assert digest["issues"][0]["severity"] == "severe"


def test_digest_size_is_bounded_by_max_entries(tmp_path):
    """A long log with genuinely different messages still yields a fixed-size digest.

    Messages must differ by more than a number here: signatures deliberately strip
    digits, so "issue 1"/"issue 2" are the *same* issue by design.
    """
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf"]
    lines = []
    for i in range(500):
        phrase = " ".join(words[(i + j) % len(words)] for j in range(3))
        lines.append(f"   ** Warning ** {phrase} subsystem {'x' * (i % 40 + 1)} failed")
    log = tmp_path / "eplusout.err"
    log.write_text("\n".join(lines))

    digest = diagnostics.summarize_error_log(log, max_entries=5)
    assert len(digest["issues"]) == 5
    assert digest["distinct_issues"] > 5


def test_identical_messages_differing_only_by_numbers_collapse(tmp_path):
    """The property that makes the digest size independent of simulation length."""
    log = tmp_path / "eplusout.err"
    log.write_text(
        "\n".join(
            f'   ** Warning ** Temperature deviation in Zone="CORE_ZN" of {i}.{i} C'
            for i in range(500)
        )
    )
    digest = diagnostics.summarize_error_log(log)
    assert digest["distinct_issues"] == 1
    assert digest["issues"][0]["count"] == 500


def test_missing_log_reports_cleanly(tmp_path):
    assert "error" in diagnostics.summarize_error_log(tmp_path / "nope.err")


def test_grid_signal_is_deterministic_and_covers_the_day():
    for hour in range(24):
        signal = config.grid_signal(hour)
        assert signal.carbon_intensity > 0
        assert signal.tariff > 0
    assert config.grid_signal(15).is_peak
    assert not config.grid_signal(3).is_peak
    # Wrapping keeps the tools safe against an out-of-range hour from the model.
    assert config.grid_signal(27).hour == 3


def test_registry_exposes_every_tool():
    names = {t["function"]["name"] for t in REGISTRY.chat_tools()}
    assert {
        "get_building_state", "get_grid_signal", "get_building_info",
        "set_zone_setpoints", "read_error_log", "patch_idf", "run_simulation",
    } <= names


def test_unknown_tool_returns_an_error_instead_of_raising():
    result = REGISTRY.call("no_such_tool", {})
    assert "error" in result and "available" in result


def test_malformed_arguments_return_an_error_instead_of_raising():
    assert "error" in REGISTRY.call("set_zone_setpoints", "{not json")


def test_tools_report_cleanly_when_no_simulation_is_attached():
    building.bind_context(None)
    result = REGISTRY.call("get_building_state", {})
    assert "error" in result


def test_patch_idf_refuses_objects_outside_the_whitelist():
    result = REGISTRY.call(
        "patch_idf",
        {"object_type": "BuildingSurface:Detailed", "object_name": "x",
         "field_name": "y", "value": "z"},
    )
    assert "error" in result and "patchable_types" in result


def test_chat_tools_can_be_narrowed_to_the_control_loop_subset():
    """The hot path sends one schema, not seven -- token budget depends on it."""
    only = REGISTRY.chat_tools(only=["set_zone_setpoints"])
    assert len(only) == 1
    assert only[0]["function"]["name"] == "set_zone_setpoints"


# --- resilience of the LLM client ------------------------------------------

from ecoloop.agent.llm import TokenPacer, salvage_tool_call  # noqa: E402


class _Err(Exception):
    pass


LLAMA_8B_FAILURE = _Err(
    "Error code: 400 - {'error': {'message': \"Failed to call a function.\", "
    "'type': 'invalid_request_error', 'code': 'tool_use_failed', "
    "'failed_generation': '<function=set_zone_setpoints>{\"zones\": "
    "{\"Core_ZN\": {\"heat_sp_c\": 20.0, \"cool_sp_c\": 25.0}}, "
    "\"reasoning\": \"cheap power\", \"lighting_scale\": 1.0}'}}"
)

GPT_OSS_FAILURE = _Err(
    "{'code': 'tool_use_failed', 'failed_generation': '{\"name\": "
    "\"set_zone_setpoints\", \"arguments\": {\"zones\": {\"Core_ZN\": "
    "{\"heat_sp_c\": 20, \"cool_sp_c\": 26}}, \"reasoning\": \"peak\"}}'}}"
)


def test_salvages_llama_pseudo_function_syntax():
    """Llama 3.1 8B emits <function=name>{...}; the decision inside is still good."""
    name, args = salvage_tool_call(LLAMA_8B_FAILURE)
    assert name == "set_zone_setpoints"
    assert args["zones"]["Core_ZN"]["cool_sp_c"] == 25.0


def test_salvages_name_arguments_envelope():
    name, args = salvage_tool_call(GPT_OSS_FAILURE)
    assert name == "set_zone_setpoints"
    assert args["zones"]["Core_ZN"]["heat_sp_c"] == 20


def test_does_not_salvage_unrelated_errors():
    assert salvage_tool_call(_Err("RateLimitError: 429 too many tokens")) is None
    assert salvage_tool_call(_Err("Connection reset by peer")) is None


def test_salvaged_calls_still_pass_through_the_guard():
    """Salvaging must not bypass validation -- it dispatches normally."""
    building.bind_context(None)
    name, args = salvage_tool_call(LLAMA_8B_FAILURE)
    result = REGISTRY.call(name, args)
    assert "error" in result  # no simulation attached, so it refuses cleanly


def test_pacer_adopts_the_limit_the_provider_reports():
    pacer = TokenPacer(12000, headroom=0.5)
    assert pacer.budget == 6000
    pacer.adopt_limit(6000)
    assert pacer.limit == 6000 and pacer.budget == 3000
    pacer.adopt_limit(0)          # missing header must not zero the budget
    assert pacer.limit == 6000


def test_both_energyplus_warning_prefixes_collapse_together(tmp_path):
    """E+ writes the same warning two ways; they must not become two entries."""
    log = tmp_path / "eplusout.err"
    log.write_text(
        '   ** Warning ** CalcDoe2DXCoil: Coil "X" - Air-cooled condenser high\n'
        '   *************  ** Warning ** CalcDoe2DXCoil: Coil "X" - Air-cooled '
        "condenser high\n"
    )
    digest = diagnostics.summarize_error_log(log)
    assert digest["distinct_issues"] == 1
    assert digest["issues"][0]["count"] == 2


def test_decision_records_have_a_uniform_shape(monkeypatch):
    """Failure rows must carry the same keys as success rows.

    A short row crashed the dashboard with KeyError: 'latency_s'.
    """
    from ecoloop.agent.supervisor import Supervisor
    from ecoloop.sim.buses import PolicyBus, StateBus, WindowGate

    sup = Supervisor.__new__(Supervisor)
    sup.window_index = 3
    record = sup._decision_record(
        None, latency_s=0.0, ok=False, error="boom", tool_calls=[], policy=None
    )
    assert set(record) == set(Supervisor.DECISION_FIELDS)
    assert record["latency_s"] == 0.0 and record["setpoints"] == {}


def test_first_window_prompt_survives_empty_history():
    """window_digest returns a degenerate dict with no history; user_message
    must still produce a usable prompt. This lost window 1 on every run."""
    from ecoloop.agent import prompts

    digest = prompts.window_digest([], [])
    msg = prompts.user_message(digest, {"current": {}, "next_4_hours": []}, 1)
    assert "set_zone_setpoints" in msg and msg.strip()
