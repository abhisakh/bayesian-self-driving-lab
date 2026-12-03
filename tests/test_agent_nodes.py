"""Tests for the agent's steps. No LangGraph and no real LLM needed."""

from pathlib import Path

import numpy as np
import pytest

from bsdl.agent.nodes import (
    MAX_ATTEMPTS,
    SafetyRules,
    check,
    facts_for_llm,
    format_report,
    route_after_check,
    run_plain,
)
from bsdl.bo import to_unit

LOG = str(Path(__file__).resolve().parents[1] / "examples" / "example_lab_log.csv")


class FakeLLM:
    """Records what it was sent and replies with fixed text."""

    def __init__(self, reply="Fake explanation."):
        self.reply, self.calls = reply, []

    def invoke(self, messages):
        self.calls.append(messages)
        return type("Msg", (), {"content": self.reply})()


class TruncatingLLM:
    """Replies like a provider that ran out of output tokens."""

    def invoke(self, messages):
        return type("Msg", (), {"content": "This recipe was chosen because",
                                "response_metadata": {"finish_reason": "MAX_TOKENS"}})()


class BrokenLLM:
    def invoke(self, messages):
        raise TimeoutError("no internet")


# --- the whole flow ---------------------------------------------------------------


def test_agent_proposes_a_recipe_inside_bounds():
    state = run_plain({"log_path": LOG, "seed": 0})
    p = state["proposal"]
    assert not state["issues"]
    assert -1.0 <= p["V_F"] <= -0.3 and 5 <= p["frequency"] <= 500
    assert state["llm_used"] is False  # no LLM given -> template text
    assert "Suggested next experiment" in format_report(state)


def test_agent_is_reproducible():
    a = run_plain({"log_path": LOG, "seed": 3})
    b = run_plain({"log_path": LOG, "seed": 3})
    assert a["proposal"] == b["proposal"]


def test_domain_rule_is_respected():
    state = run_plain({"log_path": LOG, "seed": 0, "rules": SafetyRules(v_f_max=-0.68)})
    assert state["proposal"]["V_F"] <= -0.68
    assert not state["issues"]


def test_impossible_rules_stop_after_max_attempts_and_ask_a_human():
    # No recipe can have V_F below -1.5 V: every proposal is rejected.
    state = run_plain({"log_path": LOG, "seed": 0, "rules": SafetyRules(v_f_max=-1.5)})
    assert state["attempts"] == MAX_ATTEMPTS
    assert state["issues"]
    assert "human" in format_report(state).lower()
    assert len(state["excluded"]) == MAX_ATTEMPTS  # each rejected point is excluded


# --- single steps -------------------------------------------------------------------


def _state_with_proposal(V_F, f, d, failed=()):
    return {
        "proposal": {"V_F": V_F, "frequency": f, "duty_cycle": d},
        "proposal_unit": to_unit(V_F, f, d),
        "failed_unit": np.array([to_unit(*r) for r in failed]) if failed else np.empty((0, 3)),
        "excluded": [],
        "attempts": 1,
    }


def test_check_rejects_recipe_next_to_a_failed_run():
    s = _state_with_proposal(-0.60, 121.0, 0.30, failed=[(-0.60, 120.0, 0.30)])
    out = check(s)
    assert any("FAILED" in i for i in out["issues"])
    assert len(out["excluded"]) == 1


def test_check_accepts_a_normal_recipe():
    assert check(_state_with_proposal(-0.85, 33.0, 0.2))["issues"] == []


def test_routing_is_plain_code():
    assert route_after_check({"issues": [], "attempts": 1}) == "explain"
    assert route_after_check({"issues": ["x"], "attempts": 1}) == "propose"
    assert route_after_check({"issues": ["x"], "attempts": MAX_ATTEMPTS}) == "explain"


# --- the LLM's role -------------------------------------------------------------------


def test_llm_gets_only_a_summary_not_raw_data():
    llm = FakeLLM()
    run_plain({"log_path": LOG, "seed": 0, "llm": llm})
    sent = str(llm.calls[0])
    assert "S001" not in sent and "reference recipe" not in sent  # no rows from the log
    assert "predicted_score" in sent and "main_driver" in sent


def test_llm_cannot_change_the_recipe():
    liar = FakeLLM(reply="Run V_F = +5.000 V at 9999 Hz!")
    state = run_plain({"log_path": LOG, "seed": 0, "llm": liar})
    report = format_report(state)
    p = state["proposal"]
    assert f"V_F = {p['V_F']:+.3f} V" in report  # recipe line comes from BO
    assert state["llm_used"] is True


def test_truncated_answer_is_detected_and_flagged():
    # Lesson from the second real Gemini run: the text stopped mid-sentence.
    state = run_plain({"log_path": LOG, "seed": 0, "llm": TruncatingLLM()})
    assert state["llm_truncated"] is True
    assert "cut off" in state["explanation"]


def test_complete_answer_is_not_flagged():
    state = run_plain({"log_path": LOG, "seed": 0, "llm": FakeLLM()})
    assert state["llm_truncated"] is False


def test_broken_llm_falls_back_to_template_and_says_why():
    waits = []
    state = run_plain({"log_path": LOG, "seed": 0, "llm": BrokenLLM(), "sleep": waits.append})
    assert state["llm_used"] is False
    assert "LLM unavailable: timeout" in state["explanation"]
    assert [e.kind for e in state["llm_errors"]] == ["timeout", "timeout"]  # retried once
    assert len(waits) == 1
    assert "[LLM call failed: timeout" in format_report(state)


def test_exploration_vs_exploitation_is_computed_not_guessed():
    state = run_plain({"log_path": LOG, "seed": 0})
    f = facts_for_llm(state)
    expected = "exploration" if state["ei_exploration"] > state["ei_exploitation"] else "exploitation"
    assert f["main_driver"].startswith(expected)


def test_facts_are_rounded_and_unambiguous():
    # Lessons from the first real Gemini run: it quoted "41.05 Hz" and "90.488",
    # and turned 'attempts' + 'n_failed' into a false story ("attempt 10").
    f = facts_for_llm(run_plain({"log_path": LOG, "seed": 0}))
    p = f["proposed_recipe"]
    assert isinstance(p["frequency_Hz"], int) and isinstance(p["predicted_score"], int)
    assert p["V_F_volts"] == round(p["V_F_volts"], 2)
    assert "attempts" not in f and "n_failed" not in f
    assert f["proposals_rejected_before_this_one"] == 0
    assert 0 <= f["share_of_choice_due_to_exploration_percent"] <= 100


def test_lab_checks_come_from_code_not_from_the_llm():
    # Lesson from the third real Gemini run: its only "advice" was to check that
    # the safety rules had accepted the recipe, which the code already did.
    llm = FakeLLM()
    state = run_plain({"log_path": LOG, "seed": 0, "llm": llm,
                       "rules": SafetyRules(v_f_max=-0.68)})
    sent = str(llm.calls[0])
    assert "checks_for_the_scientist" in sent
    assert "recipe_accepted_by_safety_rules" not in sent and "safety_rule_problems" not in sent
    checks = facts_for_llm(state)["checks_for_the_scientist"]
    assert any("uncertain" in c for c in checks)  # proposal has +/-16


def test_onset_check_appears_only_near_the_limit():
    from bsdl.agent.nodes import scientist_checks

    base = {"proposal": {"V_F": -0.70, "uncertainty": 2.0}, "proposal_unit": to_unit(-0.70, 33, 0.2),
            "failed_unit": np.empty((0, 3)), "rules": SafetyRules(v_f_max=-0.68)}
    assert any("onset" in c for c in scientist_checks(base))
    far = {**base, "proposal": {"V_F": -0.90, "uncertainty": 2.0}}
    assert not any("onset" in c for c in scientist_checks(far))


def test_prompt_asks_for_plain_text_and_exact_numbers():
    from bsdl.agent.nodes import SYSTEM_PROMPT

    assert "no Markdown" in SYSTEM_PROMPT and "no LaTeX" in SYSTEM_PROMPT
    assert "80 words" in SYSTEM_PROMPT and "names of the fact fields" in SYSTEM_PROMPT
    assert "quote numbers exactly" in SYSTEM_PROMPT


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_excluded_regions_are_never_proposed_again(seed):
    state = run_plain({"log_path": LOG, "seed": seed, "rules": SafetyRules(v_f_max=-1.5)})
    xs = np.array(state["excluded"])
    for i in range(len(xs)):
        for j in range(i):
            assert np.linalg.norm(xs[i] - xs[j]) >= 0.05
