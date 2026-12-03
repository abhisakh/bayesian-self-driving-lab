"""
The agent's steps as plain functions ("nodes"). No LangGraph in this file, so
every step can be tested on its own. graph.py only wires them together.

Division of labour (the key design rule):
  * BO (maths)         decides WHICH recipe to propose.
  * Rules (plain code) decide whether the proposal is ACCEPTABLE.
  * The LLM            only EXPLAINS the decision in plain language.
The recipe that is reported always comes from the state, never from LLM text.

Every node takes the current state (a dict) and returns a dict of updates.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from bsdl.agent.llm_errors import invoke_with_policy
from bsdl.bo import Y_SCALE, ei_parts, fit_gp, from_unit, suggest_next, to_unit
from bsdl.lab_data import load_experiments, to_training_data
from bsdl.space import BOUNDS, KNOBS

MAX_ATTEMPTS = 3


@dataclass
class SafetyRules:
    """
    Rules a human would apply before running a suggested recipe.

    v_f_max          : do not propose V_F above this (V). E.g. -0.68 V, the Cu
                       deposition onset from cyclic voltammetry: above it,
                       nothing deposits, so the experiment would be wasted.
                       None = rule switched off.
    failed_radius    : do not propose a recipe this close (unit-cube distance)
                       to a run that FAILED in the log.
    """

    v_f_max: float | None = None
    failed_radius: float = 0.08
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Node 1: read the experiment log
# ---------------------------------------------------------------------------


def load_log(state: dict) -> dict:
    df = load_experiments(state["log_path"])
    data = to_training_data(df, noise_sd=state.get("noise_sd"))
    failed = df[df["status"] != "ok"][KNOBS].to_numpy(dtype=float)
    failed_unit = np.array([to_unit(*row) for row in failed]) if len(failed) else np.empty((0, 3))
    return {
        "data": data,
        "failed_unit": failed_unit,
        "n_usable": len(data.scores),
        "n_failed": len(failed),
        "excluded": [],
        "attempts": 0,
        "issues": [],
    }


# ---------------------------------------------------------------------------
# Node 2: BO proposes a recipe
# ---------------------------------------------------------------------------


def propose(state: dict) -> dict:
    data = state["data"]
    seed = state.get("seed", 0)
    gp = fit_gp(data.X, data.scores, seed, noise_sd=data.noise_sd, point_sd=data.point_sd)
    rng = np.random.default_rng(seed + state["attempts"])  # new candidates on each retry
    excluded = np.array(state["excluded"]) if state["excluded"] else None
    x = suggest_next(gp, data.X, rng, acquisition="ei", exclude=excluded)

    mu, sd = gp.predict(x[None, :], return_std=True)
    mu_meas = gp.predict(data.X)
    best = float(np.max(mu_meas))
    exploit, explore = ei_parts(float(mu[0]), float(sd[0]), best)
    i_best = int(np.argmax(mu_meas))

    return {
        "attempts": state["attempts"] + 1,
        "proposal_unit": x,
        "proposal": {
            **from_unit(x),
            "predicted": float(mu[0]) * Y_SCALE,
            "uncertainty": float(sd[0]) * Y_SCALE,
        },
        "best_so_far": {
            **from_unit(data.X[i_best]),
            "predicted": best * Y_SCALE,
            "uncertainty": float(gp.predict(data.X[i_best : i_best + 1], return_std=True)[1][0])
            * Y_SCALE,
        },
        "ei_exploitation": exploit * Y_SCALE,
        "ei_exploration": explore * Y_SCALE,
        "noise_source": data.noise_source,
    }


# ---------------------------------------------------------------------------
# Node 3: plain-code safety checks
# ---------------------------------------------------------------------------


def check(state: dict) -> dict:
    rules: SafetyRules = state.get("rules") or SafetyRules()
    p, x = state["proposal"], state["proposal_unit"]
    issues = []
    for knob, (lo, hi) in BOUNDS.items():
        if not lo <= p[knob] <= hi:
            issues.append(f"{knob} = {p[knob]:.3g} is outside the allowed range [{lo}, {hi}]")
    if rules.v_f_max is not None and p["V_F"] > rules.v_f_max:
        issues.append(
            f"V_F = {p['V_F']:.3f} V is above {rules.v_f_max} V, where no deposition is expected"
        )
    failed = state["failed_unit"]
    if len(failed):
        d = float(np.min(np.linalg.norm(failed - x, axis=1)))
        if d < rules.failed_radius:
            issues.append("too close to a recipe that FAILED in the log")
    update = {"issues": issues}
    if issues:
        update["excluded"] = state["excluded"] + [x]
    return update


def route_after_check(state: dict) -> str:
    """Plain-code routing (no LLM): accept, retry, or hand over to a human."""
    if not state["issues"]:
        return "explain"
    if state["attempts"] < MAX_ATTEMPTS:
        return "propose"
    return "explain"  # explain() reports that a human must decide


# ---------------------------------------------------------------------------
# Node 4: explanation (LLM, with a template fallback)
# ---------------------------------------------------------------------------


def scientist_checks(state: dict) -> list[str]:
    """
    Things the scientist should verify before running the proposal, decided by
    CODE from the data (the LLM knows nothing about the lab, so it must not
    invent lab advice; it only puts these into words).
    """
    p, x = state["proposal"], state["proposal_unit"]
    rules: SafetyRules = state.get("rules") or SafetyRules()
    checks = []
    if p["uncertainty"] >= 10:
        checks.append(
            f"The prediction is uncertain (plus/minus {round(p['uncertainty'])}); if the "
            "result is surprisingly good, repeat the run before trusting it."
        )
    if rules.v_f_max is not None and p["V_F"] > rules.v_f_max - 0.05:
        checks.append(
            f"V_F is within 50 mV of the {rules.v_f_max} V deposition-onset limit; confirm "
            "the onset with a fresh cyclic voltammogram of this electrolyte batch."
        )
    failed = state["failed_unit"]
    if len(failed) and float(np.min(np.linalg.norm(failed - x, axis=1))) < 0.2:
        checks.append("A similar recipe failed earlier; watch the potentiostat for overload.")
    if not checks:
        checks.append(
            "Confirm the electrolyte batch and reference electrode are the same as in "
            "earlier runs, so the result is comparable."
        )
    return checks


def _recipe_for_llm(r: dict) -> dict:
    """Round to the precision a scientist would quote (no false precision)."""
    return {
        "V_F_volts": round(r["V_F"], 2),
        "frequency_Hz": round(r["frequency"]),
        "duty_cycle_percent": round(100 * r["duty_cycle"]),
        "predicted_score": round(r["predicted"]),
        "uncertainty_plus_minus": round(r["uncertainty"]),
    }


def facts_for_llm(state: dict) -> dict:
    """
    The ONLY information the LLM sees: a small summary, no raw data.
    Field names are deliberately self-explanatory
    """
    exploit, explore = state["ei_exploitation"], state["ei_exploration"]
    total = max(exploit, 0.0) + max(explore, 0.0)
    share = 100 * max(explore, 0.0) / total if total > 0 else 0.0
    driver = "exploration (high uncertainty)" if explore > exploit else "exploitation (high predicted quality)"
    return {
        "recipe_accepted_by_safety_rules": not state["issues"],
        "safety_rule_problems": state["issues"],
        "proposals_rejected_before_this_one": state["attempts"] - 1,
        "successful_experiments_in_log": state["n_usable"],
        "failed_runs_in_log": state["n_failed"],
        "how_measurement_noise_was_estimated": state["noise_source"],
        "proposed_recipe": _recipe_for_llm(state["proposal"]),
        "best_recipe_so_far": _recipe_for_llm(state["best_so_far"]),
        "main_driver": driver,
        "share_of_choice_due_to_exploration_percent": round(share),
        "checks_for_the_scientist": scientist_checks(state) if not state["issues"] else [],
    }


# Facts used only by code (template, report), never sent to the LLM: the LLM is
# only called for accepted recipes, and it kept repeating them as "advice".
CODE_ONLY_FACTS = ("recipe_accepted_by_safety_rules", "safety_rule_problems")


def llm_facts(f: dict) -> dict:
    return {k: v for k, v in f.items() if k not in CODE_ONLY_FACTS}


SYSTEM_PROMPT = (
    "You explain the next experiment chosen by a Bayesian-optimisation system for "
    "pulse electrodeposition of nanowires (knobs: forward potential V_F in volts vs "
    "Ag/AgCl, pulse frequency in Hz, duty cycle in percent). The quality score runs "
    "0-100. Use ONLY the facts given and quote numbers exactly as given (they are "
    "already rounded). Do not invent numbers or events, do not suggest a different "
    "recipe, and do not claim certainty the facts do not support. Do not mention the "
    "names of the fact fields. Write plain text only: no Markdown, no LaTeX, no bullet "
    "points. In at most 80 words, in complete sentences: say why "
    "this recipe was chosen, how confident the model is (predicted score plus/minus "
    "uncertainty), whether it is mainly exploration or exploitation, and what the "
    "scientist should check before running it, taken ONLY from checks_for_the_scientist."
)


def template_explanation(f: dict) -> str:
    """Used when no LLM is configured or the LLM call fails."""
    p, b = f["proposed_recipe"], f["best_recipe_so_far"]
    if not f["recipe_accepted_by_safety_rules"]:
        return (
            f"No acceptable recipe after {f['proposals_rejected_before_this_one'] + 1} "
            "proposals. Last problem(s): "
            + "; ".join(f["safety_rule_problems"])
            + ". A human should review the search space or the safety rules."
        )
    return (
        f"Based on {f['successful_experiments_in_log']} experiments, the model expects a "
        f"score of {p['predicted_score']} ± {p['uncertainty_plus_minus']} for this recipe "
        f"(best so far: {b['predicted_score']} ± {b['uncertainty_plus_minus']}). "
        f"This step is driven mainly by {f['main_driver']}; "
        f"{f['share_of_choice_due_to_exploration_percent']} % of the choice comes from exploration. "
        f"Before running: {' '.join(f['checks_for_the_scientist'])}"
    )


def explain(state: dict) -> dict:
    f = facts_for_llm(state)
    llm = state.get("llm")
    if llm is None or not f["recipe_accepted_by_safety_rules"]:
        return {"explanation": template_explanation(f), "llm_used": False, "llm_errors": []}
    messages = [("system", SYSTEM_PROMPT), ("human", f"Facts (JSON): {llm_facts(f)}")]
    sleep = state.get("sleep", time.sleep)  # tests pass a no-op sleep
    reply, errors = invoke_with_policy(llm, messages, max_retries=1, sleep=sleep)
    if reply is None:
        last = errors[-1]
        return {
            "explanation": template_explanation(f)
            + f" (LLM unavailable: {last.kind}. {last.advice})",
            "llm_used": False,
            "llm_errors": errors,
        }
    text = getattr(reply, "content", str(reply))
    if isinstance(text, list):  # some providers return content blocks
        text = " ".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in text)
    text = text.strip()
    truncated = was_truncated(reply)
    if truncated:
        text += " [...] (explanation cut off: the LLM hit its output-length limit)"
    return {"explanation": text, "llm_used": True, "llm_errors": errors, "llm_truncated": truncated}


def was_truncated(reply) -> bool:
    """
    Did the LLM stop because it ran out of output tokens, rather than finishing?
    Providers report this as a 'finish reason' in the reply's metadata
    (Gemini: MAX_TOKENS; OpenAI-style: length).
    """
    meta = getattr(reply, "response_metadata", None) or {}
    reason = str(meta.get("finish_reason") or meta.get("stop_reason") or "").upper()
    return reason in {"MAX_TOKENS", "LENGTH", "MAX_OUTPUT_TOKENS"}


# ---------------------------------------------------------------------------
# Same flow without LangGraph (used by tests and as a fallback)
# ---------------------------------------------------------------------------


def run_plain(state: dict) -> dict:
    """Executes exactly the graph in graph.py, with an ordinary loop."""
    state = {**state, **load_log(state)}
    while True:
        state = {**state, **propose(state)}
        state = {**state, **check(state)}
        if route_after_check(state) == "explain":
            break
    return {**state, **explain(state)}


def format_report(state: dict) -> str:
    """Human-readable result. Recipe numbers come from the state, not the LLM."""
    lines = []
    if state["issues"]:
        lines.append(f"NO RECIPE ACCEPTED after {state['attempts']} attempt(s) — human review needed.")
    else:
        p = state["proposal"]
        lines.append("Suggested next experiment:")
        lines.append(
            f"  V_F = {p['V_F']:+.3f} V, frequency = {p['frequency']:.1f} Hz, "
            f"duty cycle = {p['duty_cycle']:.2f}"
        )
        lines.append(f"  model expects {p['predicted']:.1f} ± {p['uncertainty']:.1f}")
        if state["attempts"] > 1:
            lines.append(f"  ({state['attempts'] - 1} earlier proposal(s) rejected by the safety rules)")
    source = "LLM" if state.get("llm_used") else "template"
    lines += ["", f"Explanation ({source}):", "  " + state["explanation"]]
    for e in state.get("llm_errors", []):
        retried = f", retried after {e.wait_s:.0f} s" if e.retry else ", not retried"
        lines.append(f"  [LLM call failed: {e.kind}{retried}]")
    return "\n".join(lines)
