"""
The agent as a LangGraph state graph. All logic lives in nodes.py; this file
only declares the state and wires the steps together:

    START -> load_log -> propose -> check --(ok)--------------> explain -> END
                            ^          |
                            +-(retry)--+   (rejected, < MAX_ATTEMPTS)
                                       +-(rejected 3x)--------> explain (needs a human)

Routing after `check` is plain Python (route_after_check), not an LLM.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from bsdl.agent.nodes import check, explain, load_log, propose, route_after_check


class AgentState(TypedDict, total=False):
    # inputs
    log_path: str
    seed: int
    noise_sd: float | None
    rules: Any  # SafetyRules
    llm: Any  # any chat model with .invoke(messages), or None
    sleep: Any  # wait function used between LLM retries (tests pass a no-op)
    # filled in by the nodes
    data: Any
    failed_unit: Any
    n_usable: int
    n_failed: int
    attempts: int
    excluded: list
    issues: list
    proposal_unit: Any
    proposal: dict
    best_so_far: dict
    ei_exploitation: float
    ei_exploration: float
    noise_source: str
    explanation: str
    llm_used: bool
    llm_errors: list
    llm_truncated: bool


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("load_log", load_log)
    g.add_node("propose", propose)
    g.add_node("check", check)
    g.add_node("explain", explain)

    g.add_edge(START, "load_log")
    g.add_edge("load_log", "propose")
    g.add_edge("propose", "check")
    g.add_conditional_edges("check", route_after_check, {"propose": "propose", "explain": "explain"})
    g.add_edge("explain", END)
    return g.compile()


def run_agent(log_path: str, llm=None, rules=None, seed: int = 0, noise_sd=None) -> dict:
    """Run the agent once and return the final state."""
    app = build_graph()
    return app.invoke(
        {"log_path": log_path, "llm": llm, "rules": rules, "seed": seed, "noise_sd": noise_sd}
    )
