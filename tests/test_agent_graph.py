"""
The LangGraph version must behave exactly like the plain version.
Skipped automatically where LangGraph is not installed.
"""

from pathlib import Path

import pytest

pytest.importorskip("langgraph")
fake_models = pytest.importorskip("langchain_core.language_models.fake_chat_models")

from bsdl.agent.graph import build_graph, run_agent  # noqa: E402
from bsdl.agent.nodes import MAX_ATTEMPTS, SafetyRules, run_plain  # noqa: E402

LOG = str(Path(__file__).resolve().parents[1] / "examples" / "example_lab_log.csv")


def test_graph_compiles_with_expected_nodes():
    nodes = set(build_graph().get_graph().nodes)
    assert {"load_log", "propose", "check", "explain"} <= nodes


def test_graph_matches_plain_version():
    g = run_agent(LOG, seed=0)
    p = run_plain({"log_path": LOG, "seed": 0})
    assert g["proposal"] == p["proposal"]
    assert g["explanation"] == p["explanation"]


def test_graph_retry_loop_and_human_handover():
    g = run_agent(LOG, rules=SafetyRules(v_f_max=-1.5), seed=0)
    assert g["attempts"] == MAX_ATTEMPTS and g["issues"]


def test_graph_with_langchain_fake_chat_model():
    llm = fake_models.FakeListChatModel(responses=["A careful exploration step."])
    g = run_agent(LOG, llm=llm, seed=0)
    assert g["llm_used"] is True
    assert g["explanation"] == "A careful exploration step."
