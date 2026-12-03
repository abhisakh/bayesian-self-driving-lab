"""
Run the experiment-planning agent on a lab log.

    python scripts/agent_suggest.py examples/example_lab_log.csv
    python scripts/agent_suggest.py examples/example_lab_log.csv --llm gemini --max-vf -0.68

--llm gemini needs (in .env or the environment):
    GOOGLE_API_KEY=...      your Gemini API key
    GEMINI_MODEL=...        a model name from Google AI Studio (e.g. a current "flash" model)
Without --llm, or if the LLM call fails, a template explanation is used.
"""

import argparse
import os

from bsdl.agent.nodes import SafetyRules, format_report, run_plain


def make_gemini(model: str | None):
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI

    load_dotenv()  # reads GOOGLE_API_KEY / GEMINI_MODEL from .env
    model = model or os.environ.get("GEMINI_MODEL")
    if not os.environ.get("GOOGLE_API_KEY"):
        raise SystemExit("GOOGLE_API_KEY is not set (put it in .env).")
    if not model:
        raise SystemExit("Set GEMINI_MODEL in .env or pass --model (see Google AI Studio for names).")
    # max_retries=0: LangChain's own retries are blind; bsdl.agent.llm_errors
    # classifies each failure and retries only when that makes sense.
    # No temperature: some Gemini models use fixed sampling settings and ignore it.
    # max_output_tokens: room for ~80 words plus any internal "thinking" tokens;
    # if it is still exceeded, the agent detects and flags the cut-off.
    return ChatGoogleGenerativeAI(model=model, max_retries=0, timeout=30, max_output_tokens=1024)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("log", help="experiment log CSV")
    ap.add_argument("--llm", choices=["none", "gemini"], default="none")
    ap.add_argument("--model", default=None, help="Gemini model name (overrides GEMINI_MODEL)")
    ap.add_argument("--max-vf", type=float, default=None,
                    help="safety rule: never propose V_F above this, e.g. -0.68 (Cu onset)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    llm = make_gemini(args.model) if args.llm == "gemini" else None
    inputs = {"log_path": args.log, "llm": llm, "rules": SafetyRules(v_f_max=args.max_vf),
              "seed": args.seed}
    try:
        from bsdl.agent.graph import build_graph

        state = build_graph().invoke(inputs)
        engine = "LangGraph"
    except ImportError:
        state = run_plain(inputs)
        engine = "plain Python (LangGraph not installed)"

    print(f"[agent engine: {engine}; {state['n_usable']} usable experiments, "
          f"{state['n_failed']} failed; noise: {state['noise_source']}]\n")
    print(format_report(state))


if __name__ == "__main__":
    main()
