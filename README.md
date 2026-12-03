# Bayesian optimization for a simulated self-driving electrodeposition lab

![tests](https://github.com/abhisakh/bayesian-self-driving-lab/actions/workflows/tests.yml/badge.svg)

A small, from-scratch-ish **Bayesian optimization (BO)** loop that chooses
pulse-electrodeposition experiments one at a time, compared fairly against
random and grid search.

> **Everything here is SIMULATED.** The "lab" is a hand-built function whose
> shape is motivated by a real experiment, not a model fitted to measured data.
> The results show how the *search methods* behave; they say nothing new about
> the chemistry.

The motivating experiment is my own work on pulse electrodeposition of
Cu–thiourea nanowires (A. Sarma et al., *RSC Advances* **9**, 31900 (2019),
[doi:10.1039/c9ra04293h](https://doi.org/10.1039/c9ra04293h)), where I tuned the
forward potential and pulse frequency **by hand**. This project asks: how many
experiments would a BO-driven robot need to find a good recipe instead?

> **Want to use this with a real robot or lab?** Read the
> **[Real-lab guide (docs/REAL_LAB_GUIDE.md)](docs/REAL_LAB_GUIDE.md)**: what to
> record on the potentiostat and SEM, how to turn images into a score, how
> measurement noise enters the model, and a step-by-step worked example.

**Contents:**
[Headline result](#headline-result-simulated-30-independent-campaigns-30-experiments-each) ·
[The simulated lab](#the-simulated-lab) ·
[Method](#method) ·
[Lessons from debugging](#lessons-from-debugging-and-what-was-changed) ·
[Using it with a real lab](#using-it-with-a-real-lab) ·
[Experiment-planning agent](#experiment-planning-agent-langgraph) ·
[Limits](#limits-please-read) ·
[Next steps](#next-steps) ·
[Credits](#credits-and-data-sources) ·
[Run it](#run-it) ·
[Repository layout](#repository-layout)

## Headline result (simulated, 30 independent campaigns, 30 experiments each)

![comparison](figures/comparison_curves.png)

| Method | Campaigns reaching 95 % of optimum | Experiments needed (median, IQR) | Final pick, true quality: median (worst) |
|---|---|---|---|
| BO, Expected Improvement | 25 / 30 | 17 (15–20) | 94.8 (0.8) |
| BO, UCB (κ = 2) | 23 / 30 | 17 (13.5–19.5) | 94.9 (13.4) |
| Random search | 2 / 30 | 12.5 (only 2 campaigns) | 51.4 (16.7) |
| Grid search (3 levels/knob, 27 runs) | 0 / 30 | – | 59.5 (59.5) |

Optimum of the simulated landscape: 96.3; 95 % target: 91.5.

In this simulation BO usually finds a near-optimal recipe in under 20
experiments, while random and grid search almost never do within 30.
**BO is not guaranteed to work:** about 1 campaign in 6 still failed to find the
good region (see *Limits*). EI and UCB perform about the same here.

## The simulated lab

Three knobs (reverse potential fixed at 0 V, as in the paper):

| Knob | Range | Notes |
|---|---|---|
| Forward potential V_F | −1.0 … −0.3 V vs Ag/AgCl | range explored in the paper |
| Pulse frequency | 5 … 500 Hz | range explored in the paper; searched on a log scale |
| Duty cycle | 0.05 … 0.5 | assumed range; the paper used 0.2 |

The noise-free quality score (0–100) is a product of five factors, each between 0 and 1:

```
quality = 100 × deposits × no_side_reactions × good_V × good_f × good_duty
```

![model](figures/model_factors.png)

**Assumptions** (also listed in `src/bsdl/simulator.py` as `ASSUMPTIONS`):

- The objective is a hand-built function, **not** a model fitted to data.
- No deposition above about −0.68 V (smooth switch-on), motivated by the Cu
  reduction peak in the paper's cyclic voltammetry.
- Quality is penalised below about −0.95 V (assumed side reactions such as
  hydrogen evolution).
- The best region is placed **by construction** near the paper's hand-tuned
  recipe (−0.85 V, 33 Hz, 20 % duty). BO finding it does **not** validate the
  paper; it only shows BO can find a known optimum efficiently.
- Frequency acts on a log scale (window centred at 33 Hz, width 0.35 decades).
- Assumed interaction: a longer duty cycle shifts the best V_F slightly less negative.
- Gaussian measurement noise, SD = 3 score points; measured scores clipped to 0–100.
- Optional (noise-scenario demo only): noise rising to SD 12 near the deposition onset.
- One experiment at a time, each costs one unit, no failed runs.

## Method

**Coordinates.** All knobs are mapped to [0, 1]; frequency on a log scale.
Every method (BO and baselines) searches in the same coordinates.

**Surrogate model.** scikit-learn `GaussianProcessRegressor` with
`Constant × Matérn(ν = 2.5)` (one length scale per knob) `+ White noise`.

**Acquisition.** Expected Improvement (EI) or Upper Confidence Bound (UCB, κ = 2),
maximised over 5000 random candidate recipes per step (simple, and adequate in 3D).
EI's "best so far" is the GP's *predicted* best at measured points, not the
luckiest single measurement.

**Loop.** 5 space-filling (Latin hypercube) experiments, then 25 BO experiments.

**Baselines.** Random search (uniform in the unit cube); grid search
(cell-centred, largest full grid within the budget, run in shuffled order).

**Evaluation.** After each experiment we ask: *if we stopped now and picked the
recipe with the highest **measured** score, how good is it **really**?* This is
what a scientist could actually do and it penalises being fooled by noise.
Each method is run with 30 seeds; plots show median and 25–75 % range.

### What the GP learned in one campaign

![gp map](figures/gp_map.png)

Left: hidden truth. Middle: GP mean. Right: GP uncertainty. Points are all 30
experiments of one BO run, projected onto the 20 %-duty slice.

## Lessons from debugging (and what was changed)

The first version of BO **failed completely in 6 of 30 campaigns**. Two causes:

1. **Chasing noise.** When all starting experiments landed where nothing
   deposits, the GP's automatic rescaling (`normalize_y=True`) turned a
   5-point noise blip into an apparent peak, and BO exploited it for 20 runs.
2. **"Everything is flat."** With only failures to learn from, the GP chose
   very long length scales; it was then uncertain only at the corners of the
   box, and BO spent its budget there.

Changes, all based on knowledge available *before* a campaign:

- Keep the known 0–100 score scale with prior mean 0 ("most recipes fail").
- Fix the noise level near the instrument noise (in a real lab: measure it by
  repeating one recipe a few times).
- Limit length scales to ≤ half of each knob's range (a knob with no effect
  within its range would not be a knob).
- Space-filling initial design instead of purely random.

**These choices were made after seeing failures on seeds 0–29.** To avoid
reporting numbers the method was tuned on, all results above use fresh
seeds 100–129.

## Using it with a real lab

The same BO code can drive real experiments through a simple ask–tell loop:
you log each run in a CSV (recipe, score, optional per-sample uncertainty), and
`scripts/suggest_next.py` reads the log and suggests the next recipe.
**[docs/REAL_LAB_GUIDE.md](docs/REAL_LAB_GUIDE.md)** explains what to record on
the potentiostat and SEM, how to turn images into a score, the three ways to
give the model the measurement noise (measured from repeats, repeats during the
campaign, per-sample SD from several SEM fields), and a step-by-step worked example.

```bash
python scripts/suggest_next.py examples/example_lab_log.csv   # simulated example log
```

## Experiment-planning agent (LangGraph)

A small agent wraps the BO loop for real-lab use. The division of labour is strict:

| Part | Decides | Implemented as |
|---|---|---|
| **BO** | *which* recipe to propose | GP + Expected Improvement |
| **Safety rules** | whether the proposal is *acceptable* (inside ranges, below the Cu deposition onset, not next to a failed run) | plain Python |
| **Routing** | accept / ask BO again (rejected region excluded) / hand over to a human after 3 rejections | plain Python |
| **What to check before running** | e.g. "uncertain: repeat if surprisingly good", "near onset: run a fresh CV" | plain Python, from the data |
| **LLM** (Gemini, optional) | nothing; it only *explains* the decision in plain language | LangChain chat model |

```
START → load_log → propose (BO) → check (rules) ──ok──→ explain (LLM or template) → END
                       ▲                │
                       └──── retry ◄────┘   (rejected; after 3 rejections: "needs a human")
```

Design choices, each backed by tests:

- The printed recipe always comes from BO, never from LLM text (a test uses a fake LLM that
  "suggests" +5 V; the recipe is unaffected).
- The LLM receives only a small, rounded summary, never the raw log.
- Whether a step is exploration or exploitation is **computed** by splitting Expected
  Improvement into its two terms, not guessed by the LLM.
- LLM failures are **classified** (rate limit, daily quota, bad key, wrong model, network,
  timeout, server, blocked) and retried at most once, and only when retrying can help;
  truncated answers are detected and flagged. Without an LLM, or when it fails, a template
  explanation is used, so the agent always works.
- Each fix to the LLM interface came from a real Gemini run that went wrong (an invented
  "attempt 10", false precision, Markdown in a terminal, a cut-off answer, advice that
  repeated an internal field name) and is kept as a regression test.

```bash
pip install -e ".[agent]"     # LangGraph + Gemini connector + python-dotenv
# .env: GOOGLE_API_KEY=...  and  GEMINI_MODEL=<model name from Google AI Studio>
python scripts/agent_suggest.py examples/example_lab_log.csv --max-vf -0.68               # template explanation
python scripts/agent_suggest.py examples/example_lab_log.csv --max-vf -0.68 --llm gemini  # LLM explanation
```

## Limits (please read)

- **Simulated objective.** The landscape is smooth, has a single peak and is
  placed where I put it. Real responses can have several optima, sharp
  transitions and drift.
- **Low dimension.** Three continuous knobs. Real formulation problems add
  concentrations, additives, temperature and categorical choices (which
  electrolyte, which substrate), where plain GP-BO scales less well.
- **Still fails sometimes.** ~1 in 6 BO campaigns never found the good region
  in 30 experiments, because that region is a small fraction of the search box.
- **Priors matter.** Results depend on GP settings chosen with domain knowledge;
  different settings could be better or worse.
- **Simple acquisition optimisation.** The acquisition is maximised over random
  candidates, not with a gradient-based optimiser.

### What would change with a real robot

- **Batch experiments.** Robots often run several cells in parallel → batch
  acquisition (e.g. q-EI, Kriging believer).
- **Failed runs.** Experiments that crash or give no wire → a separate
  feasibility (classification) model, so BO learns to avoid them.
- **Constraints.** Safety or hardware limits on potential, current or time →
  constrained BO.
- **Multiple objectives.** Quality vs. deposition time vs. material cost →
  multi-objective BO with a Pareto front.
- **Real noise.** Noise that varies across recipes, outliers, instrument drift
  (partly handled: see the noise scenarios in the real-lab guide).
- **Prior knowledge from humans or literature.** E.g. restricting V_F below the
  CV onset, or warm-starting from published recipes; this is where an LLM-based
  agent could help, with BO doing the sequential decision-making.

## Next steps

Planned, not yet done:

- **Case study 2: real corrosion data.** Pool-based BO on published Hereon data for
  organic corrosion modulators on the Mg alloy ZE41 (Schiessler et al., 2023): hide the
  measured inhibition efficiencies, let BO "measure" one molecule at a time, and compare
  with random selection. Planned design: inhibition power (dB) as the target; descriptors
  reduced *without* looking at the target, to avoid information leakage. The data check
  is done (see [data/README.md](data/README.md)); the modelling is not.
- **LLM-proposed priors.** Let the LLM propose search ranges or starting recipes from
  the literature, with justification, which plain code validates before BO uses them.
- **Real-robot features.** Batch suggestions, a feasibility model for failed runs,
  human approval before a recipe is sent to an instrument.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                              # 109 tests, a few seconds
python scripts/demo_bo.py              # one BO campaign, printed step by step
python scripts/run_evaluation.py       # 4 methods × 30 seeds (~1 min), writes results/ and figures/
python scripts/plot_model_factors.py   # figure of the simulated landscape
python scripts/demo_noise_scenarios.py # the three noise scenarios (~1 min)
python scripts/suggest_next.py examples/example_lab_log.csv   # real-lab tool on an example log
```

## Credits and data sources

All code in this repository is my own. The simulated lab is motivated by my own
experiment: A. Sarma et al., *RSC Advances* **9**, 31900 (2019),
[doi:10.1039/c9ra04293h](https://doi.org/10.1039/c9ra04293h).
`data/` contains the planned real-data case study: a table extracted from the open-access
supplement of Würger et al., *npj Mater. Degrad.* **5**, 2 (2021), and download
instructions for published Zenodo datasets (Schiessler et al. 2023; Li et al. 2023),
which are not redistributed here. Example lab logs in `examples/` are simulated.

## Repository layout

```
bayesian-self-driving-lab/
├── README.md                          this file
├── pyproject.toml                     package definition and dependencies
├── .github/workflows/tests.yml        CI: runs pytest on every push
├── docs/
│   └── REAL_LAB_GUIDE.md              how to connect real robot / instrument data
├── src/bsdl/                          the Python package
│   ├── space.py                       the knobs and their allowed ranges
│   ├── simulator.py                   the SIMULATED lab
│   ├── bo.py                          GP model, EI / UCB, BO loop
│   ├── baselines.py                   random and grid search
│   ├── evaluate.py                    many-seed comparison
│   ├── lab_data.py                    reads a real experiment log (CSV)
│   └── agent/                         experiment-planning agent (nodes, graph, LLM error handling)
├── scripts/                           things you run
│   ├── demo_bo.py                     one BO campaign, step by step
│   ├── run_evaluation.py              main comparison → results/, figures/
│   ├── demo_noise_scenarios.py        the three noise scenarios
│   ├── suggest_next.py                real-lab tool: log in → next recipe out
│   ├── agent_suggest.py               same, through the agent (rules + explanation)
│   ├── make_example_logs.py           writes the example logs in examples/
│   ├── plot_model_factors.py          figure of how the score is built
│   └── plot_landscape.py              simple map of the simulated landscape
├── tests/                             pytest suite (109 tests)
├── examples/                          SIMULATED example logs in the real-lab format
├── results/                           CSV outputs of the evaluations
└── figures/                           plots used in this README
```

### What each file does (click to open)

**Documentation**

| File | Purpose |
|---|---|
| [README.md](README.md) | Overview, results, method, limits (this file) |
| [docs/REAL_LAB_GUIDE.md](docs/REAL_LAB_GUIDE.md) | Using the code with real experiments: what to record, SEM → score, noise, worked example |
| [.github/workflows/tests.yml](.github/workflows/tests.yml) | GitHub Actions: installs the package and runs `pytest` on every push |
| [pyproject.toml](pyproject.toml) | Package name, Python version, dependencies, pytest settings |

**Code: `src/bsdl/`**

| File | Purpose |
|---|---|
| [space.py](src/bsdl/space.py) | The three knobs and their ranges (`BOUNDS`). Edit for a real lab. |
| [simulator.py](src/bsdl/simulator.py) | Simulated lab: `true_quality()`, `SimulatedLab.run_experiment()`, optional recipe-dependent noise and SEM-field scoring, list of `ASSUMPTIONS` |
| [bo.py](src/bsdl/bo.py) | Coordinates (`to_unit` / `from_unit`), GP model with three noise options (`make_gp`, `fit_gp`), EI and UCB, `suggest_next()`, the BO loop `run_bo()` |
| [baselines.py](src/bsdl/baselines.py) | Random search and cell-centred grid search |
| [evaluate.py](src/bsdl/evaluate.py) | Runs every method over many seeds; "true quality of the pick"; experiments needed to reach 95 % |
| [lab_data.py](src/bsdl/lab_data.py) | Reads and checks a real experiment log; decides how noise enters (repeats, `score_sd` or manual) |
| [agent/nodes.py](src/bsdl/agent/nodes.py) | The agent's steps as plain functions: load log, BO proposal, safety rules, checks for the scientist, explanation |
| [agent/graph.py](src/bsdl/agent/graph.py) | The same steps wired as a LangGraph state graph with the retry loop |
| [agent/llm_errors.py](src/bsdl/agent/llm_errors.py) | Classifies LLM failures and decides whether a retry makes sense |

**Scripts: `scripts/`**

| File | What it does | Output |
|---|---|---|
| [demo_bo.py](scripts/demo_bo.py) | One BO campaign, printed experiment by experiment | terminal |
| [run_evaluation.py](scripts/run_evaluation.py) | BO (EI, UCB), random and grid search × 30 seeds | `results/curves.csv`, `results/reach_95pct.csv`, `figures/comparison_curves.png`, `figures/gp_map.png` |
| [demo_noise_scenarios.py](scripts/demo_noise_scenarios.py) | The three noise scenarios on a lab with recipe-dependent noise | `results/noise_scenarios.csv` |
| [suggest_next.py](scripts/suggest_next.py) | **Real-lab tool:** reads your log, prints the best recipe so far and the next one to try | terminal |
| [agent_suggest.py](scripts/agent_suggest.py) | **Agent:** BO proposal + safety rules + plain-language explanation (template or Gemini) | terminal |
| [make_example_logs.py](scripts/make_example_logs.py) | Writes the two simulated example logs | `examples/*.csv` |
| [plot_model_factors.py](scripts/plot_model_factors.py) | How the simulated score is built from five factors | `figures/model_factors.png` |
| [plot_landscape.py](scripts/plot_landscape.py) | Simple map of the simulated landscape | `figures/landscape_VF_freq.png` |

**Tests: `tests/`**

| File | What it checks |
|---|---|
| [test_simulator.py](tests/test_simulator.py) | The simulated physics behaves as assumed; noise, budget counting, input checks |
| [test_bo.py](tests/test_bo.py) | Coordinates, EI / UCB maths, BO loop, prior-mean and length-scale fixes, evaluation pick rule |
| [test_baselines.py](tests/test_baselines.py) | Random and grid search: budget, reproducibility, grid layout |
| [test_noise_scenarios.py](tests/test_noise_scenarios.py) | The three ways noise enters the model |
| [test_lab_data.py](tests/test_lab_data.py) | Reading real logs: required columns, clear errors, failed runs, noise choice |
| [test_agent_nodes.py](tests/test_agent_nodes.py) | Agent steps: rules, retry and human hand-over, the LLM cannot change the recipe, regression tests from real Gemini runs |
| [test_agent_graph.py](tests/test_agent_graph.py) | The LangGraph version behaves exactly like the plain version (runs where LangGraph is installed) |
| [test_llm_errors.py](tests/test_llm_errors.py) | Error classification and retry policy |

**Data and results**

| File | Contents |
|---|---|
| [examples/example_lab_log.csv](examples/example_lab_log.csv) | SIMULATED example log: repeats of a reference recipe, start design, one failed run |
| [examples/example_lab_log_sem_fields.csv](examples/example_lab_log_sem_fields.csv) | Same, with a per-sample `score_sd` from 4 SEM fields |
| [results/curves.csv](results/curves.csv) | Every method × seed × experiment from the main comparison |
| [results/reach_95pct.csv](results/reach_95pct.csv) | Experiments needed to reach 95 % of the optimum |
| [results/noise_scenarios.csv](results/noise_scenarios.csv) | Summary of the noise-scenario demo |
| [figures/](figures/) | All plots shown in this README |
