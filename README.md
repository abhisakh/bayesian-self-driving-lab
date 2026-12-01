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
- Gaussian measurement noise, SD = 3 score points; measured scores clipped at 0.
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
- **Real noise.** Noise that varies across recipes, outliers, instrument drift.
- **Prior knowledge from humans or literature.** E.g. restricting V_F below the
  CV onset, or warm-starting from published recipes; this is where an LLM-based
  agent could help, with BO doing the sequential decision-making.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                              # 40 tests, a few seconds
python scripts/demo_bo.py              # one BO campaign, printed step by step
python scripts/run_evaluation.py       # 4 methods × 30 seeds (~1 min), writes results/ and figures/
python scripts/plot_model_factors.py   # figure of the simulated landscape
```

## Repository layout

```
src/bsdl/simulator.py   simulated lab: true_quality(), SimulatedLab.run_experiment()
src/bsdl/bo.py          GP surrogate, EI / UCB, BO loop
src/bsdl/baselines.py   random and grid search
src/bsdl/evaluate.py    many-seed comparison, "experiments to reach 95 %"
scripts/                runnable demos and figure scripts
tests/                  pytest suite (simulator physics, acquisition maths, loop, evaluation)
results/                CSV outputs of the evaluation
figures/                plots used in this README
```
