# T4exps

**Algorithm experiments with incremental speculative execution.**

> **Status (December 2026): finished, not under active development.**
> Version 0.4 fixes the estimator that made reported likelihoods overconfident. On our
> benchmark (BSG on BR1–BR15, 14 configurations × 1500 instances, 15 cores) a plain paired
> race — compare two strategies on the same instances, add 30 at a time, stop at 3 standard
> errors — was cheaper: median 10 275 executions with 15/16 correct answers, against 15 375
> with 16/16 for T4exps. If executions are what you want to save, start with a race
> (`runs/carrera_simple.py`). Not tested: many more cores, where speculation could save
> wall-clock time. Details in [PLAN.md](PLAN.md), in Spanish.

You write your experiment as a Python function made of pairwise comparisons.
T4exps runs it *speculatively*: it evaluates a fraction of the instances,
predicts the winner of each comparison, and reports a provisional answer with a
likelihood attached. As evidence accumulates the answer sharpens. Let it run to
the end and the result is, by construction, exactly the one a full sequential
execution would have produced — you just got a usable answer hours earlier.

```
Reported likelihood 92% after 195 of 450 executions.
Best configuration so far: a=4.0, b=2.0, g=0.4, p=0.01
```

---

## Install

Requires Python 3.10+. The library itself needs only NumPy.

```bash
git clone https://github.com/rilianx/T4exps_clean.git
cd T4exps_clean
pip install -e .
```

For the tests and the figure scripts:

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q          # 61 tests + 2 expected failures (legacy estimator), ~1 min
```

---

## Quick start

```python
from t4exps import Strategy, best_strategy, experiment_execution

def experiment():
    A = Strategy('./solverA')
    B = Strategy('./solverB')
    C = Strategy('./solverC')
    best = best_strategy(A, B)      # compare A and B
    best = best_strategy(best, C)   # then the winner against C
    return best.name

result = experiment_execution(experiment, "instances.txt", n_jobs=8)
print(result)
```

`instances.txt` lists one instance per line. Each strategy is invoked once per
instance and must print a numeric score on stdout; **higher is better**, so
negate runtimes if that is your measure.

Run the same experiment without speculation to get the baseline:

```python
from t4exps import sequential_execution
truth, runs = sequential_execution(experiment, "instances.txt", tolerance=0.0)   # same tie rule as the engine
```

### Parameters and command templates

```python
S = Strategy('bsg', './BSG_CLP {INSTANCE} --alpha={a} --beta={b} -t 30',
             theta={'a': 0.0, 'b': 0.5})
S2 = S.with_theta(a=4.0)            # a copy with one parameter changed
```

`{INSTANCE}` is replaced by the instance, `{name}` by the corresponding entry of
`theta`. A Python callable `f(instance, **theta) -> float` works too, which is
what the dummy example uses.

An instance line may itself carry arguments (`BR8.txt -i 53 --min_fr=0.98 -t 30`):
the formatted command is split with `shlex`, so it expands to several tokens.
Put the solver's own time-limit flag **last** in the template — for BSG_CLP the
last `-t` wins, which is how a per-stage budget overrides the one in the file.
The score is parsed as the last float on stdout by default; pass `parse=` for
anything else.

### Printing preliminary results

```python
from t4exps import anytime

def experiment():
    ...
    if anytime():                   # true only on the user-visible pass
        print("best so far:", S.params)
    return tuple(S.theta[k] for k in ('a', 'b'))
```

Guard every `print` with `anytime()`. The experiment function is re-executed
hundreds of times internally; unguarded output would flood your terminal.

---

## Running the examples

```bash
# Factorial design on a synthetic solver; compares both estimators
python examples/factorial.py --sigma 5 --sigma-inst 3

# Does a reported 90% really mean 90%?  Calibration study
python examples/calibration.py --reps 20 --instances 40

# Regenerate every figure in figures/
python examples/make_figures.py --reps 12 --instances 50

# Four-parameter sweep of the BSG container-loading solver
python examples/bsg.py --bin ./BSG_CLP --instances BR.txt --jobs 8 \
    --solver-time 30 --timeout 75 --confidence 0.98 --tolerance 0.0116
```

`examples/bsg.py` writes `bsg_history.csv` with likelihood against number of
executions, ready to plot.

---

## Options

Passed as keyword arguments to `experiment_execution`.

| option | default | what it does |
|---|---|---|
| `estimator` | `"paired"` | `"paired"` cancels instance difficulty between strategies (exact posterior of the additive model, since 0.4); `"independent"` is the classic per-strategy model; `"paired_k3"` is the 0.2–0.3 default and `"paired_legacy"` the pre-0.2 model, both overconfident and kept to reproduce the ablation in [PLAN.md](PLAN.md). See [NOTES.md](NOTES.md). |
| `honest_likelihood` | `True` | A simulation that aborts counts as *not reproducing the output*. With `False` (pre-0.2 behaviour) aborted simulations are dropped, which conditions the likelihood on agreement — 1/1 reads as 100 %. |
| `impact_on` | `"auto"` | How the next strategy to evaluate is chosen. `"output"` measures a strategy's impact on the likelihood of the *output* (what the stopping rule certifies); `"prefix"` on the believed prefix of decisions (pre-0.3); `"auto"` uses output once the likelihood is informative (≥ 0.05) and prefix before — on BR: 10/10 correct, 12 % fewer executions than prefix, no blind stretches. |
| `impute_missing` | `True` | A simulation that reaches a strategy without data draws its total from a prior over the known strategies instead of aborting, so unexplored branches count as uncertainty and the impact heuristic can point at them. `False` reproduces the pre-0.2 behaviour. |
| `confidence` | `1.0` | Stop as soon as the reported likelihood reaches this. **Without it the run only saves time-to-answer, not executions** — exactness requires evaluating everything. |
| `tolerance` | `0.0` | Differences below this count as a tie. Keeps the engine from burning thousands of runs separating strategies that differ by less than the standard error. |
| `nruns` | `10` | Executions given to a strategy the first time it appears. |
| `batch` | `10` | Executions added each iteration to the selected strategy. |
| `nsims` | `400` | Monte Carlo simulations per likelihood estimate. |
| `nsims_impact` | `nsims/4` | Cheaper budget for the per-strategy impact estimates. |
| `percentile` | `0.05` | Optimistic/pessimistic quantile used to measure impact. |
| `instance_order` | `"stratified"` | How the instance file is ordered before use. `"stratified"` interleaves families so every prefix is representative; `"shuffle"` is a plain fixed-seed shuffle; `"file"` keeps your order. |
| `family` | `default_family` | Function mapping an instance to its family, used by stratification. Default reads the leading letters+digits of the file name (`BR7_23.txt` → `BR7`). |
| `cost_aware` | `False` | Divide a strategy's impact by its mean wall time per execution: impact per second rather than per run. Only worth it when per-run cost really varies; with a *binding* time limit it does not (BR under `-t 30`: 1.05× across families). |
| `n_jobs` | `1` | Instances evaluated in parallel. Set to your core count, and make `batch` a multiple of it — `batch=25` with 8 jobs runs waves of 8, 8, 8, **1** and wastes 25 % of solver wall time. |
| `timeout` | `None` | Seconds per single execution, as a **safety net only**. Give the solver its own budget through its command line; a `TimeoutExpired` here aborts the whole run and loses the cache. Measured on BSG_CLP with `-t 30`: worst wall 33.3 s, so `timeout=75` is comfortable. |
| `parse` | last float | Function `stdout -> float`. The default takes the last float printed, which is fragile: a debug line appended after the score silently changes what is measured. |
| `seed` | `0` | Reproducibility of the simulations. |
| `verbose` | `False` | One progress line per iteration. |

### What comes back

```python
res = experiment_execution(...)
res.output            # the experiment's return value
res.likelihood        # degree of certainty (1.0 if run to completion)
res.runs              # executions actually performed
res.sequential_runs   # what a sequential run would have needed
res.speedup
res.wasted_runs       # executions on strategies not on the final decision path
res.history           # per-iteration log: runs, output, likelihood, alive, selected...
```

`res.history` is the data behind every figure in `figures/`.

---

## Two rules you must follow

**1. The experiment function must be deterministic and side-effect free.**
It is re-executed once per predictive pass and once per simulation. No global
counters, no clock reads, no appending to outside lists. Only calls to the
T4exps API.

**2. `E_s(π)` must be a well-defined number.** If your solver is stochastic,
fold the random seed into the instance identifier rather than drawing fresh
noise on each call — see `examples/dummy_algo.py`. Otherwise a sequential run
and an incremental run evaluate different things, and "identical to sequential"
stops being testable. Beware that an *anytime* solver with a wall-clock limit is
not deterministic under load even with a fixed seed: on BSG_CLP with `-t 30`,
2–3 % of (strategy, instance) pairs changed by up to 0.25 pp between two runs
(CPU frequency scaling). Negligible for the decisions, fatal for bit-for-bit
reproducibility — compare engine variants by replaying against a stored matrix.

---

## Before a long run

Some practical advice learned the hard way, especially for benchmarks like BR
that ship grouped by family:

- **Instance order is handled for you — check the family detection.** Measured on
  BR (200 random orders, `runs/build_order_variance.py`): stratification is unbiased
  and cuts the standard deviation of a decisive prefix comparison by ~17 % against a
  plain shuffle at N = 158 (0.0235 vs 0.0278 pp), lowering the chance the prefix
  points the wrong way from 34% to 28%. The rest is irreducible: instance difficulty
  is hidden from the framework until an instance is evaluated, so no reordering can
  do better without spending the budget you are trying to save.
  Strategies always evaluate the prefix `instances[0:c]`, so the order matters.
  By default T4exps *stratifies*: it interleaves families so any prefix has all
  of them in proportion. Family is read from the file name (`BR7_23.txt` →
  `BR7`); if your naming differs, pass `family=lambda inst: ...`. Pass
  `instance_order="shuffle"` if you have no families, or `"file"` if you have
  already ordered the file yourself.
- **Set a `tolerance`.** Pick something just under the standard error of the
  *paired difference of means* at your instance count — and remember it scales
  with 1/√N: 0.0316 pp at N=200 became 0.0116 pp at N=1500 on BR. Without it
  the engine will spend most of its budget deciding ties.
- **Set a `confidence`** below 1.0 unless you truly need the exact sequential
  answer, or the run will not finish early no matter how certain it gets.
- **Try 200–300 instances first** to check the pipeline before committing to
  the full set.

```python
experiment_execution(
    experiment, "BR.txt",                 # any order; stratified automatically
    estimator="paired", n_jobs=8, timeout=75,   # the solver gets -t 30 itself
    nruns=15, batch=24, nsims=400,              # batch = multiple of n_jobs
    confidence=0.98, tolerance=0.0116,
    cost_aware=False,                           # binding time limit: cost is flat
    verbose=True,
)
```

- **Persist every evaluation as it happens.** `runs/monitor.py` has a
  `LoggingRunner` that appends one CSV row per execution and can `--resume` from
  it; the completed matrix then serves as an *oracle* against which any variant
  of the engine can be replayed in minutes without touching the solver
  (`runs/replay.py`). The whole Stage 3 campaign in [PLAN.md](PLAN.md) — the
  original engine, the fixes, and a 20-seed variability study — was done that way.

---

## Limitations

- Evaluations are assumed normal. Fine for solution quality, poor for runtimes,
  which are right-skewed — take logs first.
- The paired estimator assumes instance difficulty is *additive*: hard instances
  are hard for everyone by the same amount. When strategies are complementary
  (different ones win on different instance families) this degrades, and it
  degrades toward over-confidence. Use `estimator="independent"` if you suspect
  that regime.
- Strategy selection is greedy and one step ahead: impact first, then the
  swing `|L⁺ − L⁻|` as tie-break, optionally per second of CPU. It is a good
  heuristic, not an optimal allocation policy.
- Engine overhead grows with the number of strategies. On very fast solvers the
  machinery can cost more than it saves; measure before trusting the speed-up.

### Overconfident likelihood, fixed in 0.4 (December 2026)

Versions 0.2–0.3 averaged each strategy over the instances *it* had. With 15 evaluations
against 900, the difficulty of those 15 leaked into its level and the reported spread ignored
it: the real error was 1.5–1.7 times the reported one. `"paired"` now estimates levels and
instance effects jointly (`tests/test_depth_calibration.py`). Same 16 instance orders, same
seeds, `confidence=0.98`:

| | 0.3 (`"paired_k3"`) | 0.4 (`"paired"`) |
|---|---|---|
| correct answers | 10/16 | **16/16** (95 % interval [0.81, 1.00]) |
| median executions (sequential: 21 000) | 7462 | 15 375 |

Much of the earlier speed-up came from stopping too soon. **The speed-up and calibration
figures in the 0.2–0.3 sections below were measured with the old estimator.**

### Defects found and fixed in 0.2 (measured on BSG_CLP / BR1–BR15, September 2026)

Found while running the plan in [PLAN.md](PLAN.md). All four are fixed in the
package as of 0.2.0 (0.3.0 adds `impact_on="auto"` as default) — the defaults below are the fixed behaviour; the original
is still reachable as `estimator="paired_legacy", honest_likelihood=False,
impute_missing=False` so the ablation stays reproducible.

1. **Likelihood denominator** (`engine.py`, `_run_simulations`/`run`). The
   likelihood is *matches / surviving simulations*; simulations that reach a
   strategy with no data abort and are dropped. A simulation wanders off the
   evaluated path exactly when it *disagrees* with the prediction, so the
   estimate is biased upward, and 1/1 = 100 % satisfies any `confidence`. On BR
   the original engine stopped 7 times out of 7 with ≥ 98 % reported confidence
   and the wrong γ (20 more seeds: 0/20 correct). Fix: count aborted simulations
   as non-matching (`honest_likelihood=True`).
2. **Unequal depths** (`tests/test_unequal_depth.py`, strict xfail). The paired
   estimator takes a strategy's level from *all* its observations; a strategy
   evaluated deeper absorbs the difficulty of instances nobody else saw, and the
   posterior can invert (0 % for the truly better strategy at 40 vs 90 evals).
   Fix: levels from the shared block only, instance effects as residuals
   (now the default `"paired"`; `PairedEstimatorK2` keeps the intermediate variant).
3. **Dominant strategy** (`tests/test_dominant_strategy.py`, strict xfail). When
   almost every seen instance has `k=1`, the variance-component solve divides by
   `1 − mean(1/k) → 0`, `tau²` collapses to `1e-12` and the posterior becomes a
   point mass: 400/400 simulations agree on 15 data points. Fix: components from
   the shared block, residual by two-way ANOVA (now the default `"paired"`).
4. **The compass goes dark.** Impact is measured against the believed prefix of
   decisions; when the disagreeing simulations abort, survival → 0, depth → 0,
   every impact → 0, and the tie falls to code order — the engine hammers the
   first strategy in the sweep to completion. Fix: impute a prior total for
   strategies without data instead of aborting (`impute_missing=True`).

With all four fixes the engine reached the reference configuration in every
seed tried (23/23; see `runs/variability.json`) at 2.6–3.3×
fewer executions than the sequential sweep, never losing the compass; the
original engine's 6–89× speed-ups occurred only in runs that stopped on the
wrong answer.

**What the speed-up depends on (0.3.0).** Two sources of variation, measured
separately at `confidence=0.98` on BR: varying the Monte Carlo seed over a *fixed*
instance order gives 2.59×–3.32× (23 replicas, 1.28× spread); varying the
**instance order** gives 1.17×–5.03× (8 replicas, **4.29× spread**). The harmonic
means agree (2.99× and 3.02×), so ~3× holds as an average over many benchmarks —
but for a single run the honest interval is 1.2×–5.0×. A seed study understates the
spread by a factor of three; report the order-to-order variation, that is the one a
user faces. See `runs/speedup_sources.json`.

**Calibration (0.3.0) — the likelihood is overconfident in the tail.** Randomise the
*instance order* per replica (not the Monte Carlo seed, which leaves every replica
looking at the same prefix) and test the reported likelihoods as a Poisson-binomial,
expected successes = Σ Lᵢ. On BR with 16 orders: at `confidence=0.8`, 11/16 against
13.23 expected (P = 0.13, not significant); at `confidence=0.98`, **13/16 against
15.73 expected (P = 0.002)**, and the Wilson interval for the observed rate,
[0.57, 0.93], excludes the 0.983 promised. So a reported 98 % is worth roughly 81 %
here. The effect lives in the tail, where the normal approximation for the strategy
level and the plug-in `tau²` break down.

**A fast run deserves suspicion.** In those 16 runs the three wrong answers were
*exactly the three fastest* (ranks 1–3 of 16; P = 1/C(16,3) = 0.0018), with three
different wrong outputs. The mechanism is direct: at a high threshold the engine only
stops once its prefix looks unambiguous, and a misleading prefix looks cleaner than a
representative one. Treat an unusually large speed-up as a reason to verify, not to
celebrate. `estimator="paired_t"`, which draws `tau²` from its inverse-χ² posterior
instead of plugging it in, was the candidate fix at the time; the cause turned out to be the one
fixed in 0.4.

---

## Repository layout

```
t4exps/
  core.py         Strategy, the re-execution context, best_strategy
  runner.py       evaluation, caching, parallelism
  estimators.py   paired and independent predictive models
  engine.py       the incremental speculative execution loop
  utils.py        sequential baseline, instance ordering, cartesian_product
examples/         dummy solver, factorial design, calibration, figures, BSG
tests/            61 tests + 2 strict xfails documenting the legacy estimator's defects
figures/          PDF + PNG, regenerate with examples/make_figures.py
runs/             BSG campaign: per-evaluation CSVs, the 21 745-row matrix used as
                  oracle, replay/ablation/variability tooling, status & close scripts
NOTES.md          design rationale and measured results
PLAN.md           the three-stage BSG plan with every measured result and defect
```

## Citing

If you use T4exps in academic work, please cite:

> I. Araya, A. Marchant, A. Espinoza. *T4exps: A Tool for Algorithm Experiments
> with Incremental Speculative Execution.* (in preparation)

## License

MIT — see [LICENSE](LICENSE).
