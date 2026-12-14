# Learning Prognostic Representations via Score-Ratio Dimension Reduction — replication package

Code and outputs for the manuscript *Learning Prognostic Representations via
Score-Ratio Dimension Reduction* (NeurIPS 2026 workshop submission). The README
structure follows the
[Social Science Data Editors template](https://social-science-data-editors.github.io/template_README/).
For using the package on your own data, see [INSTALL.md](INSTALL.md).

## Replication in three commands

```bash
uv sync && source .venv/bin/activate      # setup (or: pip install -e .)
bash experiments/run_main.sh --fast       # smoke test: 1 seed, 20 epochs
bash experiments/run_main.sh              # paper results -> outputs/tables/
```

`bash experiments/run_wdbc.sh` runs the semi-synthetic WDBC experiment (real
breast-cancer covariates, simulated treatment and outcomes) and its
preprocessing note A11. `bash experiments/run_research_notes.sh` runs the
controlled design comparisons (A01–A10). `bash experiments/run_exploration.sh`
re-runs the historical development scripts.

## Data availability and provenance

The score-ratio experiments use simulated data, except the semi-synthetic
experiment, which uses real covariates with simulated treatment and outcomes.
Its covariates are included in the repository (`data/raw/wdbc/`); nothing has to
be downloaded.

| Data | Generator | Configuration |
|---|---|---|
| Linear single-index DGP (Clivio et al. 2026, setting 4): p = 100, n = 500 | `causal_embedding.simulations.dgp.gen_linear` | `configs/experiments/linear_rank1.yaml` |
| Quadratic single-index DGP: p = 30, n = 500 | `causal_embedding.simulations.dgp.gen_rank1` | `configs/experiments/nonlinear_rank1.yaml` |
| Rank-2 multi-index DGP (sin + quadratic): p = 30, n = 500 | `causal_embedding.simulations.dgp.gen_rank2` | `configs/experiments/nonlinear_rank2.yaml` |
| Semi-synthetic WDBC: real covariates (569 patients × 30 cytology features), simulated treatment and outcomes | `causal_embedding.simulations.semisynthetic.gen_wdbc` | `configs/experiments/wdbc_quadratic.yaml`, `configs/experiments/ablations/A11_wdbc_preprocessing.yaml` |

The WDBC covariates (Wisconsin Diagnostic Breast Cancer, [UCI ML repository id 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic),
CC BY 4.0) are public. `data/raw/wdbc/wdbc.data` is the UCI file, downloaded on
2026-10-25 and checked against `data/raw/wdbc/SHA256SUMS` on every load; it is
identical to the copy bundled with scikit-learn (`sklearn.datasets.load_breast_cancer`,
maximum absolute difference 0), which `dgp.source: sklearn` reads instead. See
`data/README.md`. The diagnosis label is not used. Only the treatment and the
outcomes are simulated, so this experiment tests the method on realistic,
correlated, non-Gaussian covariates; it is not evidence about any real treatment
effect.

`experiments/clivio/` holds the R pipeline of Clivio et al. (2026) with its
own data: IHDP (`data/ihdp.RData`, public, included), ACIC 2016 (R package
`aciccomp2016`) and HC-MNIST (downloaded by `torchvision`). See
`experiments/clivio/README.md`.

Precomputed outputs:

- `outputs/results/<experiment>/results.csv` and `run_info.json` (this version).
- `outputs/results/legacy/`: the September 2026 runs behind the submitted manuscript.
- `outputs/results/exploration/`: reruns of the development scripts.

## Computational requirements

- **Software:** Python 3.9 and the packages in `uv.lock` (TensorFlow 2.10.0,
  NumPy 1.24.2, SciPy 1.11.3, scikit-learn 1.6.1, pandas 2.0.1, PyYAML 6.0).
  The supported ranges are in `pyproject.toml`. R ≥ 4.2 is needed only for
  `experiments/clivio/`.
- **Hardware used:** Rocky Linux 8.10, 2 × Intel Xeon Gold 6130 (64 cores),
  CPU only, shared with other users.
- **Runtimes (measured on that machine):**

  | Step | Command | Wall time |
  |---|---|---|
  | Smoke test | `bash experiments/run_main.sh --fast` | 3.8 min, cold cache (mostly the linear L1-logistic warm start) |
  | Paper results (3 datasets × 20 seeds) | `bash experiments/run_main.sh` | 10.8 min, cold cache, 10 workers (baseline fits and imports 7.7 min, training 3.1 min) |
  | WDBC smoke test | `bash experiments/run_wdbc.sh --fast` | 2.6 min, 14 workers (13 jobs, 20 epochs) |
  | Semi-synthetic WDBC (290 jobs: main run 50 seeds, A11 13 arms × 20 seeds) | `bash experiments/run_wdbc.sh` | 20 min, cold cache, `JOBS=16` (baseline fits and imports 4.5 min) |
  | Rank-2 tuning record (390 jobs: stages and references) | `bash experiments/run_rank2_tuning.sh` | ≈ 20 min with 10 workers (estimated: 390 jobs × 25 s / 10, plus imports) |
  | Research notes (520 jobs, seeds 1–20) | `bash experiments/run_research_notes.sh` | ≈ 25 min with `JOBS=16` (measured: 466 jobs in 23 min with cached baselines) |
  | Historical scripts | `bash experiments/run_exploration.sh` | 7–40 min each; `rescue` (20 iterations) ≈ 2.5 h |

  One job (one config, one seed) takes a median of 34 s on 2 threads (10–90 %:
  25–62 s). On a shared NFS machine, starting a worker costs another 1–2 min
  (TensorFlow import), so workers are reused.

## Instructions

1. **Install.** Use `uv sync`, which installs the exact versions in `uv.lock`,
   or `python -m venv .venv && .venv/bin/pip install -e .`.
2. **Paper results.** Run `bash experiments/run_main.sh`. This executes
   `scripts/run_simulation.py` on the dataset configurations (seeds 1–20 each),
   then `scripts/make_paper_tables.py`.
3. **Research notes.** Run `bash experiments/run_research_notes.sh [A03_initialization ...]`.
   Each file in `configs/experiments/ablations/` changes one setting of the main
   pipeline per arm.
4. **Rank-2 tuning.** Run `bash experiments/run_rank2_tuning.sh`. The stage files in
   `configs/experiments/tuning/` use tuning seeds 101–110; the search is summarised in
   `outputs/tables/tuning_rank2.md`.
5. **Semi-synthetic WDBC.** Run `bash experiments/run_wdbc.sh`: the main
   experiment (`configs/experiments/wdbc_quadratic.yaml`, seeds 1–50), the
   preprocessing note A11 (seeds 1–20), then `scripts/make_wdbc_tables.py`, which
   writes `outputs/tables/wdbc_numbers.tex`, `tab_wdbc_*.tex` and
   `wdbc_report.md`. The whitening cut-off was chosen on development seeds
   101–120, which no output file uses.
6. **Manuscript.** `neurips-wmhs2026-camera-ready-25Oct2026.tex` (git-ignored)
   reads its numbers from `outputs/tables/paper_numbers.tex` and
   `outputs/tables/wdbc_numbers.tex`, and its tables from
   `outputs/tables/tab_*.tex`.

Other seed sets: `--seeds 21 22 ... --name-suffix _extra` writes to
`outputs/results/<experiment>_extra/` without touching the paper outputs.

Parallelism: set `JOBS` (worker processes, default 10) and `THREADS` (threads
per worker, default 2) in the environment of the `experiments/*.sh` scripts,
or use `--jobs` and `--threads`.

Each (resolved configuration, seed) pair is cached in
`outputs/results/_jobs/<config hash>/seed<k>.json`. Experiments that share an
arm therefore compute it once, and an interrupted run resumes where it stopped.
`--force` recomputes.

## Display mapping

| Manuscript display | Content | Output file | Generated by |
|---|---|---|---|
| Abstract; §4 "Nonlinear rank-one model" | SR, SAVE, SIR, LASSO medians; seeds above 0.50 | `outputs/tables/paper_numbers.tex` (`\Nl*`) | `scripts/make_paper_tables.py` ← `outputs/results/nonlinear_rank1/results.csv` |
| §4 random-initialisation failure | SR from a random warm start | `paper_numbers.tex` (`\NlRandom*`) | ← `outputs/results/A03_initialization/results.csv` |
| §4 "Canonical linear single-index model" | SR and LASSO medians; seeds above 0.70 | `paper_numbers.tex` (`\Lin*`) | ← `outputs/results/linear_rank1/results.csv` |
| App. B (controlled comparisons) | seed counts, paired gains and medians for A01, A03–A06, A08 | `paper_numbers.tex` (`\Abl*`, `\LinRandom*`, `\LinSave*`, `\LinInitBetaMed`) | ← `outputs/results/A0{1,3,4,5,6,8}_*/results.csv` |
| App. B, treatment-objective paragraph | Bernoulli-ISM history (0.81, ε_A ≈ 150) | `outputs/results/legacy/sr_nn_bernoulli_p100.csv` | `scripts/exploration/score_ratio_bernoulli.py` |
| App. C "Per-seed results", Tables `tab:linear_rank1_seeds`, `tab:nonlinear_rank1_seeds` | per-seed squared cosines | `outputs/tables/tab_linear_rank1_seeds.tex`, `tab_nonlinear_rank1_seeds.tex` | `scripts/make_paper_tables.py` |
| §4 "Nonlinear multi-index model" (limitation) | rank-2 medians, captures, references | `paper_numbers.tex` (`\Mi*`) | ← `outputs/results/nonlinear_rank2{,_untuned,_oracle_init}/results.csv` |
| Rank-2 tuning record (journal, not the manuscript) | search per stage, held-out evaluation | `outputs/tables/tuning_rank2.md` | ← `outputs/results/tune_rank2_*/results.csv` |
| §4 "Semi-synthetic oncology covariates", Table `tab:wdbc` | Corr² recovery, AIPW ATT bias/RMSE, ESS, overlap divergence | `outputs/tables/tab_wdbc_main.tex`, `wdbc_numbers.tex` (`\Wd*`) | `scripts/make_wdbc_tables.py` ← `outputs/results/wdbc_quadratic/results.csv` |
| App. "Semi-synthetic WDBC experiment", Tables `tab:wdbc_estimators`, `tab:wdbc_sensitivity` | OR/IPW/AIPW per adjustment set; preprocessing sensitivity (A11) | `outputs/tables/tab_wdbc_estimators.tex`, `tab_wdbc_sensitivity.tex`; all numbers in `wdbc_report.md` | ← also `outputs/results/A11_wdbc_preprocessing/results.csv` |
| WDBC first design (superseded; not in the manuscript) | warm-start tuning under a linear-logit propensity | `outputs/results/legacy/tune_wdbc_warmstart_linear_logit/` | commit `9c573b6` |
| Research notes A01–A10 (not in the manuscript) | controlled comparisons | `outputs/tables/ablations.md`, `ablations.csv` | `scripts/make_paper_tables.py` ← `outputs/results/A*/results.csv` |

`scripts/run_simulation.py` produces every `results.csv`. Each one comes with a
`run_info.json` that holds the resolved configuration and its hash, the seeds,
the git revision, the software environment, the runtime and the medians.

## Verification

- **Deterministic quantities**: the simulated data, the SAVE/SIR/LASSO
  directions and the warm starts are exact. For example, the median LASSO warm
  start in the linear DGP is cos² = 0.913, identical to the September 2026 run.
- **Network training** is seeded (global NumPy and TensorFlow seed = data seed,
  op determinism on). It repeats exactly on the same machine and thread count:
  an independent cold-cache rerun of all three paper experiments reproduced
  every score-ratio metric exactly. The one exception is the nonlinear LASSO-T
  baseline column (`beta_lasso_cos2`, differences ≤ 6e-6). Its L1-logistic
  uses `random_state=None`, as the original script did, and drew from NumPy's
  global RNG. Baselines are now computed after seeding that RNG, so this
  column is deterministic for new runs.
  Other hardware, thread counts or TensorFlow versions change the
  floating-point order and hence the early-stopping epochs.
- **The September 2026 runs** (`outputs/results/legacy/`) did not seed
  TensorFlow or the mini-batch order. Per-seed values are therefore not
  reproducible, and five-seed medians vary between reruns by several hundredths.
  `outputs/tables/replication_check.md` compares the original CSVs, this
  package and the original scripts rerun on this machine.
  The paper reports seeds 1–20 (linear β 0.803, nonlinear α 0.955). On seeds
  1–5 alone this package gives 0.787 and 0.947, against 0.824 and 0.967 in the
  September runs. The nonlinear "all seeds above 0.50" statement does not
  hold for every seed (seeds 4 and 15 of 20 fail; seed 4 has a poor SAVE warm
  start). See `work-journal.tex` (replication section) and `research-notes/`.
- **Thread-count sensitivity**: on nonlinear seed 3, LassoCV sits on the
  zero-coefficient boundary. With the default BLAS threads it returns all zeros
  (fixed fallback direction, cos² 0.250); with 2 threads it returns a tiny
  non-zero vector (cos² 0.000). The pipeline always uses `--threads` (default
  2) for BLAS and TensorFlow.

## Hardware and device (CUDA vs. CPU)

TensorFlow uses a visible CUDA GPU automatically and otherwise falls back to
the CPU. The outputs in this repository were produced on CPU. To force CPU,
set `CUDA_VISIBLE_DEVICES=""`. GPU use needs a TensorFlow build that matches
the installed CUDA driver; `uv.lock` does not provide one. The networks are
small (p ≤ 100, n = 500), so a GPU gives little speed-up. The slowest step is
the L1-logistic warm start, which runs on the CPU and is cached.

## Repository layout

```text
src/causal_embedding/      importable package (models, DGPs, utilities); see INSTALL.md
scripts/                   run_simulation.py, make_paper_tables.py, exploration/ (historical scripts)
experiments/               run_main.sh, run_research_notes.sh, run_exploration.sh, clivio/ (R pipeline)
configs/                   default.yaml (pipeline + criteria), experiments/<dataset>.yaml, experiments/ablations/
outputs/                   results/, tables/ (generated; no code)
work-journal.tex           design rationale (git-ignored)    research-notes/  A-vs-B notes (git-ignored)
```

## AMS journal experiments

Simulation study of the AMS journal paper: score-ratio estimators of the outcome
subspace H = E0[d d'] (d = grad_v log q(y | v), control sample) against Baptista's
one-network estimator, Sasaki's LSGDR, Yao's CIM and dMAVE, on the non-Gaussian DGP
`ams_mixture_v1` (V = QZ with Z_j a two-component mixture, rank-1 quadratic treatment
and outcome mechanisms), swept over p in {5, 10, 20, 30, 50, 100}. The design is in
`refs/notes/ams_design_brief.md` and, for round 2, `refs/notes/ams_round2_brief.md`
(local only); the modules are listed in
[INSTALL.md](INSTALL.md#ams-journal-experiment-modules). Design and round-1 pilot
results: [docs/ams_experiment_summary.md](docs/ams_experiment_summary.md) (pilot tables
in `outputs/tables/ams/pilot_round1/`). Round-2 results (20 seeds) and training
diagnostics: [docs/ams_round2_results.md](docs/ams_round2_results.md) (tables in
`outputs/tables/ams/round2/`). All data are simulated by code; nothing is
downloaded.

```bash
bash experiments/run_ams_round2.sh --fast   # fast path: whole suite at toy size (outputs/*/ams_fast)
bash experiments/run_ams_round2.sh          # every round-2 experiment, one deduplicated run
                                            #   -> outputs/tables/ams/round2/master_results.csv
```

Round 2 is one suite (`configs/ams/paper/suite.yaml`): `main.yaml` is the full grid
(methods x reference {oracle_control, oracle_marginal, external, gaussian} x p in
{5, ..., 100}, n = 1000, replicates 1-20) and the punchline configs select from it, so
their fits are main's fits (identical hashes, computed once). `run_ams.py --suite` fits
each (fit_hash, seed) once; `scripts/summarize/build_master.py --suite` validates every
config and writes `<tables_root>/round2/`:

| File | Content |
|---|---|
| `master_results.csv` | one row per unique (fit_hash, seed): base `method`, every `labels` / `experiments` mapping to it, p, gamma, n, reference, seed, `w_init` / `w_epoch_scale` / `w_projection`, every scalar metric and info diagnostic, runtime; each original_ism fit adds a derived `original_ism:matrix` row (matrix-subtraction readout Pn[W W'] - Pn[b b'] of the same nets) |
| `master_membership.csv`, `master_settings.json`, `master_histories.jsonl`, `master.json` | (experiment, label) -> fit map; resolved settings per fit_hash; per-epoch W/b/s training histories; provenance and validation checks |
| `<experiment>_summary.csv`, `<experiment>_paired.csv` | per-config tables computed from the master rows: per (p, n, reference, label) medians, IQRs, means with Monte Carlo SEs (sd/sqrt(R); ATT RMSE by the delta method), each over the non-missing replicates with their count `<metric>_n` (can be < `n_reps`: h_norm_err is undefined when tr(H) <= 0, common for `original_ism:matrix`); paired per-seed comparisons over the pairs where both sides are defined (`<metric>_n_pairs`) |
| `training_ablation_summary.csv` | W-net ablation per (p, reference, method, w_init, w_epoch_scale, w_projection): `frac_w_learned` (share with w_score_mse < 1), init/final alpha cos2, epochs (per-label table: `training_ablation_labels_summary.csv`) |

| # | Question | Config | Methods (comparisons a - b) |
|---|---|---|---|
| main | everything | `paper/main.yaml` | oracle, baptista, original_ism, residualized, residualized_projected, residualized_oracle, sasaki_nn, ref_sasaki_nn, sasaki_rbf, yao_cim, dmave |
| PL1 | robustness to reference misspecification (DGP gamma = 3: own cohorts) | `paper/baptista_vs_original.yaml` | original_ism - baptista, residualized - baptista |
| PL2 | score matching vs regression residualization | `paper/residualization.yaml` | residualized, residualized_projected, residualized_oracle - original_ism; residualized_projected - residualized |
| PL3 | reference-based vs marginal-score learning | `paper/sasaki_vs_original.yaml` | original_ism - ref_sasaki_nn - sasaki_nn - sasaki_rbf |
| PL4 | pointwise vs matrix subtraction | `paper/yao_vs_original.yaml` | original_ism - yao_cim, original_ism - original_ism:matrix |
| PL5 | score matching vs local density regression | `paper/dmave_vs_original.yaml` | original_ism - dmave, baptista - dmave |
| T | why the W net fails at high p | `paper/training_ablation.yaml` | baptista, original_ism x W-net init {random, save, dmave, oracle} x epoch_scale {1, 2, 4} x projection {trainable, fixed_oracle}; p in {30, 50, 100}, references oracle_control / oracle_marginal, replicates 1-5 |

Each config also has its own wrapper (`bash experiments/run_ams_<experiment>.sh
[--fast]`: run its fits, then `summarize_ams.py` writes
`outputs/tables/ams/<experiment>{.csv,_reps.csv,_paired.csv,.json}`, same statistics).
`residualized_projected` regresses W_hat Q on the low-dimensional V Q (Q = orth(W_v): an
approximation, not an equivalence); `residualized_oracle` is a diagnostic that integrates
W_hat over the true Y | V. `original_bce`, `opg_nn` and `direct_gaussian` are paused (code
and documented settings kept, in no grid).

Shared networks: wherever two methods have a W network it is the same network (same
settings, seed offset, initial weights and validation split), so paired differences come
only from what is subtracted. With rho = p(v | A=0) (`oracle_control`) b = 0 and Baptista
= original in population; with any other reference Baptista's E0[W W'] = E0[b b'] +
E0[d d'] also contains b. Under main's DGP (gamma = 1) b is small next to d (population
top-eigenvector cos2 0.995 with alpha for every reference), so PL1 uses gamma = 3
(cos2 0.92) and also reports metrics that respond to b directly: `h_norm_err`
(||H/tr H - H0/tr H0||_F against the oracle Pn[d d']), `beta_cos2_top2` and `score_mse`.

**Known limitation at high p.** In the round-1 pilot the W net either learned
(w_score_mse < 1, alpha cos2 0.81-0.97) or stopped early and collapsed, more often as p
grows (1/3 seeds at p = 30, 3/3 at p = 100); a failed W makes original_ism's d_hat ~ -b_hat
point along beta. Every ISM fit records the oracle diagnostics `w_score_mse`,
`b_score_mse` (and `s_score_mse`), `w_init_alpha_cos2` / `w_final_alpha_cos2` and the
per-epoch histories; they are kept in every table, the summarizers warn when the b net is
no better than zero, and the training ablation (T) isolates the cause.

**Pipeline.** `scripts/run/run_ams.py --config <yaml> [<yaml> ...]` (or `--suite
<yaml>`) resolves each config (`base` chain over `configs/ams/default.yaml`, which
documents every default), enumerates sample size x DGP sweep point (`grid.dgp`, e.g.
`p: [...]`) x reference x method label x replicate, pools the configs' fits by
(fit_hash, seed), generates each cohort once and fits every missing one. A method label
is a registered method or a variant (`method_variants`, or `variant_grid`, which
generates labels such as `original_ism[init=dmave,epoch_scale=2,projection=trainable]`);
the fit hash uses the base method and its resolved settings, never the label, so a
variant equal to the default shares the plain fit. Reference-free methods are fitted once
per cohort, not per reference. Storage:

```text
outputs/ams/ams_mixture_v1/n_<n>/data/<data_hash>/rep_<seed>.{npz,json}   cohorts + checksum (git-ignored, regenerable)
outputs/ams/ams_mixture_v1/external/data/<ext_hash>/rep_<seed>.npz       external sample V_ext (git-ignored)
outputs/ams/ams_mixture_v1/n_<n>/fit/<method>/<fit_hash>/rep_<seed>.json one fit (base method; no label): metrics, settings, hashes, git, runtime
outputs/ams/ams_mixture_v1/n_<n>/fit/<method>/<fit_hash>/metadata.json   resolved settings of the setting
outputs/ams/ams_mixture_v1/runs/<utc>_<run name>_<pid>.json              run manifest (configs, resolved configs, jobs + labels)
outputs/tables/ams/<experiment>{.csv,_reps.csv,_paired.csv,.json}        validated per-config summaries (summarize_ams.py)
outputs/tables/ams/round2/master_results.csv, <experiment>_summary.csv   suite master + tables (build_master.py)
```

`fit_hash` covers the method, its (per-method) version and resolved settings, the
cohort's `data_hash` (the resolved DGP without `n_ext`, which only affects V_ext), the
evaluation settings and version, the resolved reference only if the method uses one, and
V_ext's `ext_hash` only if that reference is fitted on V_ext; the grid (sample sizes, sweep
lists, seeds, method labels and reference lists) is not hashed (a sweep point enters only
through the resolved DGP, so the round-1 p in {30, 50, 100} cohorts and the fits of
unchanged methods are reused).
Seeds are the replicate ids (cohort `simulate_ams(dgp, seed)`, reference fit, method
fit and ATT folds all use the replicate id), never the execution order.

**Incremental runs.** Filters select jobs within a config and never change it:

```bash
python scripts/run/run_ams.py --config configs/ams/paper/main.yaml --method dmave       # one method label
python scripts/run/run_ams.py --config configs/ams/paper/main.yaml --p 30 50            # some sweep points
python scripts/run/run_ams.py --config configs/ams/paper/main.yaml --reference external --seeds 1-5
python scripts/run/run_ams.py --suite configs/ams/paper/suite.yaml --list               # dry run (cached / pending)
python scripts/summarize/summarize_ams.py --config configs/ams/paper/main.yaml
python scripts/summarize/build_master.py --suite configs/ams/paper/suite.yaml
```

To add a method, a variant, a sweep point or a sample size, add it to the config's grid and rerun the same
commands: existing fits are reused byte-identically and only the new ones run. The
summarizer recomputes every expected fit hash, checks each file (hash, method, n,
seed, data hash, presence and content of the setting's metadata.json, cohort and V_ext
checksums: against the cohort cache where it exists, otherwise by agreement of all fits
of the same replicate, since cohorts are git-ignored) before merging, and exits with the
exact `run_ams.py` command for anything missing; `--allow-partial` writes a labelled
exploratory table to `outputs/tables/ams/partial/` (build_master: `round2/partial/`)
instead. Summary columns per (p, n, reference, label): median, IQR, mean and MCSE of `alpha_cos2` (squared cosine between the top
eigenvector of H and alpha) and of the relative score error of d_hat
(`score_mse`, methods that estimate d) and of `h_norm_err`, median `beta_cos2`,
`beta_cos2_top2`, eigen-gap (empty for dmave, whose H = B B' has gap 1 by construction,
and offset-corrected for yao_cim), `h_matrix_alpha_cos2` (matrix-subtraction readout of
original_ism) and the oracle network diagnostics, ATT RMSE and bias
(OR, IPW, AIPW via `models/att.att_metrics` on the learned index), and median runtime;
ATT benchmark rows (`att_oracle_index`, `att_balancing_index`, `att_full_linear`,
`att_full_gbm`, `att_unadjusted`) are computed once per cohort.

**Fast checks** (before a full run):

```bash
uv run --with pytest python -m pytest -q tests/                 # unit + integration tests
#   (pytest is not a declared dependency, so `uv sync` removes a hand-installed copy;
#    inside an activated .venv: `uv pip install pytest` then `python -m pytest -q tests/`)
JOBS=6 THREADS=2 bash experiments/run_ams_round2.sh --fast
```

`configs/ams/fast.yaml` runs the main grid at toy size (p in {5, 10}, n = 300, 2
replicates, at most 30 epochs before `epoch_scale`, n_ext 3000) into `outputs/ams_fast/`
and `outputs/tables/ams_fast/`; `--fast` applies the same overrides to any paper config
and to the suite (method, reference and variant lists are kept). Its numbers are not
results.

**Computational requirements (AMS).** CPU only (TensorFlow falls back to the CPU; set
`CUDA_VISIBLE_DEVICES=""` to force it). Measured on a 64-core Linux server under other
load, Python 3.9.13, TF 2.10:

- fast path (`run_ams_round2.sh --fast`, 400 fits of which 386 new): runner about 9 min wall
  (`JOBS=6 THREADS=2`, under other load), build_master about 2.5 min.
- one p = 100 replicate (n = 1000, n0 = 700, seed 1, oracle_marginal, one
  worker x 4 threads), fit time per method in seconds: sasaki_rbf 39.7, sasaki_nn 19.5,
  dmave 15.0, original_bce 11.2, original_ism 4.5, ref_sasaki_nn 4.5, residualized 3.6,
  baptista 2.8, opg_nn 2.3, direct_gaussian 1.9, yao_cim 0.1, oracle < 0.1. Building the
  external ICA reference (n_ext = 20000) takes about 18 s per replicate and the per-cohort
  ATT benchmarks about 3 s. These timings predate the 2026-12-10 tuning (SAVE warm
  starts, Gaussian-baseline Sasaki stage 1 with fixed validation probes, which is about
  2x slower per epoch) and have not been re-measured.
- the n = 2000 cohorts and the full 20-replicate sweep have not been timed.
