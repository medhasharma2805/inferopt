# Progress log

One entry per phase: what was built, real results, failures and bugs found. Numbers appear here only if an artifact
in this repository produced them on this machine.

---

## Phase −1: audit of the legacy project (read-only)

The original project (37 `dayNN.py` scripts, now in `legacy/`) was audited before the upgrade. Its headline ML and
cost results are **superseded** for these reasons:

| Finding | Evidence | Consequence |
|---|---|---|
| Target leakage: label is `p95_latency > 55 ms`, while `p95_latency_ms` (and `avg`, `p99`) are model features | `legacy/day04.py`, `legacy/day26.py` | "recall = 1.0" is a threshold on one input column |
| Aggregate leakage: per-batch tables (breach pressure, Φ_S, grade) computed from all 104 rows, incl. test rows, then joined back as features | `legacy/day25.py` | test information reaches training |
| In-sample scoring: `session_summary.json` counts all 104 rows, 83 of them training rows | `legacy/data/session_summary.json` | reported TP/FN are not generalisation |
| 104 rows / 14 positives, random split over repeats of the same batch size | dataset | ≈3 test positives; grouped leakage |
| Benchmark timed `np.random.randn(1024, 1024)` inside the measured call | `legacy/day03.py` | RNG cost likely dominated the "inference" time |
| "ρ" defined as throughput / max throughput, with no arrival process | `legacy/day22.py` | M/M/1 formulas applied to something that is not a queue |
| Cost model uses invented penalties ($500 + $200 per breach, $30 per false positive, 50k sessions/yr) | `legacy/day30.py` | annual-cost figures are unsupported |
| MySQL password hard-coded and committed | `legacy/day35.py`, `legacy/day36.py` (earlier commits) | removed from the tree in Phase 0; rotation pending (owner) |

Provenance of legacy data: the telemetry CSVs are MEASURED (of the flawed microbenchmark); drift and replay results are
SIMULATED; cost figures are unsupported (invented constants, not list prices).

---

## Phase 0: setup and plan

**Built**
- Branch `upgrade/inferopt`. All legacy scripts, data, `mlruns/`, the old Dockerfile and requirements moved into
  `legacy/` with `git mv` (82 renames, history preserved). Scripts use relative paths, so they still run from
  `legacy/`. Untracked `outputs/` charts moved to `legacy/outputs/`.
- Hard-coded MySQL password replaced by `os.environ.get("MYSQL_PASSWORD", "")`. A tree-wide secret scan found no
  remaining credential literals.
- `pyproject.toml` (ruff with line length 120, pytest), `requirements.txt` (runtime),
  `requirements-torch.txt` (CPU wheel index), `requirements-dev.txt`, `.gitignore`, `.dockerignore`, `.env.example`.
- Package skeleton `inferopt/{profiling,backends,physics,simulation,ml,cost,serving,api,llm}`, `experiments/`,
  `tests/`, `data/measured`, `data/simulated`, `artifacts/`, `docs/figures/`.
- `inferopt/config.py` holds every constant; `experiments/check_env.py` is a portable host and import check.
- `UPGRADE_PLAN.md`: one-day scope, Windows adaptations, acceptance criteria.

**Installed** (pip, no cache): torch 2.16.0+cpu, prometheus-client 0.27.0, httptools 0.9.0, ruff 0.17.8,
httpx 0.29.0. Everything else was already in the venv.

**Issues found**
- **OneDrive dehydrated the venv.** 23,448 venv files (≈0.66 GB, incl. numpy, pandas, scipy, sklearn and psutil)
  were cloud-only placeholders, and `import psutil` failed with `OSError: [Errno 22]`. Likely cause: Storage Sense
  freeing space on a 97 %-full C: drive. Tried: pinned the venv ("always keep on this device", `attrib +P`,
  reversible with `attrib -P`) and read each file to force a download. Only ≈1,200 files came down in ≈10 min,
  and OneDrive downloaded nothing on its own in a 60 s check (22,251 placeholders remained).
  **Resolution:** a new venv at `D:\venvs\inferopt`, outside OneDrive and off the nearly full C: drive. It was created
  from the system Python 3.13.2 and holds only `requirements-torch.txt` + `requirements-dev.txt`. pip temp and cache
  files went to D: (session-only `TMP`/`TEMP`/`PIP_CACHE_DIR`) and were deleted afterwards. The old `venv/` was left
  untouched. VS Code points at the new interpreter through `.vscode/settings.json` (gitignored, local only).
- The old `requirements.txt` pins (e.g. numpy 1.26.4) had no Python 3.13 wheels; replaced with pins verified in
  this venv.
- Available RAM was only 2.4 GB during verification, close to the 2 GB gate. Close other apps before Phase 1 measurements.

**Verification (new venv)**
- `python -m experiments.check_env`: all 18 imports OK; torch 2.16.0+cpu, 4 threads, MKL-DNN available, no CUDA.
- `pytest`: 2 passed. `ruff check` and `ruff format --check`: clean. `pip check`: no broken requirements.
- Torch smoke test: the 4-layer `TransformerEncoder` (d=256, 4 heads, ff=1024) forward pass on an (8, 64, 256)
  input gives finite outputs.

**Status: complete.**

---

## Phase 1: real benchmarking (MEASURED)

**Built**
- `inferopt/profiling/model.py`: `EncoderClassifier` (token + position embeddings, `TransformerEncoder` with d=256,
  4 heads, ff=1024, 4 layers, dropout 0, `enable_nested_tensor=False`, masked mean-pool, 2-class head) and
  `make_batch` (pads to the longest sequence, builds the padding mask).
- `inferopt/backends/`: `InferenceBackend` interface; `TorchBackend` (cpu/mps/cuda; builds inputs *before* the clock,
  synchronises the device before stopping it; memory = RSS on CPU); `FakeBackend` (sleeps `base + per_item·n`,
  records `calls`, optional injected failure).
- `inferopt/physics/roofline.py`: AI, ridge point, attainable GFLOP/s, bound, efficiency.
- `inferopt/profiling/benchmark.py`: Windows-compatible host gate, profile run, roofline measurements, JSON/CSV output.
  - Gate: page-file growth ≤ 50 MB over 10 s (Linux/macOS: `sout`), available RAM ≥ 2 GB, disk ≥ 1 GB.
  - Peak: median of 10 fp32 2048² matmuls. Bandwidth: 64 MB copy between *initialised*, warmed buffers,
    counting read + write.
  - FLOPs: `FlopCounterMode` in grad mode (the inference fast path hides ops from the counter).
  - Bytes: a dispatch-mode counter summing operand + result bytes of every non-view op. This overcounts DRAM
    traffic (no cache reuse), so the AI is a conservative lower bound.
- `experiments/figures.py`: `docs/figures/batch_curve_cpu.png`, `docs/figures/roofline_cpu.png`, drawn from the
  artifacts only.
- Tests: 13 new (8 torch-free, 5 torch, skipped automatically when torch is absent). Total: 15 passed.

**Run conditions:** Windows 11, i5-12500H, torch 2.16.0+cpu, 4 threads, plugged in. Gate before the run: paging
growth 0.1 MB / 10 s, 2.6 GB RAM available. Paging growth during the run: −1 MB, so the run is valid. Background
CPU was ≈19 % just before the run. Config: seq len 64, 15 warm-up + 150 timed passes per batch size, ascending order.

**Results** (`data/measured/roofline_cpu.json`, `data/measured/service_profile_cpu.csv`)

| b | mean ms | median | p95 | p99 | CV | capacity req/s (95 % CI) | AI FLOP/B | GFLOP/s | roofline eff. |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3.23 | 3.04 | 4.11 | 4.82 | 0.22 | 309 (299–320) | 11.1 | 138 | 0.51 |
| 2 | 5.71 | 6.43 | 6.82 | 7.17 | 0.21 | 350 (339–363) | 14.2 | 130 | 0.45 |
| 3 | 7.36 | 6.91 | 9.57 | 12.02 | 0.34 | 408 (386–429) | 16.2 | 182 | 0.63 |
| 4 | 8.09 | 7.06 | 11.90 | 15.22 | 0.28 | 494 (473–515) | 17.4 | 238 | 0.82 |
| 6 | 12.21 | 11.03 | 17.26 | 17.96 | 0.25 | 491 (472–511) | 18.9 | 228 | 0.79 |
| 8 | 14.94 | 13.42 | 21.97 | 23.17 | 0.23 | 536 (516–555) | 19.7 | 250 | 0.86 |
| 12 | 23.79 | 23.01 | 33.28 | 34.13 | 0.24 | 504 (487–524) | 20.5 | 219 | 0.76 |
| 16 | 31.33 | 28.46 | 44.46 | 60.36 | 0.27 | 511 (489–533) | 21.0 | 236 | 0.82 |
| **24** | 38.56 | 36.75 | 51.58 | 60.52 | 0.14 | **622 (608–636)** | 21.5 | 274 | 0.95 |
| 32 | 53.72 | 52.54 | 62.56 | 65.81 | 0.09 | 596 (587–604) | 21.7 | 256 | 0.88 |
| 48 | 97.62 | 95.17 | 119.30 | 129.12 | 0.12 | 492 (482–501) | 22.0 | 212 | 0.73 |
| 64 | 142.17 | 139.09 | 183.97 | 202.41 | 0.15 | 450 (439–461) | 22.1 | 193 | 0.67 |

Peak 289.2 GFLOP/s, bandwidth 24.3 GB/s, ridge 11.9 FLOP/byte. Process RSS 236 → 292 MB from b=1 to b=64.
Capacity knee: **b = 24** (622 req/s); its bootstrap CI does not overlap b=32's within this run.

**Interpretation and caveats**
- Compute-bound for b ≥ 2 even with the conservative AI. b = 1 sits at AI 11.1, just under the 11.9 ridge, so it is
  borderline. Because the byte count overestimates traffic, the true AI is higher and b = 1 is probably compute-bound
  too; this is not proven. The encoder weights (≈3.16 M params ≈ 12.6 MB; the 2.1 M-param embedding table is only
  read row by row) fit in the 18 MB L3 cache, so a DRAM-bandwidth roof is a pessimistic ceiling for small batches.
- Above b = 32, achieved GFLOP/s falls (274 → 193). *Hypothesis:* per-layer activations (≈33–44 MB estimated at
  b = 48–64) no longer fit in cache. Not verified with hardware counters.
- The capacity curve is not smooth: a plateau at b = 4–16 (≈490–535 req/s), then a jump at b = 24. *Hypothesis:*
  oneDNN kernel or blocking choice changes with matrix shape, or scheduling on hybrid P/E cores. Not verified.
- Service-time CV is high at small batches (0.21–0.34). This is expected on a Windows laptop with background load
  and hybrid cores, and is the reason the queueing model uses the measured second moment (M/G/1, not M/M/1).
- **Single run.** Within-run CIs are tight, but run-to-run variation was not measured. Some drift is visible:
  first vs last 50 passes, b=1 went 2.8 → 3.4 ms and b=64 went 154.5 → 138.1 ms. Batch sizes ran in ascending order,
  so thermal or background drift is confounded with batch size.
- Efficiency 0.95 at b = 24 relative to a single-shape matmul peak suggests the "peak" may be slightly understated
  (one shape, one 10-rep measurement).
- Process RSS is MEASURED; `activation_mb_est` is ESTIMATED analytically.

**Host state after the run:** C: 3.45 GB free, D: 143.7 GB free, 1.84 GB RAM available. RAM is now *below* the
2 GB gate; close apps before Phase 5 measurements.

---

## Phase 2: physics and simulation (SIMULATED, driven by MEASURED service times)

**Built**
- `inferopt/physics/service.py`: `ServiceTimeModel`, 201 quantiles per measured batch size from
  `service_profile_cpu.csv`, piecewise-linear quantile function.
  - Exact `mean_ms` and `second_moment_ms2` of that distribution; `quantile_ms`, inverse-CDF `sample_ms`,
    `capacity_rps(b) = b / E[S(b)]`.
  - Unmeasured batch sizes use linearly interpolated quantile vectors. Units: ms and requests/s throughout.
- `inferopt/physics/queueing.py`: the spec's batch-level M/G/1 model.
  - Damped fixed point for the effective batch k; ρ = (λ/k)·E[S(k)]; Pollaczek–Khinchine W_q.
  - p95 = fill wait + p95 service + exponential-tail p95 of the wait.
  - Explicit unstable result (ρ ≥ 1 → 10 s sentinel); an M/M/1 helper for comparison.
- `inferopt/serving/policies.py`: `BatchPolicy` protocol (`admit` / `current` / `observe`), `BatchObservation`,
  `FixedPolicy`. Shared by the simulator now and the server in Phase 4.
- `inferopt/simulation/simulator.py`:
  - `simulate` / `simulate_trace`: fast fixed-policy discrete-event simulation, seeded, with pre-drawn uniforms.
  - `simulate_policy`: replays an exact trace against any policy object with an injectable `SimClock`, a queue
    bound, admission control and an optional `service_scale(t)` for slowdown scenarios.
  - Test: with a fixed policy it produces exactly the same latencies as `simulate_trace`.
- `inferopt/simulation/scenarios.py`: 800 random configurations.
  - λ ~ U(5 %, 110 %) of the best measured capacity (623.6 req/s at b=24); B ∈ {1, 2, 4, 8, 16, **24**, 32, 64};
    τ ∈ {1, 2, 5, 10, 20} ms; SLA ∈ {50, 100, 200} ms.
  - 20,000 Poisson requests per run, first 10 % dropped. Also writes a P-K validation and a load grid.
- `inferopt/ml/features.py`: pre-run features only.
  - Raw: `arrival_rps, max_batch, max_wait_ms, sla_ms`. Physics: `rho, load_vs_capacity, log_pred_p95_over_sla,
    arithmetic_intensity`.
  - Outcomes are stored with an `out_` prefix; the label is `breach = out_p95_ms > sla_ms`.
- `docs/figures/simulation_cpu.png`: load curves, P-K validation, analytical vs simulated, breach distribution.
- Tests: 15 new (service moments vs sampling, fixed-point bounds, P-K within 7 % at ρ = 0.3/0.5/0.6 on synthetic
  service and at ρ = 0.5 on the measured profile, batch limits, reproducibility, policy-replay equivalence,
  admission/rejection accounting, slowdown, leakage guards). Total: **30 passed**.

**Results** (`data/simulated/`, generated in 74 s)
- **Simulator vs Pollaczek–Khinchine** (B = 1, wait 0, 200k requests, measured S(1) with CV 0.216): relative error
  of the mean wait between −1.9 % and +1.4 % for ρ = 0.1–0.9. The simulator is validated against exact M/G/1 theory.
  M/M/1 overestimates the wait ≈ 1.9× because it assumes CV = 1.
- **Dataset:** 800 rows × 27 columns; 301 breaches (37.6 %), 499 non-breaches. Breach rate by SLA: 44.1 % at 50 ms,
  35.2 % at 100 ms, 34.2 % at 200 ms.
- **Analytical p95 vs simulated p95** (the 446 configs the model calls stable), MAPE by predicted ρ:

  | ρ bin | n | MAPE | median signed error |
  |---|---|---|---|
  | 0–0.5 | 195 | 30 % | +24 % |
  | 0.5–0.7 | 111 | 79 % | +81 % |
  | 0.7–0.85 | 58 | 137 % | +142 % |
  | 0.85–1.0 | 82 | 1,498 % | +342 % |

- Rule "analytical p95 > SLA" on the 800 scenarios: accuracy 0.816, precision 0.673, recall 0.997. It is
  conservative: it catches almost every breach but raises many false alarms. This is the bar Phase 3 must beat.

**Failure found in the spec's analytical model (established)**
- When batches fill up while the server is busy (λ·E[S(k)] > 1 + λτ) and k < B, the fixed point is k = λ·E[S(k)],
  which makes ρ = (λ/k)·E[S(k)] = 1 **by construction**, so the model reports "unstable".
- The simulator shows these systems are stable, because batch size grows with load (self-regulation). Of 354
  configs predicted unstable, **136 have k < B**. There the simulator serves a median 99.7 % of offered load with a
  median p95 of 80 ms, and 53 % of them meet their SLA. The other 218 (k = B) really are overloaded: median 76.6 % of
  load served, 100 % breach.
- Even in the stable regime, the model overestimates p95 at every load (+24 % at low load), because it sums three
  separate p95s and charges the full fill time. The predicted effective batch matches the simulator at low load
  (1.06 vs 1.06 at 5 % load, b = 24) but underestimates it at moderate load (1.56 vs 1.95 at 45 %).
- Tried: a parameter-free bound for the self-regulating regime (p95 ≈ 2 × S_p95(k)). It **failed**: simulated p95
  was a median 4.3× S_p95(k) with a very long tail (p90 165×), MAPE 56 %. It was not adopted, and no formula was
  tuned on the evaluation data.
- Decision: keep the spec's model as a conservative, pre-run physics feature and use the **simulator** as the
  reference for capacity and cost. Phase 3 measures whether the physics features still add value.

**Caveats**
- Labels are SIMULATED: they inherit the assumptions of Poisson arrivals, independent service times drawn from the
  profile (no correlation between consecutive batches), no HTTP or framework overhead, and FIFO batching.
- Overloaded runs are finite (20,000 requests), so their p95 depends on run length. The breach label is still
  correct (far above every SLA).
- In the breach-by-load panel, batch, wait and SLA were drawn at random, so each bar mixes different batch sizes.
  Example: at 50–70 % load, SLA 200 shows a higher breach rate than SLA 100. That is a sampling-mix effect, not
  physics.

**Host after Phase 2:** C: 4.53 GB free, D: 143.7 GB free, 2.75 GB RAM available; `data/simulated/` is 280 KB.

---

## Phase 3: SLA-breach predictor and drift monitoring (labels SIMULATED)

**Built**
- `inferopt/ml/train.py`: six candidates, the full evaluation protocol, a pre-registered `select_model`, the saved
  predictor, MLflow logging, and a drift demo.
  - Candidates: rule ρ > 0.85; rule analytical p95 > SLA; LogReg (StandardScaler + balanced) and
    HistGradientBoosting, each on raw and on raw + physics features.
  - Preprocessing lives inside sklearn `Pipeline`s, so the scaler is fitted on training folds only.
  - Evaluation: 3×5 repeated stratified CV (out-of-fold, seed 42); held-out leave-one-batch-size-out (mean of 8
    folds), unseen top-25 % arrival rate, unseen SLA = 100 ms.
  - Ranking metrics use continuous scores (rules: ρ and log(pred p95 / SLA)). Classification metrics use fixed
    thresholds (rules: their own; ML: 0.5). Precision is also compared at matched recall.
- `inferopt/ml/drift.py`: `DriftMonitor`, PSI (> 0.1 moderate, > 0.25 major) + two-sample KS over a bounded
  500-row window.
- `docs/figures/ml_cpu.png`: AP dot plot, PR and ROC curves, confusion matrix, calibration, coefficients.
- Outputs:
  - `artifacts/sla_model.joblib` and `artifacts/model_comparison.json`;
  - `data/simulated/oof_scores_repeat0.csv` and `data/simulated/drift_demo.json`;
  - MLflow runs in `mlflow.db` (SQLite, gitignored).
- Tests: 11 new (leakage, pipeline scaler, disjoint splits, ECE, selection rule, PSI/KS, window bound, two
  regressions). Total: **41 passed**.

**EDA:** 800 rows, 0 missing, 0 non-finite, 0 duplicate feature rows; 499 OK / 301 breach. Pearson r with the
label: load_vs_capacity 0.80, log_pred_p95_over_sla 0.77, arrival_rps 0.77, rho 0.73, arithmetic_intensity −0.24,
max_batch −0.11, sla_ms −0.07, max_wait_ms 0.03.

**Results** (`artifacts/model_comparison.json`)

| model | CV AP | CV ROC | prec | rec | F1 | acc | Brier | ECE | FP / FN (3×800) | LOBO AP | high-load AP | SLA-100 AP | **mean held-out AP** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rule ρ > 0.85 | 0.943 | 0.961 | 0.688 | 0.997 | 0.814 | 0.829 | n/a | n/a | 408 / 3 | 0.893 | 0.989 | 0.962 | 0.948 |
| rule pred p95 > SLA | 0.826 | 0.931 | 0.673 | 0.997 | 0.803 | 0.816 | n/a | n/a | 438 / 3 | 0.819 | 0.964 | 0.780 | 0.854 |
| logreg raw | 0.943 | 0.963 | 0.789 | 0.886 | 0.835 | 0.868 | 0.081 | 0.056 | 214 / 103 | 0.987 | 0.992 | 0.926 | 0.968 |
| **logreg raw+physics** | 0.990 | 0.994 | 0.919 | 0.976 | 0.946 | 0.958 | 0.031 | 0.028 | 78 / 22 | 0.989 | 0.998 | 0.989 | **0.992** |
| hgb raw | 0.994 | 0.996 | 0.963 | 0.969 | 0.966 | 0.974 | 0.022 | 0.018 | 34 / 28 | 0.952 | 0.994 | 0.951 | 0.966 |
| hgb raw+physics | 0.996 | 0.997 | 0.976 | 0.972 | 0.974 | 0.980 | 0.017 | 0.014 | 22 / 25 | 0.994 | 0.999 | 0.988 | 0.993 |

CV AP standard deviation across repeats is ≤ 0.0008 for every model.

Matched recall (OOF, CV repeat 1). At the rule's recall of 0.997, precision is 0.694 (ρ rule), 0.716 (p95 rule),
0.713 (logreg raw), 0.845 (logreg raw+physics), 0.845 (hgb raw) and 0.852 (hgb raw+physics). At recall 0.95:
0.781, 0.780, 0.767, 0.941, 0.954, 0.980.

**Selection (pre-registered rule): `logreg_raw+physics`.** The best ML model (hgb raw+physics, 0.993) beats the
best rule (ρ > 0.85, 0.948), and logistic raw+physics (0.992) is within 0.01 of it, so logistic is preferred.

**Do physics features help on unseen high load?** Yes, and most for trees. Test set: 200 rows, prevalence 0.935.
- AP is inflated there: a constant "breach" predictor scores 0.935. ROC and the error counts are more informative.
- hgb raw collapses: recall 0.770, 43 false negatives. Trees cannot extrapolate beyond the arrival rates seen in
  training. With physics features hgb recovers recall 0.973 with 5 FN and 1 FP; ROC 0.922 → 0.990.
- logreg: ROC 0.880 → 0.965, FP 13 → 7, FN 0 in both.
- The analytical p95 is badly biased in absolute terms (Phase 2), yet as a *feature* it still ranks risk well
  (r = 0.77). The model learns to recalibrate it.
- In leave-one-batch-out, physics features remove hgb's weak folds (b = 4: 0.882 → 1.000; b = 24: 0.826 → 1.000).

**Drift demo** (`data/simulated/drift_demo.json`; windows of 600 sampled configs into a 500-row window):
- Same distribution: status *none*; max PSI 0.070 (log_pred_p95_over_sla).
- Shifted high load (60–110 % load, waits 10–20 ms): status *major* on exactly the shifted features (arrival_rps
  PSI 3.81, max_wait_ms 5.29, rho 2.37, load_vs_capacity 3.02, log_pred_p95_over_sla 2.34). Unshifted max_batch,
  sla_ms and arithmetic_intensity stayed at *none*.

**Bugs found and fixed**
1. *False drift alarm.* The same-distribution window first reported **major** drift on `arithmetic_intensity`
   (PSI 0.98, KS p = 5e-5) while `max_batch`, its only input, showed PSI 0.03.
   - Cause: CSV round-trip noise (−3.6e-15) on a discrete feature whose values sat exactly on decile bin edges.
   - Fix: round to 9 decimals before PSI and KS; discrete features (≤ 10 unique values) get one bin per value with
     midpoint edges. Regression test added.
2. *Unloadable model artifact.* Running training as `python -m` pickled the classes as `__main__.MLModel`, so the
   artifact could not be loaded anywhere else (it would have broken the Phase 4 API).
   - Fix: the entry point calls `main()` through the importable module. A test now loads the saved artifact and
     predicts with it.

Both fixes changed no model metrics (re-run is identical, seeded).

**Caveats**
- **Selection bias:** the held-out splits were used to *select* the model, so 0.992 is optimistic; there is no
  untouched test set.
- **Labels are SIMULATED.** The model predicts what the simulator says, inheriting its assumptions (Poisson
  arrivals, independent service times, no HTTP overhead). Phase 5 checks that against the real server.
- The problem is easy once load relative to capacity is known: a single physics feature explains most of it, and
  the top models differ by < 0.01 AP. The ML gain over the ρ rule comes mainly from precision (fewer false alarms),
  not recall.
- Calibration curves are jagged in the middle bins because confident models leave few predictions between 0.2
  and 0.8. ECE is still low (0.014–0.056). LogReg with balanced class weights over-predicts the breach probability
  at mid-range scores (ECE 0.028).
- The drift windows are sampled configurations, not real traffic.

**Host after Phase 3:** C: 4.5 GB free, D: 143.7 GB free, 2.6 GB RAM available.

## Phase 4 — Serving, dynamic batching, adaptive controller, FastAPI

**Status: complete. Waiting for approval before Phase 5.**

### What was built
- `inferopt/serving/batcher.py`: `DynamicBatcher`. It uses asyncio with a bounded queue and one worker thread
  (`ThreadPoolExecutor(max_workers=1)`), so the model runs one batch at a time and the event loop stays free.
  - Each batch is isolated, so a failing batch does not kill the loop.
  - Cancelled requests are dropped before they reach the model.
  - Start and stop are graceful.
  - It keeps a bounded `BatchRecord` history.
- `inferopt/serving/policies.py`:
  - `FixedPolicy`.
  - `AdaptiveBatchController`: the same class runs in the simulator and in the server.
  - `NaiveUtilizationPolicy` (ρ ≤ 0.75), kept as a documented counter-example.
- `inferopt/serving/app.py` and `inferopt/api/routes.py`: FastAPI endpoints `/health`, `/infer`, `/stats`, `/metrics`,
  `/predict`, `/recommend`, `/cost` (501 until Phase 6), `/drift` and `/report`. Swagger is at `/docs`.
- `inferopt/serving/metrics.py`: Prometheus metrics on a per-app registry, covering:
  - requests by outcome;
  - latency, queue wait, batch execution time and batch size;
  - queue depth and controller state;
  - process RSS;
  - breach probability and drift PSI.
- `inferopt/serving/logging.py`: one JSON object per log line.
- `inferopt/llm/reporter.py`: a template-based `/report` with alerts. The LLM summary is deferred.
- `inferopt/cost/capacity.py`: writes `artifacts/capacity_tables.json`, which `/recommend` uses.
- `experiments/traffic.py` (Poisson, piecewise, MMPP-2 bursts) and `experiments/controller_eval.py` (simulation mode).

### Request lifecycle
1. `POST /infer` validates `seq_len` (1–512).
2. `submit()` checks the queue bound and asks `policy.admit(depth)`. A refusal returns 503 straight away
   (`Overloaded`).
3. The request waits in the queue. The worker forms a batch when it reaches `max_batch` or when `max_wait` has
   passed since the oldest request.
4. The batch runs on the single executor thread. Every request in it receives `exec_ms`, `queue_wait_ms`,
   `total_ms` and `batch_size`.
5. Afterwards `policy.observe()` updates the EWMA slowdown and the metrics are recorded.
6. If the backend raises an error, every request in that batch gets 500 (`BatchFailed`) and the loop continues.
   If a client disconnects, its request is skipped.
7. On shutdown, the batch in flight finishes. Requests still queued get 503 (`ShuttingDown`).

### Controller design
- **Knee:** the measured batch size with the highest capacity that fits the memory budget. This is b = 24 from
  `service_profile_cpu.csv`; it is not hard-coded.
- **Predicted latency** of a new request at queue depth d:
  `slowdown × (ceil((d+1)/knee) + 1) × E[S(knee)]`.
  - Admit the request if the prediction is ≤ SLA, or if the queue is empty.
  - At slowdown 1 this allows a queue of at most 23 requests.
- **Slowdown:** an EWMA (α = 0.05) of measured execution time ÷ expected execution time, clamped to [0.5, 20].
- **Empty-queue admission** prevents a lockout. Without it, a high slowdown rejects everything, so no new
  observations arrive and the slowdown never recovers. A test shows this lockout.
- **The naive policy fails.** It chooses the smallest batch with ρ ≤ 0.75 and never rejects, so overload turns into
  queueing delay instead of rejections.

### Simulation results (SIMULATED on MEASURED service times, SLA 100 ms)
Source: `data/simulated/controller_eval_sim.csv`.
- **Adaptive:** p95 stayed ≤ 100 ms on every trace (64–80 ms).
  - Outside overload it behaves exactly like `greedy_knee`.
  - steady_110 (110 % load): 11.9 % shed (unavoidable floor ≈ 9.2 %), 12.1 % violations, goodput 604 req/s.
- **Naive ρ ≤ 0.75:** violation rate 74.6 % on bursty traffic, 99.6 % on steady_110 and 69.9 % on the degraded host.
  Even at 60 % load its p95 is 54 ms, against 26 ms for greedy_knee.
- **Degraded host** (1.6× slowdown in the middle third):
  - adaptive: 21.1 % violations, p95 78.6 ms;
  - adaptive without calibration: 18.0 % violations, but p95 111.6 ms, above the SLA. This is a real trade-off.
- **Recovery:** after the slowdown ended, the estimate fell from 1.68 to 1.14 within 0.5 s.
- **120 % overload test** (3 seeds): 16.7–18.0 % shed (floor 15.7–17.2 %), p95 79.4–81.8 ms, ≤ 0.19 % late,
  goodput ≈ 616 req/s. Parameters were not tuned to make it pass.

### Capacity tables (SIMULATED)
- Feasible means simulated p95 ≤ SLA and λ ≤ 0.85·μ_B.
  - SLA 50: b = 24, w = 0 at 458.1 req/s.
  - SLA 100 and 200: b = 24, w = 0 at 530.0 req/s.
- A first design capped the busy fraction instead. That bound every SLA at the same 426.7 req/s, so it was rejected.
  The evidence is kept in `capacity_tables_busycap_rejected.json`.

### Verification
- 60 tests pass (19 of them for serving), and Ruff reports no issues.
- Live smoke test with the real TorchBackend (adaptive:100):
  - `/health` returned ok with knee 24; one `/infer` took 11.9 ms execution and 13.9 ms total.
  - `/docs` returned 200, `/metrics` exposed `inferopt_requests_total`, `/predict` matched the logreg model,
    `/cost` returned 501 and invalid input returned 422.

### Bugs found and fixed
- `refresh_process` called `current()`, which has side effects for the naive policy. It now calls `state()`.
- Graceful shutdown was draining the queue instead of failing the waiting requests. `_run` now returns as soon as
  the server is stopping.
- The capacity busy-fraction cap was replaced (see above).

### Known limitations
- **Over-rejection on a degraded host.** In the degraded middle third the controller rejected 57.6 %, while the
  floor was ≈ 22.6 %. The spec formula charges a full knee batch even when the queue is empty: 2 × 1.62 × 38.6 ≈
  125 ms > SLA.
  - The formula was left unchanged so it is not tuned on the evaluation traces.
  - Planned fix: charge E[S(min(knee, d+1))] for the request's own batch.
- All controller results are simulated. Phase 5 validates against the real server.
- Windows runs without uvloop. `/cost` stays 501 until Phase 6, and `/report` uses templates (no LLM).

### Run locally
```
set INFEROPT_BACKEND=torch          (or fake)
set INFEROPT_POLICY=adaptive:100    (or fixed:24:0)
D:\venvs\inferopt\Scripts\python.exe -m uvicorn inferopt.serving.app:app --host 127.0.0.1 --port 8000 --http httptools
```
Swagger: http://127.0.0.1:8000/docs

**Host after Phase 4:** C: 4.8 GB free, D: 154.3 GB free, 3.1 GB RAM available (16.8 GB total).

## Phase 5 — Real server validation and load testing (MEASURED)

**Status: complete. Waiting for approval before Phase 6.**
Host: Windows 11, i5-12500H (4 P-cores + 8 E-cores), CPU torch with 4 threads, client and server on the same machine,
HTTP over 127.0.0.1. Every number below comes from `data/measured/*` or `data/simulated/*` artifacts.

### Correction to the Phase 4 report
I wrote that "adaptive p95 stayed between 64 and 80 ms on all traces". That is wrong. The 64–80 ms range applies to
the high-load traces only (steady_85, steady_110, step, bursty, bursty_heavy, degraded). At steady_60 the adaptive,
greedy_64 and greedy_knee policies all give **26.5 ms**, and naive_rho75 gives **53.8 ms** (`controller_eval_sim.csv`).
The data was consistent; my summary sentence was not.

### What was built
- `experiments/server.py`: the production app plus `/_admin` hooks:
  - per-batch records;
  - injected slowdown;
  - graceful shutdown;
  - warm-up for every batch size;
  - CPU pinning.

  `ServerProcess` starts and stops the server. It sends the log to a file (a full pipe could block the server) and
  resolves the real PID behind the venv launcher.
- `experiments/loadgen.py`: aiohttp open loop (seeded schedule) and closed loop (N users).
  - Every request records both the scheduled and the actual send time, so the send lag and the latency corrected for
    coordinated omission are both available.
  - Outcomes are ok, rejected, error, timeout and conn_error.
  - A ResourceMonitor tracks system CPU, server CPU and RSS, load-generator CPU, available RAM and page-file use.
  - Validity gates are fixed in code before any run: send-lag p99 ≤ 10 ms, client connection errors ≤ 1 %,
    available RAM ≥ 2 GB, page-file growth ≤ 50 MB.
- `experiments/load_sweep.py`:
  - drain guard;
  - `--resummarize` (recompute summaries from raw data);
  - `--unpinned` and `--tag` for alternative datasets.
- `experiments/model_validation.py`: M/M/1, M/G/1 and DES predictions against the measured runs, plus decomposition
  diagnostics.
- `experiments/controller_eval.py`: `--mode real`, `--mode fix-check` and `--mode replay-slowdown`.
- `experiments/core_check.py`: P-core vs E-core timing.
- Three figures: `docs/figures/serving_sweep_cpu.png`, `serving_hybrid_cpu_cpu.png` and `serving_controller_cpu.png`.
- `ControllerConfig.own_batch="exact"`: an opt-in candidate fix. It is **not adopted** (see below).
- Tests: `tests/test_phase5.py` adds 5 tests.
  - It covers violation accounting, the gates, the exact formula with the default unchanged, the M/M/1 reference,
    and an end-to-end HTTP open-loop run that spawns and stops a fake-backend server.
  - A timing race in the Phase 4 test `test_cancelled_request_is_skipped` was fixed. With Windows' 15.6 ms timer the
    test's sleeps could outlast its 30 ms fake batch. The batch is now 200 ms; the assertion is unchanged.

### Methodology problems found and fixed during the phase
1. **Backlog carry-over between runs.**
   - When a client times out, Starlette does **not** cancel the server-side handler. The abandoned request stays
     queued and is still executed, so an overloaded run left a backlog that inflated the next run's latency.
   - Example from sweep 1: `fixed:8:5` at 50 % load had p95 1954 ms when it ran right after an overload run.
   - Fix: a drain guard waits until the server queue is empty before each run.
   - Sweep 1 is kept as **superseded** evidence in `data/measured/superseded/` and is not used.
2. **Throughput definition.** The first summary counted responses received after the window closed, which hid
   overload. Throughput now means responses completed inside the window; `served_rps` (eventually served) is reported
   separately. All runs were re-summarised from the raw data.
3. **Hybrid CPU (the main finding).**
   - In the unpinned sweeps, the in-server batch time relative to the offline profile was roughly fixed per server
     process, but differed between processes: 0.72–0.79× in one, 1.3–2.0× in another, and 2.0–2.5× in a third.
   - The same policy at the same load therefore went from healthy to collapsed. For example, `fixed:24:0` at 70 %
     load had p95 62 ms in one session and 3336 ms in another.
   - **Verified cause** (`core_check.py`): a b=24 batch takes **37.1 ms** pinned to CPUs 0–7 (P-cores), **73.4 ms**
     pinned to CPUs 8–15 (E-cores) and **66.7 ms** unpinned. The offline profile gives 38.5 ms.
   - Fix: the server is pinned to CPUs 0–7 and the load generator to CPUs 8–15. The primary dataset is
     `load_sweep.csv` (pinned). `load_sweep_unpinned.csv` is kept as a valid measurement of unpinned behaviour.
   - Trade-off: pinning buys consistency, not the best case. One lucky unpinned session (0.72–0.79×) was faster than
     the pinned one (≈0.9×). Why is unverified; one hypothesis is that pinning to 0–7 puts threads on hyper-thread
     siblings.

### Load sweep, pinned (30 runs, all 30 valid; 15 s each, first 10 % dropped; send-lag p99 2.0–5.3 ms)

| Policy | Load | Offered req/s | Throughput | Goodput (≤ SLA) | p50 ms | p95 ms | Violations |
|---|---|---|---|---|---|---|---|
| fixed:24:0 | 30 % | 191 / 183 | 191 / 181 | 191 / 183 | 5.3 / 5.0 | 11.7 / 11.0 | 0 |
| fixed:24:0 | 50 % | 313 / 314 | 313 / 313 | 313 / 314 | 8.1 / 8.1 | 18.6 / 17.7 | 0 |
| fixed:24:0 | 70 % | 429 / 438 | 428 / 435 | 423 / 438 | 15.5 / 16.2 | 51.6 / 47.5 | 1.3 % / 0 |
| fixed:24:0 | 85 % | 518 / 530 | 518 / 527 | 469 / 496 | 37.8 / 34.8 | 116.6 / 104.5 | 9.6 % / 6.4 % |
| fixed:24:0 | 95 % | 600 / 592 | 530 / 521 | 4 / 0 | 894 / 897 | 1582 / 1669 | 99 % / 100 % |
| fixed:8:5 | 30–70 % | 161–377 | = offered | = offered | 10.9–15.2 | 15.5–29.6 | 0 |
| fixed:8:5 | 85 % | 462 / 455 | 460 / 454 | 462 / 455 | 29.7 / 18.2 | 61.2 / 36.2 | 0 |
| fixed:8:5 | 95 % | 503 / 509 | 502 / 505 | 501 / 509 | 32.1 / 31.9 | 75.7 / 66.1 | 0.4 % / 0 |

Each cell shows repeat 1 / repeat 2. Load is relative to each policy's own offline capacity (623.6 req/s at b=24 and
536.2 req/s at b=8), so the same percentage is a different absolute rate for the two policies.

**Other sweep runs (no error results in any run):**
- **Bursty (MMPP-2):**
  - fixed:24:0 at 50 % and 70 % mean load: p95 460 and 286 ms, violations 38 % and 24 %;
  - fixed:8:5: p95 209 and 681 ms, violations 24 % and 45 %.
  - The mean load is moderate, but bursts run at 4× the quiet rate.
- **Variable sequence length (U{16..112}, mean 64), fixed:24:0:**
  - at 50 % load, p95 916 ms and 86 % violations; at 70 %, collapse (32 % timeouts, 100 % violations).
  - The in-server batch time was 77–84 ms (p50) instead of 44 ms, because each batch is padded to its longest request.
    The fixed-length profile does not describe this workload.
- **Closed loop, fixed:24:0, with 1 / 8 / 24 / 64 users:** 252 / 478 / 537 / 565 req/s, p95 4.6 / 20.9 / 54.3 /
  143.9 ms. Measured peak sustained throughput: **565 req/s**.
- **Resources:** server CPU 336–404 % (≈4 cores, matching torch's 4 threads), server RSS 420–625 MB, load-generator
  CPU 10–29 %, system CPU 23–31 %, available RAM ≥ 4.07 GB, page-file growth ≤ 6 MB.

**Measured in-server capacity:**
- At the knee b=24: mean batch 43.03 ms over 1364 batches, against 38.49 ms offline. That is **557.7 req/s against
  623.6 offline (−10.6 %)**.
- Small batches run faster in the server than offline (b=1–3: 0.80–0.87×).
- This explains `fixed:24:0` at "95 %": 600 req/s offered is more than the real knee capacity of 558 req/s, so the
  run is genuinely overloaded.

### Simulation vs reality (pinned, 20 valid Poisson runs; `model_validation_summary.json`)

| MAPE % | M/M/1 | M/G/1 | DES (offline profile) |
|---|---|---|---|
| client p50, all / ≤ 70 % / > 70 % | 71.8 / 75.4 / 66.5 | 57.4 / 57.4 / unstable | **19.6 / 11.2 / 32.2** |
| client p95, all / ≤ 70 % / > 70 % | 51.3 / 47.6 / 56.8 | 162.7 / 162.7 / unstable | **23.0 / 9.4 / 43.3** |
| server p95, all / ≤ 70 % / > 70 % | 48.7 / 42.5 / 58.1 | 187.0 / 187.0 / unstable | **22.8 / 9.1 / 43.3** |

- **M/G/1:** predicts "unstable" (ρ ≥ 1) for 12 of the 20 runs. This is the self-regulating batching regime found in
  Phase 2. In the 8 runs where it does predict, its client p95 is 1.3–5.9× too high (median 1.8×).
- **M/M/1 at peak capacity:** too optimistic everywhere.
- **The simulator is the only usable predictor:** within about 10 % up to 70 % load, and poor above 70 %.
- **Unpinned data:** DES p95 MAPE is 50 %, against 23 % pinned. No model that assumes a fixed service time can predict
  a host whose speed changes by 2×.

**Error decomposition. Verified (measured in the same runs):**
1. The full b=24 batch is 12 % slower in the server than offline. Replaying the DES with each run's in-server/offline
   ratio cuts the > 70 % p95 error from 43 % to 28–30 %. At 95 % load it predicts 1.3 s against 1.6 s measured, where
   the offline DES predicted 0.1 s.
2. HTTP, client and scheduling overhead: median 1.1–4.7 ms per request and p95 1.4–9.7 ms, growing with load. It is
   20–25 % of the median at 30 % load and under 10 % at 85 % load. Adding it gives the best client-side match: p95
   MAPE 19.4 %.
3. The gap between batches on the inference thread is small: median 0.4–0.9 ms. (`fixed:8:5` at light load shows
   gaps up to 5.7 ms, but that is its 5 ms wait, not overhead.)
4. Queue wait dominates near saturation: 1.53 s of the 1.58 s p95 at 95 % load.

**Hypotheses (not verified):**
- At moderate load the real server forms larger batches than the DES (mean 6.1 against 3.4 at 70 %), so arrivals seem
  to accumulate during event-loop and HTTP processing. The mechanism was not isolated.
- Near saturation, small capacity errors produce huge latency differences, so p95 above 70 % is intrinsically hard to
  predict from a profile.

### Controller evaluation on the real server
Setup: identical seeded traces (the same seeds as Phase 4), 20 s each, SLA 100 ms, server restarted for every run.
21 of the 24 runs are valid. The 3 invalid runs failed the send-lag gate: greedy_64 on steady_110 and bursty_heavy,
and greedy_knee on steady_110, all overload collapses where the client handles thousands of requests in flight. They
are kept and flagged; excluding them would not change any conclusion.

| Trace | Policy | Goodput req/s | p95 ms | Rejected | Violations |
|---|---|---|---|---|---|
| steady_60 | all 4 policies | 376 (all served) | 24.2–26.1 | 0 | 0 |
| steady_110 | fixed_b8 / greedy_64 / greedy_knee | 11 / 5 / 13 | 4036 / 4399 / 4056 | 12 / 13 / 8 % | 98–99 % |
| steady_110 | **adaptive** | **515** | **99.2** | 21.6 % | 25.1 % |
| step_30_85_30 | fixed_b8 / greedy_64 / greedy_knee | 235 / 219 / 219 | 260 / 266 / 179 | 0 | 22–28 % |
| step_30_85_30 | **adaptive** | **296** | **63.0** | 0.8 % | 1.8 % |
| bursty | fixed / greedy / knee | 93 / 82 / 98 | 847–1001 | 0 | 80–83 % |
| bursty | **adaptive** | **333** | **107.9 (above the SLA)** | 25.9 % | 30.7 % |
| bursty_heavy | fixed / greedy / knee | 170 / 138 / 180 | 1296–1489 | 0 | 59–68 % |
| bursty_heavy | **adaptive** | **336** | **96.9** | 19.5 % | 22.7 % |
| degraded (injected 1.6×) | fixed / greedy / knee | 169 / 118 / 140 | 2043–2513 | 0 | 67–77 % |
| degraded | **adaptive** | **390** | **92.3** | 18.9 % | 22.7 % |

- **Best policy: adaptive.** It has the highest goodput on every trace that stresses the system, and ties at
  steady_60. Under overload every fixed or greedy policy collapses, because it queues instead of refusing; adaptive
  converts that overload into fast 503s.
- **Overload floor:** at steady_110 the floor is 1 − 557.7/687.2 = **18.8 %**, against **21.6 %** shed by adaptive. Its
  goodput (515) is 92 % of the measured knee capacity.
- **Timeouts and errors:** none in any controller run.
- **The cost:** adaptive rejects 19–26 % of requests on the stressed traces.

**Adaptive controller failure cases (verified):**
1. **bursty p95 = 107.9 ms > SLA** (the simulator predicted 80.1 ms).
   - Replaying the controller's EWMA from the per-request timings gives a mean slowdown of **0.87**: the controller
     believes the host is 13 % *faster* than the profile.
   - This happens because small batches really are faster in the server (0.80–0.90×) while full b=24 batches are
     1.12× slower. A single scalar cannot represent a slowdown that depends on batch size, so during bursts (full
     batches) the controller under-predicts latency and admits too much.
   - The replay applies the controller's exact formula to the measured inputs; the live final value was not captured
     because of a bug in the admin route, now fixed.
2. **Degraded-host over-rejection reproduced on the real server.** In the slowed middle third the controller rejected
   **56.7 %** of requests, while the floor at in-server capacity ÷ 1.6 is **29.9 %**. Its replayed slowdown there
   averaged 1.41.
3. **steady_110 p95 = 99.2 ms:** inside the SLA, but with almost no margin (78.6 ms in simulation).

**The Phase 4 over-rejection fix: tested and not adopted.**
- The candidate was `own_batch="exact"`: charge a request's own batch as E[S(min(knee, position+1))] instead of a full
  knee batch.
- It was judged on 11 unseen simulated traces (new seeds, slowdown factors, windows and loads), using a rule fixed in
  the code before running: adopt only if p95 ≤ SLA on every trace **and** mean violations are lower.
- Result: mean violations fell (21.2 % → 17.0 %), and on slowed hosts it helped a lot (slow1.4 at 70 % load: 17.1 % →
  5.6 %).
- But it broke the SLA in pure overload: p95 103.9 ms at 120 % load, 107.8 ms at 140 % and 103.5 ms on bursty_90, with
  violations up from 19.3 % to 24.8 % at 120 %. The reason is that under overload later arrivals fill the "own" batch,
  so the exact formula underestimates.
- **Not adopted;** the spec formula stays the default (`controller_fix_unseen.json`).
- Next step (Phase 7 future work): a per-batch-size slowdown, which would address both failure cases 1 and 2.

### Run counts
| Dataset | Runs | Valid | Invalid | Status |
|---|---|---|---|---|
| Load sweep, pinned (primary) | 30 | 30 | 0 | used |
| Load sweep, unpinned | 30 | 25 | 5 (send lag 12.9–31.6 ms) | used as the hybrid-CPU evidence; 16 of 20 Poisson runs valid for MAPE |
| Controller, real | 24 | 21 | 3 (send lag 15.5–16.8 ms) | used; invalid runs flagged |
| Sweep 1 | 30 | 24 by the gates | 6 | superseded (backlog carry-over), kept in `data/measured/superseded/` |

### Reduced experiments
- Two fixed policies in the sweep, not the full grid.
- Two repeats for Poisson; one repeat for bursty, variable-length and closed-loop runs. Controller runs have one
  repeat each.
- 15 s sweep runs and 20 s controller traces.
- No real `adaptive_exact` runs, because it was not adopted.
- Client and server on the same host. This is mitigated by pinning; the load generator used 10–29 % of one core.

### Files
- Measured: `data/measured/` holds:
  - `load_sweep.csv` (+ meta) and `load_sweep_unpinned.csv` (+ meta);
  - `model_validation.csv` / `_summary.json` and their `_unpinned` versions;
  - `service_inserver_vs_offline*.csv`;
  - `controller_eval_real.csv`;
  - `core_type_check.json`.
- Raw data: `data/measured/raw/` (per request and per batch, rounded to 1 µs, 26 MB in total with `superseded/`).
- Simulated: `data/simulated/controller_fix_unseen.csv` and `.json`.

**Host after Phase 5:** C: 8.3 GB free, D: 154.3 GB free, 5.2 GB RAM available. No experiment server is still running.
65 tests pass and Ruff reports no issues.

## Phase 6 — Infrastructure cost modelling and optimisation (SIMULATED capacity, ESTIMATED cost)

Hypothetical scenario: 20,000 req/s served entirely within the SLA. Capacity is SIMULATED on MEASURED laptop data;
every cost is an ESTIMATE. Laptop measurements do not establish the throughput of any cloud instance.
Run: `python -m experiments.cost_model` (239 s), then `python -m experiments.figures --only cost`.

### Capacity method (`inferopt/cost/capacity.py`, `experiments/cost_model.py`)
- Service model: the offline profile with each batch size scaled by the MEASURED in-server/offline ratio (Phase 5).
  Sizes 32/48/64 never ran in the server and reuse the b=24 ratio (1.118); this is extrapolated.
- Per configuration and SLA, capacity is the largest λ (bisection, 12 steps, 10k requests) that meets all of:
  - guard × simulated p95 + HTTP allowance ≤ SLA;
  - λ / μ_B ≤ 0.85, with μ_B the in-server throughput;
  - no rejections, and throughput ≥ 95 % of λ;
  - no latency trend (last-quarter mean ≤ 1.5 × second-quarter mean).

  Each answer is then re-run with a fresh seed on 20k requests ("verified").
- HTTP allowance is 3.0 ms, the median MEASURED HTTP-overhead p95.
- Guard is MEASURED p95 ÷ simulated p95 on the 8 valid, non-collapsed Phase 5 runs above 70 % *in-server*
  load. Ratios: 0.69–1.58. Bands: optimistic 1.0 (uncorrected), central 1.11 (median), **conservative 1.58
  (max, the default)**.
  - First draft selected runs by Phase 5's "load" label. That label is relative to the offline 623.6 req/s, so it
    missed the b24 runs at 77–78 % of in-server capacity, where the simulator was 1.5× too optimistic.
- Neither 623.6 req/s (offline) nor 557.7 req/s (in-server maximum) is used as SLA-safe capacity. The b24 SLA-safe
  capacity is 437.5 (SLA 50), 472.6 (SLA 100) and 474.0 (SLA 200) req/s.
- The 0.85 utilisation cap, not the SLA, binds for almost every configuration at SLA 100 and 200. Hence those two SLAs
  give near-identical results.
- **Uncertainty:** every SLA-safe capacity sits at 65–85 % load, exactly the regime where the simulator's p95 error
  was 28–43 % in Phase 5. The guard is built from only 8 runs of 2 policies, and the cross-check below uses the same
  runs, so it is in-sample.
- Max batch above 24 never matters at SLA-safe loads: b32 and b64 form the same batches as b24.

### Cross-check against MEASURED Phase 5 runs (`cost_summary.json` → `cross_check`)
| policy | SLA | measured pass (highest) | measured fail (lowest) | estimate (conservative) | verdict |
|---|---|---|---|---|---|
| b24/0 | 50 | 437.6 | 429.0 | 437.5 | measured boundary is non-monotone (pass 437.6, fail 429.0); estimate sits inside that noise |
| b24/0 | 100 | 437.6 | 518.3 | 472.6 | consistent |
| b24/0 | 200 | 530.0 | 592.0 | 474.0 | consistent, 11 % conservative |
| b8/5 | 50 | 455.0 | 461.6 | 425.6 | consistent, 6 % conservative |
| b8/5 | 100, 200 | 509.3 | none | 461.6 | consistent (util cap), 9 % conservative |

### Pricing (`configs/pricing.json`; raw responses and sha256 in `data/estimated/pricing_raw/`), retrieved 2026-12-19
| key | provider / type | region | vCPU / RAM | $/h Linux on-demand | source |
|---|---|---|---|---|---|
| aws_c7i_4xlarge (default) | AWS c7i.4xlarge | us-east-1 | 16 / 32 GiB | 0.714 | AWS public price file behind aws.amazon.com/ec2/pricing/on-demand (published 2026-12-19) |
| aws_c7i_2xlarge | AWS c7i.2xlarge | us-east-1 | 8 / 16 GiB | 0.357 | same |
| azure_f16s_v2 | Azure Standard_F16s_v2 | eastus | 16 / 32 GiB | 0.677 | Azure Retail Prices API (prices.azure.com) |
| azure_f8s_v2 | Azure Standard_F8s_v2 | eastus | 8 / 16 GiB | 0.338 | same |

Billing assumptions:
- 730 h/month and 8,760 h/year, 24×7, no autoscaling.
- Excludes reserved, savings-plan and spot pricing, storage, egress, load balancers, support and tax.
- Azure vCPU/RAM come from Microsoft Learn (not re-fetched).

Replica footprint, MEASURED: pinned to 8 logical CPUs (4 P-cores × 2), about 4 cores busy, RSS ≤ 625 MB. So one
replica = 8 vCPU, and 2 replicas per c7i.4xlarge.

Contention between co-hosted replicas was not measured. The default `contention_derate` of 0.10 is an
**assumption**, with sensitivity at 0, 0.10 and 0.25.

### Results at 20,000 req/s (AWS c7i.4xlarge, 2 replicas/host, 10 % assumed contention, conservative band)

> **Corrected in Phase 7.** The table below predates a fix in the planner: the contention derate reduced capacity
> but not latency. With the exact scaling p95_s(λ) = s·p95(s·λ), p95 values rise, and SLA-50 sizes change: cost pick
> b16 / 0 needs 27 hosts ($14,072.94); original b32 / 10 ms needs 34 hosts; saving at SLA 50 is 20.6 %, not 16.1 %.
> SLA 100 and 200 host counts and the 35.1 % saving are unchanged. Current numbers: Phase 7 entry and
> `data/estimated/`.
| SLA | pick | config | replicas | hosts | $/month | $/year | est. p95 ms |
|---|---|---|---|---|---|---|---|
| 50 | cost | b16 / 0 | 51 | 26 | 13,551.72 | 162,620.64 | 37.6 |
| 50 | balanced | b4 / 0 | 54 | 27 | 14,072.94 | 168,875.28 | 33.2 |
| 50 | latency | b2 / 0 | 60 | 30 | 15,636.60 | 187,639.20 | 30.8 |
| 100 | cost | b24 / 0 (13-way tie at 24 hosts) | 48 | 24 | 12,509.28 | 150,111.36 | 44.6 |
| 100 | balanced = latency | b2 / 0 | 60 | 30 | 15,636.60 | 187,639.20 | 30.8 |
| 200 | cost | b32 / 2 (13-way tie at 24 hosts) | 47 | 24 | 12,509.28 | 150,111.36 | 45.3 |
| 200 | balanced = latency | b2 / 0 | 60 | 30 | 15,636.60 | 187,639.20 | 30.8 |

Baselines at SLA 100:
- no batching (b1): 74 replicas, 37 hosts, $19,285.14/month;
- original b32 / 10 ms: 48 replicas, 24 hosts, $12,509.28/month (p95 60.4 ms).

Estimated savings (same price, same rules; not guaranteed):
- **Batching vs no batching: 35.1 % ($6,775.86/month)** at SLA 100 and 200; 29.7 % at SLA 50.
- **vs the original b32 / 10 ms: 0 % at SLA 100 and 200** (same 24 hosts), and 16.1 % at SLA 50. There, the
  10 ms wait costs capacity: 365 vs 437 req/s per replica.
- The 13 cost-tied configurations differ by at most a few ms of p95, so the tie-break picks within simulation noise.

Scoring:
- cost = lowest $/month, ties broken by lower p95;
- latency = lowest p95, ties broken by lower cost;
- balanced = the Pareto point that minimises log(cost / min cost) + log(p95 / min p95). Both metrics are normalised by
  their best feasible value, with no weights or penalty constants.
- p95 is the guarded estimate at the actual per-replica operating load.
- Only capacities that passed the fresh-seed re-check are eligible. **This rule was added after the first full run**
  showed the SLA-50 cost pick (b8 / 0) failing its re-check; failing configurations stay listed with
  `verified_fresh_seed = False`.

### Sensitivity (`data/estimated/cost_sensitivity.csv`; SLA 100, conservative band)
- **Demand:** replicas grow almost linearly, e.g. b24 / 0 needs 3 / 24 / 48 / 118 / 236 replicas at
  1k / 10k / 20k / 50k / 100k req/s.
- **Price:** cost scales linearly; ±25 % gives $9,382 – $15,637. Azure F16s v2: $11,861. Rankings do not change.
- **Density** (b24 / 0):

  | layout | $/month |
  |---|---|
  | 1 replica/host on c7i.2xlarge (no contention) | 11,206 |
  | 2/host, 0 % contention | 11,467 |
  | 2/host, 10 % contention (default) | 12,509 |
  | 2/host, 25 % contention | 15,115 |

  With per-vCPU linear pricing, packing 2 replicas per host saves nothing and only adds contention risk.
- **Service-time slowdown:** cheapest cost at 1.0 / 1.1 / 1.25 / 1.5 / 2.0× slowdown is $12.5k / $13.6k / $15.6k /
  $18.8k / $26.6k. At 2× the cheapest configuration becomes b8 / 0. Cloud CPUs differ from a 4.5 GHz laptop P-core,
  so this is the largest unknown.
- **Utilisation cap:** cheapest cost at 0.70 / 0.85 / 0.95 is $15,115 / $12,509 / $11,467.

### API
- **`/cost`** (was HTTP 501). Input:
  - demand, SLA (50, 100 or 200);
  - optional (max_batch, max_wait_ms);
  - instance, replicas_per_host, contention_derate, hourly price override, capacity band.

  Output:
  - the selected configuration's sizing, or the three recommendations;
  - baselines, savings, the pricing source, assumptions and limitations.

  422 cases:
  - an SLA or configuration that wasn't precomputed;
  - a half-specified configuration or an unknown instance;
  - more replicas than the host's vCPUs allow;
  - an out-of-range derate or price.

  A configuration that cannot meet the SLA returns `feasible: false` with the cheapest feasible alternative.
- **`/recommend`** now includes a `cost` block (the three picks) from the same planner (`inferopt/cost/planner.py`),
  so the API and the published tables cannot diverge.

### Figures
`docs/figures/cost_pareto_cpu.png` (Pareto frontier per SLA) and `docs/figures/cost_overview_cpu.png` (monthly cost
comparison, replicas vs demand, savings vs baselines, slowdown sensitivity).

### Verification
- 74 tests pass, 9 of them new in `tests/test_phase6.py`. They cover:
  - unit conversions and half-up cent rounding;
  - ceil robustness to float noise;
  - sizing checked by hand, and infeasible and invalid inputs;
  - the Pareto, tie and balanced rules;
  - exactness of the scaled service model and the ratio extrapolation;
  - that the pricing file carries sources;
  - planner infeasible handling;
  - `/cost` against the planner, and 11 validation cases.
- The old test asserting `/cost` returns 501 was updated.
- Ruff is clean.

### Files
- New:
  - `configs/pricing.json`;
  - `inferopt/cost/{model,planner}.py`;
  - `experiments/cost_model.py`;
  - `artifacts/cost_tables.json`;
  - `data/simulated/cost_capacity.csv` and `cost_calibration_runs.csv`;
  - `data/estimated/cost_sizing.csv`, `cost_sensitivity.csv`, `cost_summary.json` and `pricing_raw/`.
- Modified:
  - `inferopt/cost/capacity.py` (Phase 4 defaults unchanged; `artifacts/capacity_tables.json` untouched);
  - `inferopt/api/routes.py`, `inferopt/serving/app.py`, `experiments/figures.py`, `tests/test_serving.py`.

### Limitations
- Laptop CPU, not cloud hardware: see the slowdown sensitivity.
- In-sample guard from 8 runs.
- Extrapolated in-server times for b > 24.
- Contention is assumed, not measured.
- Fixed 64-token requests only; mixed lengths roughly doubled batch cost in Phase 5.
- On-demand list prices only.
- Unverified-capacity exclusion rule added after seeing results.
- No reserved or spot pricing, and no autoscaling (cost assumes peak provisioning 24×7).

## Phase 7 — Final engineering, reproducibility, documentation and publication preparation

Status key: **verified** = executed and checked here; **unverified** = written and statically validated, not executed;
**deferred** = intentionally left for later.

### Audit findings and fixes
- **Cost planner: contention was inconsistent (fixed, verified).** `contention_derate = 0.10` means a co-hosted
  replica keeps 90 % of its throughput, i.e. service times × 1/0.9 = 1.111. It is not "10 % slower". The planner
  reduced capacity but read p95 off the uncontended curve. It now uses the exact time-scaling identity
  p95_s(λ) = s·p95(s·λ) and adds replicas until the contended p95 meets the SLA. A loop guard that compared the
  replica count with 10× itself was also fixed.
  - Corrected results (conservative band, AWS c7i.4xlarge, 2/host, 20,000 req/s):

    | SLA | pick | config | replicas | hosts | $/month | est. p95 (contended) |
    |---|---|---|---|---|---|---|
    | 50 | cost = balanced | b16 / 0 | 53 | 27 | 14,072.94 | 48.2 ms |
    | 50 | latency | b2 / 0 | 60 | 30 | 15,636.60 | 45.8 ms |
    | 100 | cost (13-way tie) | b24 / 0 | 48 | 24 | 12,509.28 | 69.7 ms |
    | 100 | balanced = latency | b2 / 0 | 60 | 30 | 15,636.60 | 45.8 ms |
    | 200 | cost (13-way tie) | b32 / 0 | 47 | 24 | 12,509.28 | 76.8 ms |

  - Baselines:

    | SLA | No batching | Original b32 / 10 ms |
    |---|---|---|
    | 100 | 37 hosts, $19,285.14 | 24 hosts, $12,509.28 (p95 93.8 ms) |
    | 50 | 38 hosts, $19,806.36 | 34 hosts, $17,721.48 (was 31 before the fix) |

  - Savings: 35.1 % vs no batching at SLA 100 and 200; 28.9 % at SLA 50. Against b32 / 10 ms: 0 % at SLA 100 and
    200, and **20.6 % at SLA 50 (was 16.1 %)**.
  - Sensitivity (b24 / 0, SLA 100):

    | layout | $/month |
    |---|---|
    | 1 replica/host on c7i.2xlarge | 11,206 |
    | 2/host, derate 0 | 11,467 |
    | 2/host, derate 0.10 | 12,509 |
    | 2/host, derate 0.25 | 15,115 |

    Cheapest under 2× slowdown: $26,582. Utilisation cap 0.70 / 0.85 / 0.95: $15,115 / $12,509 / $11,467.
    Azure F16s v2: $11,861.
- **Metrics gaps (fixed, verified by tests).** Added `inferopt_requests_within_sla_total` (goodput),
  `inferopt_requests_late_total`, `inferopt_sla_ms` (from `INFEROPT_SLA_MS`, or the adaptive controller's own SLA) and
  `inferopt_process_cpu_percent`.
- **`requirements-torch.txt`** had mis-encoded characters in a comment; rewritten in ASCII.
- **Nondeterministic artifact:** `cost_summary.json` stored the script's wall-clock runtime. Removed (see
  reproducibility).
- **Reviewed, no change needed:**
  - *Leakage:* features are pre-run only; held-out splits exist.
  - *Evaluation:* the selection rule was pre-registered.
  - *Benchmark fairness:* identical seeded traces; pinning.
  - *Rejection and timeout accounting:* rejected, error and timeout requests count as violations; percentiles
    cover served requests only.
  - *Error handling:* per-batch isolation; 503 on overload or shutdown; 422 validation.
  - *Unused dependencies:* none; mlflow is imported lazily and optional.

### Reproducibility (verified)
- `experiments/run_all.py`:
  - plan / `--dry-run`, `--only`, `--keep-going`;
  - resource checks: RAM ≥ 2 GB, disk ≥ 1 GB, torch present for `--measure`;
  - missing-input detection and per-stage logs;
  - SHA-256 comparison of every output;
  - measured stages run only with `--measure`, and existing measured artifacts are replaced only with
    `--overwrite-measured`, after a timestamped backup. Both refusals were tested.
- Full non-measured run inside the publication copy (`D:\inferopt_publish_check`), 9 stages, about 6 minutes:
  - **20 of 21 hashed outputs byte-identical** (model validation, scenarios, ML model and comparison, capacity
    tables, controller simulations, cost tables, sizing and sensitivity, dashboard JSON);
  - **all 9 regenerated figures byte-identical**.
- The one difference, `cost_summary.json`, was only its `runtime_s` field (240.6 s vs 298.9 s). Every capacity, cost
  and recommendation was identical. The field was removed from the saved summary (the console still prints it) and
  the cost stage was re-run: all 5 of its outputs, including `cost_summary.json`, came out byte-identical. **All 21
  hashed outputs now reproduce exactly.**
- Measured artifacts are reused, not re-measured. They depend on hardware and are not expected to reproduce
  bit-for-bit on another machine.

### Packaging, monitoring, CI
- **Dockerfile** (unverified locally; CI builds it):
  - multi-stage: a venv in the builder, copied to `python:3.13-slim`;
  - CPU-only torch via `WITH_TORCH` (default true);
  - non-root uid 10001, `HEALTHCHECK` on `/health`;
  - requirements layer before code;
  - an allowlist `.dockerignore` (package plus 7 runtime artifacts only).
- **docker-compose.yml** (unverified): the server, Prometheus v2.53.0 and Grafana 11.1.0, all on 127.0.0.1.
  - Grafana's admin password is required from `.env` (`${GRAFANA_ADMIN_PASSWORD:?}`); sign-up and anonymous access
    are off.
  - The dashboard is generated by `monitoring/grafana/build_dashboard.py` and provisioned read-only. Its 16 panels:
    throughput, goodput, p50/p95/p99 against the SLA, violation rate, outcomes, queue depth, batch size, queue wait
    and exec p95, rejection rate, controller state, breach probability, CPU, RSS, drift PSI.
  - **No screenshot:** the stack has not been run.
- **CI** `.github/workflows/ci.yml` (statically validated; **not yet executed on GitHub**):
  - `lint-test`: ruff check, format check, YAML/JSON validation, pytest without torch;
  - `docker`: buildx build with GHA cache, run with the torch backend, wait for `healthy`; then `/health`, 25
    concurrent `/infer` (asserted through the `ok` counter ≥ 25), `/predict`, `/cost` and metric checks.
- Local Docker was deliberately not started (C: had 7.2 GB free); Docker verification is left to CI, at the user's
  request.

### Documentation
- `README.md`: recruiter-first opening, results table, architecture (Mermaid), lifecycle, API, install, Docker, tests,
  reproducibility, limitations.
- `docs/TECHNICAL.md`: formulas and assumptions.
- `docs/INTERVIEW_GUIDE.md`:
  - concepts, architecture, file map, formulas;
  - controller dry runs (corrected: the admission limit is unchanged at s = 1.12; above s = 1.30 the controller
    admits only into an empty queue);
  - technology choices, bug stories, 40 Q&A, 10 exercises, a 7-day plan, pitches, 3 resume bullets.
- `experiments/verify_claims.py` recomputes 20 README claims from artifacts. All match.

### Security
- **Working tree:** no credentials found by pattern scan, in either the project or the publication copy.
- **Git history:** contains a hardcoded MySQL password in old commits of `day35.py` and `day36.py` (value not
  displayed). **The public repository must be created from the clean copy, without this history.**
- **Dependency audit:** `pip-audit` 2.10.1 in an isolated venv (`D:\venvs\audit`) on the 107 installed packages.
  - **No findings in any runtime dependency** (the Docker image contents).
  - 37 findings in 4 non-runtime packages: aiohttp 3.14.2 (19; dev load-generator client; fixed 3.14.4), mlflow
    3.14.0 (7; optional, server features unused; fixed 3.18.0), cryptography 48.0.1 (6; transitive via mlflow;
    fixed 49.0.0), setuptools 78.1.0 (5; venv tooling, not pinned or shipped).
  - Remediated before publication: see "Pre-publication dependency remediation" below.
- `.gitignore` adds `.runs/`, `*.log`, `.env.*` (keeping `.env.example`), coverage and `.claude/`.

### Publication copy (`experiments/publication_copy.py`, allowlist)
- Excludes: `legacy/`, `.git`, venvs, caches, IDE settings, `.env`, `mlflow.db`, logs, `UPGRADE_PLAN.md`,
  `data/measured/superseded/`.
- No LICENSE (the user's decision).
- Standalone: imports its own package; tests, claims and lint pass in the copy.

### Remaining / deferred
- First GitHub Actions run (lint, tests, Docker build and smoke test): pending publication.
- Running the Compose stack and capturing a Grafana screenshot: deferred.
- The original project folder still holds the pre-review copies of four files changed during the final review
  (left unmodified at the user's request); the publication copy is authoritative:
  - `experiments/cost_model.py` (runtime field);
  - `docs/PROGRESS.md` (this entry and the Phase 6 correction note);
  - `README.md` (Docker status note) and `data/estimated/cost_summary.json` (runtime field removed).
  - `experiments/verify_claims.py` (forces UTF-8 output; it crashed on a Windows cp1252 pipe).

  The final review of `docs/TECHNICAL.md` and `docs/INTERVIEW_GUIDE.md` found no stale numbers; both are unchanged.

### Pre-publication dependency remediation (publication copy only; original project untouched)
- **Findings verified** by auditing the pinned files themselves (`pip-audit -r requirements-dev.txt`): 27 unique
  vulnerabilities in 3 packages (aiohttp 3.14.2: 18; mlflow 3.14.0: 6; cryptography 48.0.1 via mlflow: 3).
  - The earlier "37" counted duplicate IDs and the venv's setuptools.
- **Upgrades, all within the same major version:**
  - `aiohttp` 3.14.2 → 3.14.5 (patch);
  - `mlflow` 3.14.0 → 3.18.2 (minor), which resolves `cryptography` 50.0.2 (patched; no own pin needed).
- **New finding while rebuilding:** the PyTorch CPU index installs `setuptools` 78.1.0 (vulnerable) as a torch
  dependency, so it would also have shipped in the Docker image.
  - Fixed by pinning `setuptools==84.2.1` in `requirements.txt`. torch needs ≥ 77.0.3; it installs from PyPI before
    torch, in Docker and CI.
  - The build-system floor in `pyproject.toml` was raised from `setuptools>=69` to `>=84.1`.
- **Re-audit:** fresh isolated venv `D:\venvs\inferopt_pub` (Python 3.13, dev + CPU torch, pip cache and temp on
  D:). `pip-audit` over all installed packages: **no known vulnerabilities**; `pip check`: no broken requirements.
- **Verification in that venv:**
  - 76 tests passed, none skipped (the torch tests ran);
  - Ruff lint and format clean; README claims 20/20;
  - full `run_all`: 21/21 hashed outputs byte-identical, and 9/9 figures identical to the original project's.
- **`.gitignore`:** all 129 publication files are trackable (0 ignored, checked with Git-compatible `pathspec`
  matching, no repository created). `.env`, venvs, `mlflow.db`, caches, logs, IDE and run folders remain ignored.
- **Unresolved:** none from pip-audit. The Docker base image (`python:3.13-slim`) OS packages are not covered by
  pip-audit; an image scan (e.g. Trivy in CI) is a possible follow-up.
