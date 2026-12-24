# InferOpt — interview guide

For a student preparing for SDE, backend, ML-engineering or ML-infrastructure interviews. Read sections 1–3 first,
then practise the pitches in section 11 aloud. Every number here is in a project artifact. Run
`python -m experiments.verify_claims` to check the README's numbers yourself.

---

## 1. The concepts, from beginner to advanced

**Inference serving.** Training makes a model; *serving* runs it for users. A server receives requests, runs the
model, and returns answers. The two numbers that matter are **throughput** (requests per second, req/s) and
**latency** (how long one request takes).

**Percentiles (p50, p95, p99).** Sort all latencies. p95 is the value that 95 % of requests beat. Averages hide the
slow tail that users notice, so SLAs are written on p95 or p99.

**SLA (service-level agreement).** A promise such as "p95 ≤ 100 ms". A request slower than the SLA is a violation.

**Goodput vs throughput.** Throughput counts every answer. Goodput counts only answers that arrived *within the SLA*.
A collapsing server can show high throughput and near-zero goodput: at 110 % load, the fixed batching policies here
served about 500 req/s, but only 5–13 req/s of those were on time.

**Batching.** One forward pass over 24 requests takes 38.5 ms on this CPU, against 3.2 ms for one request. Per
request that is 1.6 ms instead of 3.2 ms, because matrix maths uses the hardware better on bigger inputs. The cost
is waiting: request #1 waits for #2…#24.

**Dynamic batching.** The server does not wait forever. It sends a batch when it is full (`max_batch`) *or* when the
oldest request has waited `max_wait` ms, whichever comes first.

**Queueing theory.** Arrivals at rate λ, service rate μ, utilisation ρ = λ/μ. As ρ → 1, waiting time explodes
(it is proportional to 1/(1 − ρ)). This is why the cost model never plans above ρ = 0.85.

**M/G/1 and Pollaczek–Khinchine.** M = Poisson (random) arrivals, G = general service-time distribution, 1 =
server. P-K gives the mean wait from the mean *and variance* of the service time. Variable service times make the
queue worse even at the same mean.

**Discrete-event simulation.** Instead of a formula, play out events (arrival, batch start, batch end) one by one with
service times sampled from measurements. It is slower than a formula, but works where formulas' assumptions break.

**Admission control / load shedding.** When the server cannot meet the SLA for a new request, it says "busy" (HTTP
503) at once. Rejecting a few requests keeps everyone else fast. Accepting everything makes everyone late.

**Coordinated omission.** A naive load generator that waits for each reply before sending the next *slows down when
the server slows down*, so it never measures the worst latency. The fix is to send on a fixed schedule (open loop)
and measure from the *scheduled* send time.

**Roofline model.** A program is limited either by compute (FLOP/s) or by memory bandwidth (bytes/s). Arithmetic
intensity (FLOPs per byte) decides which. Here every batch size ≥ 2 is compute-bound.

**Calibration and guard factors.** A model of the system is only as good as its measured error. The simulator was
optimistic near saturation by up to 1.58× on the measured runs, so capacity planning multiplies the simulated p95 by
that factor.

---

## 2. Architecture walkthrough

```
client -> FastAPI /infer -> admission controller -> bounded asyncio queue -> batch worker -> PyTorch model
                ^                     ^                                              |
                |                     +---- measured exec time (EWMA slowdown) ------+
                +-- 503 when predicted latency > SLA
/metrics -> Prometheus -> Grafana        /predict /recommend /cost -> planning (simulated + estimated)
```

1. `POST /infer` creates a future and asks the policy whether to admit the request.
2. The **controller** predicts latency from queue depth d:
   `slowdown × (⌈(d+1)/24⌉ + 1) × E[S(24)]`. If the prediction is above the SLA, it returns 503.
3. The **batch worker** (one asyncio task) waits for the first request, then collects up to `max_batch` requests or
   until `max_wait`. It runs the batch in a thread (so the event loop stays responsive) and resolves each future.
4. **Metrics:** latency, queue wait, batch size, outcome, goodput, CPU and memory. Prometheus scrapes them; Grafana
   shows them.
5. **Planning endpoints** use precomputed artifacts:
   - `/predict`: ML breach probability (advisory);
   - `/recommend`: best policy for an SLA, plus cost picks;
   - `/cost`: sizing and cost.

---

## 3. File-by-file

| File | What it does |
|---|---|
| `inferopt/config.py` | Paths, seed (42), model size, host-gate thresholds, SLA choices |
| `inferopt/profiling/model.py` | The TransformerEncoder (4 layers, d=256) |
| `inferopt/profiling/benchmark.py` | Timed benchmark per batch size, with warm-up, host gates and roofline |
| `inferopt/backends/` | `TorchBackend` (real model) and `FakeBackend` (deterministic, for tests and CI) |
| `inferopt/physics/service.py` | `ServiceTimeModel`: 201 quantiles per batch size; mean, variance, sampling |
| `inferopt/physics/queueing.py` | Batch M/G/1 fixed point + Pollaczek–Khinchine |
| `inferopt/physics/roofline.py` | Arithmetic intensity, ridge point, attainable GFLOP/s |
| `inferopt/simulation/simulator.py` | Discrete-event simulator, `simulate`, `simulate_policy` |
| `inferopt/simulation/scenarios.py` | 800 random configurations → simulated labels for ML |
| `inferopt/ml/features.py`, `train.py`, `drift.py` | Leak-free features, model comparison and selection, PSI drift |
| `inferopt/serving/batcher.py` | `DynamicBatcher`: queue, worker, futures, failure isolation |
| `inferopt/serving/policies.py` | `FixedPolicy`, `AdaptiveBatchController` |
| `inferopt/serving/app.py` | FastAPI app: `/infer`, `/health`, `/stats`, `/metrics`; loads artifacts |
| `inferopt/serving/metrics.py` | Prometheus metrics on a per-app registry |
| `inferopt/api/routes.py` | `/predict`, `/recommend`, `/cost`, `/drift`, `/report` |
| `inferopt/cost/capacity.py` | SLA-safe capacity by bisection with stability checks |
| `inferopt/cost/model.py`, `planner.py` | Sizing arithmetic, rounding, Pareto, recommendations; table-backed planner |
| `experiments/loadgen.py` | Open- and closed-loop aiohttp load generator, validity gates |
| `experiments/server.py` | Starts and stops an instrumented server process (pinning, admin endpoints) |
| `experiments/load_sweep.py`, `model_validation.py`, `controller_eval.py` | Phase 5 studies |
| `experiments/cost_model.py` | Phase 6 capacity, cost, cross-check and sensitivity |
| `experiments/run_all.py` | Reproduction pipeline with overwrite protection and checksums |
| `experiments/verify_claims.py` | Checks README numbers against artifacts |
| `monitoring/` | Prometheus config, Grafana provisioning, dashboard generator |

---

## 4. Formulas and assumptions

| Formula | Meaning | Assumption / caveat |
|---|---|---|
| μ(b) = b / E[S(b)] | Back-to-back capacity at batch b | Server always busy with full batches |
| ρ = λ / μ | Utilisation | Stable only if ρ < 1 |
| W_q = (λ/k)·E[S(k)²] / (2(1 − ρ)) | P-K mean batch wait | Poisson arrivals; fails in the self-regulating regime |
| L(d) = s·(⌈(d+1)/24⌉+1)·E[S(24)] | Controller latency prediction | One scalar slowdown s for all batch sizes (the root of its failures) |
| s ← (1−α)s + α·(exec/profiled), α = 0.05 | EWMA slowdown | Slow to react by design |
| C = max λ with g·p95_sim(λ) + 3 ms ≤ SLA and λ ≤ 0.85 μ | SLA-safe capacity | g = 1.58 from 8 measured runs (in-sample) |
| R = ⌈D / (C·(1−d))⌉, H = ⌈R/k⌉ | Replicas and hosts | d = 0.10 assumed; k = 2 replicas per 16-vCPU host |
| cost = H · price · 730 h | Monthly cost | On-demand list price, 24×7 |
| p95_s(λ) = s·p95(s·λ) | Effect of uniform slowdown s | Exact for a time-scaled queue |
| PSI = Σ (a−e)·ln(a/e) | Drift between input distributions | > 0.2 usually treated as drift |

---

## 5. Controller dry runs (measured numbers)

E[S(24)] = 38.5 ms offline. SLA = 100 ms. Slowdown s = 1.0.

- **d = 0 (empty queue):** always admitted (empty-queue rule). Predicted (⌈1/24⌉+1)·38.5 = 77 ms.
- **d = 23:** ⌈24/24⌉ = 1 → 2 × 38.5 = 77 ms ≤ 100. **Admit.**
- **d = 24:** ⌈25/24⌉ = 2 → 3 × 38.5 = 115.5 ms > 100. **Reject (503).** So with s = 1 the controller holds at most
  24 waiting requests.
- **Host slowed (s = 1.12, the measured in-server ratio at b = 24):** d = 23 gives 2 × 1.12 × 38.5 = 86 ms, admit;
  d = 24 gives 3 × 43.1 = 129 ms, reject. The limit is unchanged. Once s > 100 / 77 = 1.30, every d ≥ 1 predicts
  more than 100 ms, so the controller admits only into an empty queue. That is the mechanism behind the over-rejection
  on a slowed host.
- **Why bursty traffic broke it (measured p95 107.9 ms):** during quiet periods small batches run *faster* in the
  server than profiled (0.80–0.87×), so s drifted to about 0.87 (replayed mean). A burst then fills full batches,
  which are *slower* than profiled (1.12×). The controller admitted requests as if the host were fast, and p95
  overshot.
- **Why it over-rejected on a slowed host:** after an injected 1.6× slowdown it rejected 56.7 % of requests, while
  only 29.9 % was the unavoidable minimum. The prediction assumes every batch ahead is full, which is pessimistic
  when batches are not full.

---

## 6. Why each technology

| Choice | Why | Alternative and trade-off |
|---|---|---|
| FastAPI + Uvicorn | Async, typed validation (pydantic), automatic OpenAPI docs | Flask (sync; batching needs threads); gRPC (faster, less approachable) |
| asyncio queue + thread for the model | One event loop handles thousands of waiting requests; torch releases the GIL in kernels | Multiprocessing (no GIL limit, but costly IPC for tensors) |
| PyTorch CPU-only | The project measures CPU serving; a CUDA build adds about 2 GB | ONNX Runtime (often faster on CPU; future work) |
| Custom simulator | Needs exact batching rules and empirical service times | SimPy (general, but slower and adds a dependency) |
| scikit-learn logistic regression | Small tabular data; calibrated probabilities; extrapolates with physics features | Gradient-boosted trees (equal AP, but failed to extrapolate without physics features) |
| Prometheus + Grafana | Industry-standard pull metrics and dashboards | OpenTelemetry (more general, more setup) |
| Docker multi-stage, non-root | Small, safe, reproducible image | Plain pip install (works on my machine only) |
| GitHub Actions | Free CI next to the code | Jenkins / GitLab CI |

---

## 7. Important bugs and fixes (good interview stories)

1. **The legacy project leaked its target.** It predicted "p95 > SLA" using the measured p95 as a feature. Rebuilt
   with pre-run features only.
2. **Benchmark timed random-number generation.** Inputs are now built before the clock starts.
3. **Backlog carry-over between load runs.** Starlette does not cancel a handler when the client disconnects, so
   abandoned requests stayed queued and slowed the next run. Fixed with a drain guard; the contaminated sweep is
   kept as superseded.
4. **Throughput counted late completions.** Redefined as completions inside the measurement window.
5. **Hybrid CPU non-stationarity.** Windows moved the server between P-cores and E-cores (the same batch takes
   37.1 ms vs 73.4 ms), so identical runs disagreed. Fixed by pinning the server to P-cores and the load generator to
   E-cores. Afterwards 30 of 30 runs were valid and the repeats agreed.
6. **Measuring the wrong process.** The venv's `python.exe` is a launcher, so CPU readings came from the parent.
   Fixed by sampling the child process.
7. **Calibration by the wrong load label.** "70 % load" was relative to *offline* capacity. Selecting calibration
   runs by in-server load included the runs where the simulator was most wrong.
8. **Contention applied to capacity but not to latency** in the cost planner. Fixed with the exact identity
   p95_s(λ) = s·p95(s·λ). At SLA 50 the original baseline needed 34 hosts, not 31.

---

## 8. Forty interview questions with answers

**Serving and systems**

1. *Why batch requests?* Bigger matrix multiplications use the CPU's vector units and caches better. Per-request
   cost fell from 3.2 ms (b = 1) to 1.6 ms (b = 24).
2. *Why not always use the biggest batch?* Latency grows with batch size, and past b = 32 throughput also falls
   (MEASURED: b = 64 gives 450 req/s against 622 at b = 24).
3. *What does `max_wait` trade off?* Higher batch fill (throughput) against added latency at low load. In the cost
   model, a 10 ms wait cut SLA-50 capacity from 437 to 365 req/s per replica.
4. *Why is the batch worker a single task?* The model saturates the CPU's 4 threads. Two concurrent batches would
   just compete for cores.
5. *Why run the model in a thread?* So the event loop keeps accepting and timing requests while a batch runs.
6. *What happens if a batch fails?* Only that batch's futures get the error (HTTP 500). The worker keeps going.
7. *How is the queue bounded?* `max_queue`, default 2048; beyond it the server returns 503.
8. *Why return 503 instead of queuing?* A request that will be late anyway wastes capacity and delays others.
   Failing fast lets the client retry elsewhere.
9. *What is coordinated omission, and how did you avoid it?* See section 1. The load generator sends open-loop on a
   seeded schedule and records latency from the scheduled time.
10. *How did you know a load-test run was valid?* Gates: send-lag p99 ≤ 10 ms, connection errors ≤ 1 %, available
    RAM ≥ 2 GB, page-file growth ≤ 50 MB. Invalid runs are kept and flagged, never silently dropped.
11. *Why was the real server slower than the offline benchmark?* Full batches took 43.0 ms in the server against
    38.5 ms offline: the HTTP stack shares the CPU. Capacity at b = 24 was 557.7 req/s against 623.6.
12. *What surprised you most?* The hybrid CPU. The same batch took 37.1 ms on P-cores and 73.4 ms on E-cores, which
    made unpinned runs irreproducible.

**Queueing and simulation**

13. *What is utilisation, and why cap it at 0.85?* ρ = λ/μ. Waiting grows like 1/(1−ρ), and the simulator is least
    accurate near 1.
14. *Why did M/G/1 fail?* With dynamic batching, batches grow with load ("self-regulating"). The fixed-point
    approximation then predicts instability at loads the real server handles. It reported "unstable" for 12 of 20
    real runs.
15. *How accurate is your simulator?* p95 MAPE is 9.4 % at ≤ 70 % load and 43 % above it, where it is optimistic.
16. *What did you do about that error?* Measured it, then used it. A guard factor (1.58, the worst measured
    real ÷ simulated ratio) multiplies the simulated p95 in capacity planning.
17. *Why store service times as quantiles?* Mean, variance and sampling then all describe the same distribution, and
    heavy tails are kept.
18. *How did you validate the simulator against itself?* Formula vs simulator on 800 scenarios (P-K check), and the
    simulator vs the real server on 20 runs.

**Controller**

19. *How does the controller decide?* It predicts latency from queue depth and admits if ≤ SLA (section 5).
20. *What is the slowdown estimate?* An EWMA of measured ÷ profiled execution time; it adapts to a slower host.
21. *Where does it work best?* Sustained overload. At 110 % load it served 515 req/s within the SLA, while fixed
    policies served 5–13.
22. *Where does it fail?* Bursty traffic (p95 107.9 ms > 100) and a slowed host (56.7 % rejected vs 29.9 % needed).
23. *Why didn't you fix it?* I tried an "exact own-batch" variant and judged it with an adoption rule written down
    before testing, on 11 unseen traces. It lowered violations but pushed p95 above the SLA in pure overload, so the
    rule said no.
24. *How would you fix it properly?* A slowdown estimate per batch size, because the error is size-dependent
    (0.80–0.87× for small batches, 1.12× for full ones).
25. *How did you avoid tuning on the test set?* Evaluation traces were fixed and seeded. Candidate changes were judged
    only on separate unseen traces with a pre-registered rule.

**ML**

26. *What does the ML model predict?* Whether a configuration (λ, batch, wait, SLA) will breach its SLA.
27. *Where do the labels come from?* The simulator. They are SIMULATED, not measured, and I say so everywhere.
28. *How did you avoid leakage?* Features are known *before* running: configuration plus physics. The legacy version
    used the measured p95 to predict "p95 > SLA".
29. *How did you evaluate?* Repeated stratified 5-fold CV (3×), plus held-out leave-one-batch-out, the highest-load
    25 %, and an unseen SLA.
30. *Did ML beat simple rules?* Slightly. Mean held-out AP was 0.992 against 0.948 for "ρ > 0.85", and the gain is
    fewer false alarms, not better recall. I report that honestly.
31. *Why logistic regression over gradient boosting?* Equal AP (within 0.01) and simpler. Trees without physics
    features failed on unseen high load (recall 0.77), because trees cannot extrapolate.
32. *How do you monitor drift?* PSI of `/predict` inputs against the training distribution, exported to Prometheus.

**Cost and infrastructure**

33. *How many machines for 20,000 req/s at a 100 ms SLA?* ESTIMATED: 48 replicas on 24 AWS c7i.4xlarge, about
    $12,509 a month.
34. *How much does batching save?* 35.1 % against no batching. Against the original b = 32 / 10 ms design: nothing at
    SLA 100 (both need 24 hosts), and 20.6 % at SLA 50.
35. *Why not plan with 623.6 req/s per replica?* That is the offline peak. In-server it is 557.7, and SLA-safe at
    ρ ≤ 0.85 it is about 473.
36. *What does "10 % contention" mean?* An assumed 10 % throughput loss per replica when two share a host, i.e.
    service times × 1.11. It is not measured, so the sensitivity runs 0 % / 10 % / 25 %.
37. *What is the biggest risk in the cost estimate?* Hardware. A cloud vCPU is not a laptop P-core. At 2× slower
    service times the cheapest plan is $26,582 a month.
38. *Why does packing two replicas per host not save money?* Prices are linear in vCPU, so two 8-vCPU hosts cost the
    same as one 16-vCPU host. Packing only adds contention risk.

**Engineering practice**

39. *How is this reproducible?* Seeded simulations; `run_all` regenerates every simulated artifact and reports
    byte-level changes; measured artifacts are protected and backed up before any overwrite; the Docker image and CI
    are pinned.
40. *How did you keep the results honest?* Labels (MEASURED / SIMULATED / ESTIMATED) on every result; invalid runs
    flagged, not dropped; failures documented; and a script that checks the README's numbers against artifacts.

---

## 9. Ten practical coding exercises

1. Write `percentile(xs, p)` with linear interpolation, and test it against `numpy.percentile`.
2. Implement a minimal dynamic batcher with `asyncio.Queue`: collect up to N items or until T ms, then call a batch
   function. Test it with a fake batch function.
3. Simulate an M/M/1 queue with exponential arrivals and service, and compare the mean wait with ρ/(μ − λ).
4. Add a `max_wait` to exercise 3's simulator and plot p95 against λ for waits of 0, 2 and 10 ms.
5. Implement bisection for "largest λ with p95 ≤ SLA", given a function `p95(λ)`. Handle the case where none exists.
6. Write the controller's admission rule as a pure function and unit-test the dry runs in section 5.
7. Add a Prometheus counter and histogram to a FastAPI endpoint and check `/metrics` with TestClient.
8. Compute PSI between two arrays using decile bins from the reference array.
9. Write a coordinated-omission-free open-loop load generator: precompute send times and record latency from the
   scheduled time.
10. Given monthly prices and capacities, compute replicas, hosts and cost, then the Pareto frontier of (cost, p95).
    Break cost ties by lower p95.

---

## 10. Seven-day learning plan

| Day | Topic | Do this |
|---|---|---|
| 1 | Latency, percentiles, throughput, SLA, goodput | Read README and section 1; run the server and `curl /infer`; read `/stats` |
| 2 | Batching and profiling | Read `profiling/benchmark.py` and `docs/figures/batch_curve_cpu.png`; do exercise 1 |
| 3 | Queueing theory | Read `physics/queueing.py` and TECHNICAL §2; do exercise 3 |
| 4 | Simulation and validation | Read `simulation/simulator.py`; do exercises 4 and 5; read the Phase 5 MAPE table |
| 5 | Serving internals | Read `serving/batcher.py`, `policies.py`, `app.py`; do exercises 2 and 6 |
| 6 | ML and monitoring | Read `ml/train.py` and `ml/features.py`; do exercises 7 and 8; open the Grafana dashboard |
| 7 | Cost, Docker, CI, pitches | Read `cost/`; run `/cost`; read the Dockerfile and CI; practise section 11 aloud |

---

## 11. Pitches

**30 seconds.** "I built an ML inference server that batches requests dynamically and sheds load to keep p95 latency
inside an SLA. I benchmarked it on real hardware, validated a queueing simulator against the real server, and used
it to estimate cloud cost. Under 110 % overload my adaptive controller kept 515 requests per second within the SLA,
where fixed batching managed only 5 to 13. I also documented where it fails."

**Two minutes.** Problem → batching trade-off (3.2 ms vs 1.6 ms per request) → dynamic batcher and admission
controller → measured validation: hybrid-CPU discovery, pinning, 30/30 valid runs → the simulator was 9.4 % accurate
below 70 % load and optimistic above it, so I turned that error into a guard factor → cost: 24 hosts and about
$12.5k a month for 20k req/s, 35 % cheaper than no batching but no cheaper than the original design at 100 ms →
packaging: Docker, Prometheus, Grafana, CI.

**Five-minute deep dive.**

1. *Measurement discipline.* Host gates, warm-up, bootstrap CIs, the coordinated-omission-free load generator,
   validity gates, and three methodology bugs found and fixed.
2. *Modelling.* Quantile service model; why M/G/1 failed (self-regulating batches); the simulator and its measured
   error.
3. *Controller.* The formula, dry runs, the overload win, and the two failures with root cause (a scalar slowdown
   cannot represent a batch-size-dependent ratio). The fix was rejected by a pre-registered rule.
4. *Cost.* SLA-safe capacity (not peak), guard factor, the contention identity bug and its fix, sensitivity (hardware
   dominates).
5. *What I'd do next.* Per-batch-size slowdown; server-side cancellation; cloud measurements.

---

## 12. Resume bullets (ATS-friendly, evidence-backed)

- Built an adaptive ML inference server (Python, FastAPI, asyncio, PyTorch) with dynamic batching and SLA-aware
  admission control. Under 110 % overload it kept **515 req/s within a 100 ms p95 SLA, versus 5–13 req/s for fixed
  batching** (measured on real hardware).
- Developed a discrete-event queueing simulator calibrated on measured service times and validated against a live
  server (**9.4 % p95 error up to 70 % load**). Found and fixed three load-testing methodology flaws, including
  hybrid-CPU (P/E-core) non-stationarity that doubled batch latency.
- Designed a capacity and cost optimiser with Pareto recommendations and a `/cost` API, estimating **35 % lower cloud
  cost than unbatched serving** for 20,000 req/s on public AWS prices. Shipped it with Docker, Prometheus/Grafana
  monitoring, 76 automated tests and GitHub Actions CI.
