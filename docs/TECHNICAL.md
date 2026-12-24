# InferOpt — technical notes

The maths and modelling assumptions behind the README. Every number cited here is in an artifact under `data/` or
`artifacts/`; `docs/PROGRESS.md` has the full per-phase record, including the things that did not work.

Labels used throughout: **MEASURED** (timed on real hardware), **SIMULATED** (discrete-event simulation driven by
measured service times), **ESTIMATED** (arithmetic on simulated capacity and public prices).

## 1. Service-time model S(b) — `inferopt/physics/service.py`

The model is a 4-layer TransformerEncoder (d_model 256, 4 heads, FF 1024, sequence length 64), run on CPU with 4
threads. The benchmark times 150 passes per batch size b ∈ {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64}, with warm-up,
host gates and a pinned process.

- Each b is stored as 201 quantiles. The quantile function is linear between knots, so the sampled distribution,
  its mean E[S(b)] and its second moment E[S(b)²] all describe the **same** distribution. That is why the analytical
  queue and the simulator agree by construction. Batch sizes between measured ones interpolate the quantile vectors.
- Back-to-back capacity is μ(b) = b / E[S(b)]. The offline capacity knee is **b = 24, μ = 623.6 req/s** (MEASURED,
  offline).
- Roofline: arithmetic intensity AI = FLOPs / bytes moved, with ridge point = peak GFLOP/s / bandwidth = 11.9 FLOP/B.
  Every b ≥ 2 is compute-bound. Achieved GFLOP/s peaks at b = 24 (274) and falls beyond b = 32.

## 2. Queueing — `inferopt/physics/queueing.py`

- Batch M/G/1 approximation. The effective batch is k from a fixed point between the arrivals during one service and
  the batch limit B. Utilisation is ρ = λ·E[S(k)]/k.
- Waiting time comes from Pollaczek–Khinchine, W = λ_b·E[S²] / (2(1 − ρ)), where λ_b = λ/k is the batch arrival rate.
- **Known failure (Phase 2):** in the self-regulating regime (batches grow with load) the fixed point reports
  "unstable" for loads that the simulator and the real server handle fine. Its p95 error grows from 30 % at
  ρ < 0.5 to over 1,000 % at ρ > 0.85, and on real-server runs it was unstable for 12 of 20 runs. It is used only as a
  feature and a sanity check, never for capacity.

## 3. Discrete-event simulator — `inferopt/simulation/simulator.py`

- Poisson arrivals. A batch is dispatched at max(server free, min(time the batch fills, first arrival + max_wait)),
  and its service time is sampled from S(k) by inverse CDF.
- **Validation against the real server (Phase 5, MEASURED):** p95 MAPE is 9.4 % at ≤ 70 % load but **43 % above
  70 % load**, where the simulator is optimistic. Feeding the measured in-server batch times into the simulator cuts
  the error above 70 % to 28–30 %. It does not remove it.

## 4. Dynamic batching and the adaptive controller — `inferopt/serving/`

- `DynamicBatcher` is an asyncio queue. A single worker drains up to `max_batch` requests, or waits at most
  `max_wait_ms` for the batch to fill, then runs the batch in a thread. Requests carry futures; a client that has
  disconnected is skipped.
- `AdaptiveBatchController` always uses the knee batch (24) and does admission control:
  - predicted latency for a new request with queue depth d:
    **L(d) = slowdown · (⌈(d+1)/knee⌉ + 1) · E[S(knee)]**, i.e. the batches ahead of it, plus its own, plus one in
    flight;
  - admit if L(d) ≤ SLA, or if the queue is empty; otherwise answer 503;
  - `slowdown` is an EWMA (α = 0.05) of measured exec ÷ profiled exec, so the controller adapts when the host slows
    down.
- **Failure cases, MEASURED on the real server:**
  - bursty traffic: p95 107.9 ms, above the 100 ms SLA. A single scalar slowdown cannot represent the batch-size-
    dependent in-server ratio: small batches run 0.80–0.87× the profiled time, full batches 1.12×.
  - slowed host: it rejected 56.7 % of requests where the minimum necessary was 29.9 %.
  - A candidate fix (an "exact own-batch" prediction) was tested on 11 unseen traces against a pre-registered rule and
    **not adopted**.

## 5. SLA-breach predictor — `inferopt/ml/`

- Labels are **SIMULATED**: 800 random configurations (λ, B, max_wait, SLA) are simulated on the measured S(b), and
  a configuration is labelled a breach if its simulated p95 exceeds the SLA.
- Features are raw configuration values plus physics features (ρ, effective batch, analytical p95, AI).
- Evaluation is repeated stratified 5-fold CV (3×), plus three held-out splits: leave-one-batch-size-out, the
  highest-load 25 %, and an unseen SLA of 100 ms. The selection rule was fixed before results were seen.
- Result: logistic regression with physics features has a mean held-out AP of 0.992, against 0.948 for the best
  threshold rule (ρ > 0.85). The gain is precision (fewer false alarms), not recall. Gradient-boosted trees without
  physics features fail to extrapolate (recall 0.77 on high load).
- `/predict` is **advisory**: it never drives admission control.
- Drift: PSI of `/predict` inputs against the training scenarios.

## 6. Capacity and cost — `inferopt/cost/`

**Per-replica SLA-safe capacity (SIMULATED).** It is the largest λ found by bisection that satisfies all of:

- g · p95_sim(λ) + h ≤ SLA;
- λ ≤ 0.85 · μ_B;
- no rejections, simulated throughput ≥ 0.95 λ, and no latency trend within the run;

and that still passes when re-run with a fresh seed. The terms:

- p95_sim uses **in-server** service times: the offline S(b) scaled by the measured in-server/offline ratio per
  batch size, with b > 24 extrapolated from b = 24.
- h = 3.0 ms is the measured median HTTP-overhead p95.
- g is the guard factor: measured p95 ÷ simulated p95 on the 8 valid Phase 5 runs above 70 % in-server load.
  Optimistic g = 1, central g = median (1.11), **conservative g = max (1.58), the default**. These are the same runs
  used for the cross-check, so the check is in-sample.

**Sizing (ESTIMATED).** For demand D, capacity C, contention derate d and k replicas per host:

- C_eff = C · (1 − d). With d = 0.10, a replica keeps 90 % of its throughput, which is the same as service times
  × 1/0.9 = 1.111. This value is **assumed**, not measured.
- Replicas R = ⌈D / C_eff⌉. Hosts H = ⌈R / k⌉.
- Cost = H · price/h · 730 h/month, or · 8,760 h/year.
- Contended latency uses the exact time-scaling identity p95_s(λ) = s · p95(s·λ). Replicas are added until the
  contended p95 also meets the SLA.

**Recommendations:**

- cost-optimised: minimum cost, ties broken by lower p95;
- latency-optimised: minimum p95, ties broken by lower cost;
- balanced: the Pareto point minimising log(cost / min cost) + log(p95 / min p95).

Only capacities that passed the fresh-seed re-check are eligible.

**Not claimed:** cloud throughput (a cloud vCPU is not a laptop P-core; see the slowdown sensitivity), actual spend,
or guaranteed savings.
