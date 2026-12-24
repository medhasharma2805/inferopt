# InferOpt — Adaptive ML Inference Serving and Performance Optimization

InferOpt is a FastAPI inference server that batches requests dynamically and uses an SLA-aware admission
controller that aims to keep latency within a target under overload. It serves a small PyTorch Transformer encoder
classifier (4 layers, d_model 256, 4 heads, sequence length 64) on CPU. Its results are backed by measured
benchmarks, a queueing simulator checked against the real server, and a cost model built on public cloud prices.

**Headline result (MEASURED):** with 687 req/s offered against a measured server capacity of 558 req/s, the
adaptive controller completed 515 req/s within a 100 ms SLA (p95 of served requests: 99.2 ms). It rejected 21.6 %
of requests, close to the estimated floor of 18.8 % implied by the server's measured capacity. Under the same load,
a fixed-batching baseline (batch 8, 5 ms wait) completed only 10.85 req/s within the SLA, with a p95 of 4.04 s. Two
other baselines collapsed the same way, but their runs failed the load generator's send-lag validity gate, so they
are reported as flagged rather than as equal evidence.

Every number in this README is labelled:

- **MEASURED**: timed on one laptop (Intel i5-12500H, PyTorch CPU, 4 threads). In the real-server benchmarks the
  server is pinned to the P-cores and the load generator to the E-cores, on the same machine;
- **SIMULATED**: a discrete-event simulation driven by measured service times;
- **ESTIMATED**: arithmetic on simulated capacity and public list prices.

## Overview

Serving a model one request at a time wastes hardware. Batching requests is cheaper per request but makes each one
wait, and under overload a server that queues instead of refusing work lets latency grow until almost every request
misses its deadline. InferOpt answers three engineering questions with measurements instead of assumptions:

1. **How big should a batch be, and how long should the server wait to fill it?** Profiling gives the
   highest-throughput batch size: b = 24, both offline and inside the server. The adaptive policy adds no deliberate
   wait; under load, batches fill on their own.
2. **What happens when traffic exceeds capacity?** The adaptive controller predicts each request's latency from the
   current queue and rejects it early (HTTP 503) if it is likely to miss the SLA, so that most admitted requests
   meet it.
3. **How many machines would a given traffic level need, and what would they cost?** A simulator driven by measured
   service times sizes the fleet, and public cloud prices turn that into a monthly cost. Against the real server,
   its client-side p95 latency error (MAPE) is 9.4 % across 12 runs at loads up to 70 % of offline-profiled
   capacity, and 43.3 % across 8 runs above that, where it mostly underestimates. These are 20 pinned Poisson runs
   across two fixed-batching policies.

**Scope:** CPU only, one host and one small model. Absolute numbers are specific to this laptop and do not
transfer to other hardware.

## Results at a glance

| Area | Result | Label |
|---|---|---|
| **Overload: adaptive controller** | 687 req/s offered against a measured server capacity of 558 req/s: 515 req/s completed within the 100 ms SLA, p95 of served requests 99.2 ms, 21.6 % rejected (estimated floor 18.8 %) | MEASURED |
| **Overload: fixed batching** | Same load, batch 8 / 5 ms wait: 10.85 req/s completed within the SLA, p95 4.04 s, 98.4 % of requests missed the SLA. Two greedy baselines collapsed the same way (98–99 %) but failed the send-lag validity gate | MEASURED |
| Best batch size, offline profile | b = 24 → 623.6 req/s (CPU, 4 threads) | MEASURED |
| Same batch inside the HTTP server | 557.7 req/s, 10.6 % below the offline profile | MEASURED |
| Hybrid CPU (b = 24, median batch time) | 37.1 ms on P-cores vs 73.4 ms on E-cores | MEASURED |
| Simulator vs real server (client p95 MAPE, 20 pinned runs) | 9.4 % over 12 runs at ≤ 70 % of offline capacity; 43.3 % over 8 runs above it | MEASURED vs SIMULATED |
| Textbook M/G/1 formula on the same runs | reports "unstable" for 12 of 20 runs | MEASURED vs analytical |
| SLA-breach predictor (logistic regression, physics features) | mean held-out AP 0.992 vs 0.948 for the best threshold rule; optimistic, because held-out sets were used for model selection | SIMULATED |
| 20,000 req/s at a 100 ms SLA | b = 24, no added wait: 48 replicas on 24 AWS c7i.4xlarge, $12,509 / month | ESTIMATED (capacity SIMULATED) |
| Batching vs no batching | 35.1 % lower monthly cost at SLA 100 and 200 ms; 29 % at 50 ms | ESTIMATED |
| Best configuration vs the original b = 32 / 10 ms design | no saving at SLA 100 and 200 ms; 20.6 % at 50 ms | ESTIMATED |

**Known failures and limits, all reported rather than hidden:**

- **Bursty traffic (MEASURED):** the controller's p95 was 107.9 ms, above its 100 ms SLA.
- **Slowed host (MEASURED):** during an injected 1.6× slowdown, the controller rejected 56.7 % of requests against an
  estimated floor of 29.9 %.
- **Thin margin (MEASURED):** at 687 req/s offered, p95 was 99.2 ms against the 100 ms SLA, in a single 20 s run.
- **Simulator near and above capacity (MEASURED vs SIMULATED):** it underestimated p95 by up to 1.6× in runs below the
  server's measured capacity. In the two batch-24 runs offered 95 % of offline capacity (above the 558 req/s measured
  capacity), the real p95 was 14–16× the prediction; MAPE never exceeds 100 % for an underestimate, so the 43.3 %
  figure understates this.

Cost estimates use simulated capacity from a laptop CPU, not a cloud machine, plus assumptions: 2 replicas per host,
a 10 % contention derate, and AWS us-east-1 on-demand prices retrieved 2026-12-19.

![Real-server load sweep](docs/figures/serving_sweep_cpu.png)

## Key engineering contributions

- **Measured profiling.** Benchmark with warm-up, host gates, CPU pinning and bootstrap CIs; roofline analysis
  (compute-bound for b ≥ 2).
- **Dynamic batcher.** An asyncio queue with a single worker, `max_batch` / `max_wait` policies, bounded queue,
  per-batch failure isolation, and handling of cancelled requests.
- **Adaptive admission controller.** Predicts each new request's latency from queue depth and an online slowdown
  estimate (EWMA of measured ÷ profiled execution time), then admits it or returns 503.
- **Simulator checked against the real server.** A discrete-event simulator whose client p95 error (MAPE) is 9.4 %
  over 12 pinned runs at ≤ 70 % of offline-profiled capacity and 43.3 % over 8 runs above it. Below the server's
  measured capacity it underestimates p95 by up to 1.6×. In the two batch-24 runs offered 95 % of offline capacity,
  which exceeds the measured 558 req/s in-server capacity, the real p95 was 14–16× its prediction. The cost model's
  measured guard factor (up to 1.58×) is calibrated on runs with measured p95 below 1 s, which excludes those two runs.
- **Honest load testing.** Open- and closed-loop load generator that corrects for coordinated omission, gates every
  run on its own send lag, and drains the queue between runs. It found and fixed three methodology bugs in its own
  first version: backlog carry-over, late completions counted as throughput, and hybrid-CPU non-stationarity.
- **Cost optimiser.** SLA-safe capacity per replica (by bisection, with stability checks), sizing, a Pareto
  frontier, three recommendations, a sensitivity analysis, and a `/cost` API, all on verified public prices.
- **Production packaging.** Docker (CPU-only PyTorch, non-root user, HEALTHCHECK), Prometheus metrics, a provisioned
  Grafana dashboard, and GitHub Actions CI with a container smoke test.

## Technology stack

| Area | Tools |
|---|---|
| Serving | Python 3.13, FastAPI, Uvicorn (httptools), asyncio |
| Model and profiling | PyTorch 2.16 (CPU-only build), psutil |
| Modelling | NumPy, pandas, SciPy; custom discrete-event simulator; M/G/1 queueing |
| Machine learning | scikit-learn (logistic regression, HistGradientBoosting), MLflow (optional tracking) |
| Load testing | aiohttp open- and closed-loop load generator |
| Observability | prometheus-client, Prometheus, Grafana; structured JSON logs |
| Delivery | Docker, Docker Compose, GitHub Actions, Ruff, pytest |

## Architecture

```mermaid
flowchart TB
    C(["Client"])

    subgraph REQ["1 · Inference request path (FastAPI server)"]
        H["POST /infer"]
        ADM{"Admit?"}
        REJ["Overloaded<br/>(request shed)"]
        Q[("Request queue")]
        B["Dynamic batcher"]
        M["PyTorch CPU model"]
    end

    subgraph CTL["2 · Adaptive controller feedback"]
        CTRL["Adaptive controller<br/>b = 24, wait 0<br/>EWMA slowdown"]
    end

    subgraph MON["3 · Monitoring stack"]
        MET["GET /metrics"]
        P["Prometheus"]
        G["Grafana"]
    end

    C -->|"request"| H --> ADM
    ADM -->|"yes"| Q --> B
    ADM -->|"no: queue full or<br/>predicted > SLA"| REJ
    REJ -->|"raised to handler"| H
    B <-->|"one forward<br/>pass per batch"| M
    B -->|"result via future"| H
    H -->|"HTTP 200 + timings"| C
    H -->|"HTTP 500<br/>batch failed"| C
    H -->|"HTTP 503<br/>request shed"| C

    CTRL <-.->|"batch size, wait /<br/>observed exec time"| B
    CTRL -.->|"admit(queue depth)"| ADM

    REQ -.->|"counts, latency,<br/>batch size"| MET
    MET -->|"scraped by<br/>(every 5 s)"| P
    P -->|"queried by"| G

    %% invisible links: keep the Client and the controller near the top
    C ~~~ CTRL
    C ~~~ ADM
```

**Request lifecycle:**

1. `POST /infer` reaches admission control. The request is admitted only if the queue is below `max_queue` and the
   adaptive controller, predicting this request's latency from the current queue depth, expects it to finish within
   the SLA.
2. If either admission check fails (queue limit or predicted SLA violation), the server returns **503** immediately.
   Rejecting early is cheaper than serving late.
3. Otherwise the request waits in the queue. The worker takes up to `max_batch` requests, or whatever has arrived
   after `max_wait`.
4. The batch runs as one forward pass. Each request receives its own result with timing fields: `queue_wait_ms`,
   `exec_ms`, `total_ms`, `batch_size`.
5. The measured execution time updates the controller's slowdown estimate, and the latency, batch size and outcome
   are exported to Prometheus.

## How it works (short version)

- **Dynamic batching.** On this CPU a batch of 24 takes 38.5 ms offline, against 3.2 ms for a batch of 1, so one
  request costs 1.6 ms instead of 3.2 ms. Beyond b = 32, throughput falls again (MEASURED; see
  `docs/figures/batch_curve_cpu.png`).
- **Adaptive admission controller.** A request that would wait behind d others is predicted to finish in
  `slowdown × (⌈(d+1)/24⌉ + 1) × E[S(24)]`. It is admitted only if that is within the SLA.
- **Queueing theory and simulation.** A batch M/G/1 model gives quick estimates, but on the 20 real-server validation
  runs it reported "unstable" for 12; in the other 8 its p95 was 1.3–5.9× too high (median 1.8×). A discrete-event
  simulator, sampling real measured service times, handles the cases where the formula breaks down; it is the model
  checked against the real server (see "Results at a glance" for its error and its limits above capacity).
- **ML prediction.** A classifier predicts from a configuration (arrival rate, batch size, wait, SLA) whether it
  would breach its SLA:
  - 800 simulated configurations;
  - repeated stratified cross-validation plus three held-out "unseen" splits;
  - a model-selection rule fixed in advance.

  Physics features (utilisation, analytical p95) are what let it generalise to unseen high load. It is advisory
  only.
- **Cost optimisation.** It finds the highest arrival rate a replica can take while meeting the SLA. The test is the
  simulated p95, corrected by the measured simulator error, with utilisation at most 0.85, stable, and with no
  rejections. It then sizes replicas and hosts for the demand and prices them.

The maths and every assumption: **[docs/TECHNICAL.md](docs/TECHNICAL.md)**. The full lab notebook, including
failures: **[docs/PROGRESS.md](docs/PROGRESS.md)**.

## Real-server benchmarking (MEASURED)

Pinned to the laptop's P-cores, with the load generator on the E-cores. 30 of 30 runs passed the validity gates.

| Policy | 30 % load | 50 % | 70 % | 85 % | 95 % |
|---|---|---|---|---|---|
| fixed b = 24, no wait: p95 (two repeats) | 11.7 / 11.0 ms | 18.6 / 17.7 | 51.6 / 47.5 | 116.6 / 104.5 | 1582 / 1669 (overloaded) |
| fixed b = 8, 5 ms wait: p95 | 16.9 / 15.5 ms | 20.4 / 19.8 | 29.6 / 29.0 | 61.2 / 36.2 | 75.7 / 66.1 |

Load is relative to the *offline* capacity of each policy, which is why b = 24 is already overloaded at "95 %".

![Controller comparison on identical traces](docs/figures/serving_controller_cpu.png)

## Cost optimisation (ESTIMATED)

Scenario: 20,000 req/s, all within the SLA. Prices are AWS c7i.4xlarge in us-east-1, Linux on-demand, $0.714/h,
retrieved 2026-12-19 (`configs/pricing.json`). Two replicas per host, assuming a 10 % throughput loss per co-hosted
replica.

| SLA | Cost-optimised | Balanced | Latency-optimised | No batching | Original b = 32 / 10 ms |
|---|---|---|---|---|---|
| 100 ms | b = 24: 24 hosts, **$12,509 / mo** | b = 2: 30 hosts, $15,637 | b = 2 | 37 hosts, $19,285 | 24 hosts, $12,509 |
| 50 ms | b = 16: 27 hosts, $14,073 | b = 16 | b = 2: 30 hosts, $15,637 | 38 hosts, $19,806 | 34 hosts, $17,721 |

- **Hardware is the biggest unknown.** With service times 2× slower, the cheapest plan rises to $26,582 / month.
- **Alternative provider:** Azure F16s v2 gives $11,861.
- **Packing two replicas per host saves nothing** at linear per-vCPU prices; it only adds contention risk.
- **Not claimed:** actual cloud throughput, actual spend, or guaranteed savings.

![Cost vs latency](docs/figures/cost_pareto_cpu.png)

## Monitoring

`docker compose up` starts the server, Prometheus and a provisioned Grafana dashboard (`InferOpt - inference
serving`). Its panels show:

- throughput and goodput;
- p50 / p95 / p99 latency against the SLA;
- queue depth and batch size;
- rejection and SLA-violation rate;
- queue wait and execution time;
- controller state (knee, slowdown);
- CPU and memory;
- input drift (PSI).

The Grafana password comes from `.env` and the stack refuses to start without it. All ports bind to 127.0.0.1.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness and configuration |
| POST | `/infer` | `{"seq_len": 64}` → result with `queue_wait_ms`, `exec_ms`, `total_ms`, `batch_size`; 503 when shed |
| GET | `/stats` | queue, counts, recent p50/p95, controller state |
| GET | `/metrics` | Prometheus exposition |
| POST | `/predict` | SLA-breach probability for a configuration (advisory) |
| POST | `/recommend` | best batching policy for an SLA and arrival rate, plus cost picks |
| POST | `/cost` | replicas, hosts and monthly cost for demand and SLA, with baselines and assumptions |
| GET | `/drift`, `/report` | input drift; plain-language status report |

```bash
curl -s -X POST http://127.0.0.1:8000/infer -H 'content-type: application/json' -d '{"seq_len": 64}'
curl -s -X POST http://127.0.0.1:8000/cost  -H 'content-type: application/json' -d '{"demand_rps": 20000, "sla_ms": 100}'
```

Interactive docs: `http://127.0.0.1:8000/docs`.

## Installation and quick start

Requires Python 3.11+ (developed on 3.13).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -r requirements-torch.txt   # optional: real model backend (CPU-only PyTorch)
uvicorn inferopt.serving.app:app --host 127.0.0.1 --port 8000
```

Without PyTorch the server runs a deterministic **fake** backend (`INFEROPT_BACKEND=fake`, the default). Use
`INFEROPT_BACKEND=torch` for the real model, and `INFEROPT_POLICY=fixed:24:0` or `adaptive:100` to choose the
batching policy.

## Docker

```bash
docker build -t inferopt .                                    # CPU-only PyTorch image
docker run --rm -p 127.0.0.1:8000:8000 -e INFEROPT_BACKEND=torch inferopt
cp .env.example .env    # set GRAFANA_ADMIN_PASSWORD, then:
docker compose up --build -d   # API :8000, Prometheus :9090, Grafana :3000 (all on 127.0.0.1)
```

The image runs as a non-root user, has a HEALTHCHECK, and contains only the package and the runtime artifacts it
needs (`.dockerignore` is an allowlist).

**Verification status:** the image and the Compose stack have not been built on the development machine. The CI
`docker` job builds the image and smoke-tests it (health check, 25 inferences, `/predict`, `/cost`, Prometheus
metrics) when the workflow is triggered. The Grafana dashboard is provisioned from `monitoring/` but has not yet been run.

## Testing

```bash
ruff check . && ruff format --check .
pytest -q          # 76 tests; PyTorch-dependent tests skip automatically when torch is absent
```

CI (`.github/workflows/ci.yml`) runs:

- lint, format and tests without PyTorch;
- YAML and dashboard validation;
- a Docker build;
- a container smoke test: health, 25 sequential inferences, `/predict`, `/cost` and Prometheus metrics.

## Reproducibility

```bash
python -m experiments.run_all --dry-run     # show the plan
python -m experiments.run_all               # reuse MEASURED data; regenerate SIMULATED/ESTIMATED artifacts + figures
python -m experiments.run_all --measure --overwrite-measured   # re-measure on your hardware (backs up first)
```

- All simulations are seeded.
- `run_all` reports for every output whether it is **unchanged** (reproduced byte-for-byte), changed, or new.
- It refuses to overwrite validated measurements unless you ask explicitly.
- Measured numbers depend on hardware; re-measuring on another machine produces *its* numbers, not these.

## Repository structure

```
inferopt/            package: serving/ (app, batcher, policies, metrics), physics/ (service model, queueing,
                     roofline), simulation/, ml/, cost/ (capacity, model, planner), profiling/, backends/, api/
experiments/         benchmark drivers, load generator, load sweep, validation, controller and cost studies,
                     figures, run_all, publication_copy
tests/               76 pytest tests (no GPU, PyTorch optional)
data/measured/       MEASURED artifacts (+ raw/ per-request logs)
data/simulated/      SIMULATED artifacts
data/estimated/      ESTIMATED cost outputs + raw pricing responses
artifacts/           trained predictor, capacity and cost tables used by the API
configs/pricing.json public prices with sources and retrieval date
monitoring/          Prometheus config, Grafana provisioning and dashboard
docs/                TECHNICAL.md, PROGRESS.md, INTERVIEW_GUIDE.md, figures/
```

## Limitations

- **One laptop CPU (i5-12500H)**, pinned to its P-cores. Absolute numbers do not transfer to other hardware;
  Phase 5 showed that the same batch runs 2× slower on this chip's E-cores.
- **Fixed-length requests.** Mixed lengths roughly doubled batch cost in Phase 5, because of padding.
- **Client and server on one machine.** No real network.
- **The simulator is optimistic near saturation.** The cost model corrects for this with a guard factor fitted on
  only 8 runs, so its cross-check is in-sample.
- **ML labels are simulated, not measured.** The predictor is advisory.
- **The controller has two measured failure cases** (bursty traffic, a slowed host); a candidate fix failed its
  pre-registered test.
- **Costs are list-price estimates**, provisioned 24×7 with no autoscaling or discounts. Contention between
  co-hosted replicas is assumed.

## Future improvements

- A per-batch-size slowdown estimate in the controller, to address both measured failure cases.
- Cancelling abandoned requests server-side (an HTTP disconnect does not cancel the handler today).
- Length-bucketed batching for mixed sequence lengths.
- Measurements on real cloud instances to replace the laptop-to-cloud assumption; autoscaling and spot pricing in
  the cost model.
- Two-class priority scheduling (EDF) for mixed SLAs.
