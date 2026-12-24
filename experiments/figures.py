"""Figures from saved artifacts only (never from hard-coded numbers). Provenance is stated in every title.

Usage:  python -m experiments.figures [--device cpu]
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from inferopt import config  # noqa: E402

# Validated colourblind-safe categorical slots (fixed order) + text inks.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN = "#ee7fac", "#008a17"
SERIES = (BLUE, ORANGE, AQUA, YELLOW)
SERIES6 = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def _bootstrap_capacity(samples: np.ndarray, b: int, reps: int = 2000, seed: int = config.SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(samples, len(samples)).mean() for _ in range(reps)])
    lo, hi = np.percentile(b / means * 1000.0, [2.5, 97.5])
    return float(lo), float(hi)


def batch_curve(device: str) -> str:
    meta = json.loads((config.MEASURED_DIR / f"roofline_{device}.json").read_text())
    prof = pd.read_csv(config.MEASURED_DIR / f"service_profile_{device}.csv")
    rows = pd.DataFrame(meta["per_batch"])
    knee = meta["capacity_knee_batch"]
    ci = np.array([_bootstrap_capacity(g.exec_ms.to_numpy(), b) for b, g in prof.groupby("batch_size")])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.4))
    host = meta["host"]
    fig.suptitle(
        f"MEASURED - service time vs batch size ({device.upper()}, {host['torch_threads']} threads, "
        f"seq {meta['config']['seq_len']}, {meta['config']['passes']} passes/batch)",
        color=INK,
        fontweight="bold",
    )

    b = rows.batch_size.to_numpy()
    cap = rows.throughput_rps.to_numpy()
    ax1.fill_between(b, ci[:, 0], ci[:, 1], color=BLUE, alpha=0.18, linewidth=0, label="95% bootstrap CI")
    ax1.plot(b, cap, color=BLUE, marker="o", markersize=5, label="capacity b / E[S(b)]")
    k = rows.batch_size == knee
    ax1.scatter(b[k], cap[k], s=90, color=BLUE, edgecolor="white", linewidth=2, zorder=5)
    ax1.annotate(
        f"knee b={knee}\n{cap[k][0]:.0f} req/s",
        (b[k][0], cap[k][0]),
        xytext=(-92, 4),
        textcoords="offset points",
        color=INK,
    )
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(b, [str(v) for v in b])
    ax1.set(title="Capacity (requests/s, back-to-back)", xlabel="batch size", ylabel="requests / s")
    ax1.legend(loc="lower right")

    ax2.plot(b, rows.median_ms, color=BLUE, marker="o", markersize=5, label="median")
    ax2.plot(b, rows.p95_ms, color=ORANGE, marker="o", markersize=5, label="p95")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(b, [str(v) for v in b])
    ax2.set(title="Batch execution time", xlabel="batch size", ylabel="ms (log)")
    ax2.legend(loc="upper left")

    ax3.plot(cap, rows.p95_ms, color=BLUE, marker="o", markersize=5)
    for bi, x, y in zip(b, cap, rows.p95_ms, strict=True):
        if bi in (1, 4, 8, 16, knee, 32, 64):
            ax3.annotate(f"b={bi}", (x, y), xytext=(6, -3), textcoords="offset points", color=INK2, fontsize=9)
    ax3.set_yscale("log")
    ax3.set(title="Trade-off: capacity vs p95 batch time", xlabel="capacity (requests / s)", ylabel="p95 ms (log)")

    out = config.FIGURES_DIR / f"batch_curve_{device}.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def roofline_plot(device: str) -> str:
    meta = json.loads((config.MEASURED_DIR / f"roofline_{device}.json").read_text())
    rows = pd.DataFrame(meta["per_batch"])
    peak, bw, ridge = meta["peak_gflops"], meta["bandwidth_gbs"], meta["ridge_point_flop_per_byte"]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    x_lo, x_hi = 2.0, 50.0
    ai = np.logspace(np.log10(x_lo), np.log10(x_hi), 200)
    ax.plot(ai, np.minimum(peak, ai * bw), color=INK2, linewidth=2, label="roofline (measured peak, bandwidth)")
    ax.axvline(ridge, color=INK2, linestyle=":", linewidth=1)
    ax.annotate(f"ridge {ridge:.1f} FLOP/B", (ridge, 60), xytext=(6, 0), textcoords="offset points", color=INK2)
    ax.annotate(
        f"compute roof {peak:.0f} GFLOP/s (2048² fp32 matmul)",
        (x_hi, peak),
        xytext=(-4, 6),
        textcoords="offset points",
        ha="right",
        color=INK2,
    )
    ax.annotate(
        f"memory roof {bw:.1f} GB/s\n(64 MB copy)",
        (3.0, 3.0 * bw),
        xytext=(8, -26),
        textcoords="offset points",
        color=INK2,
    )
    ax.scatter(
        rows.arithmetic_intensity,
        rows.achieved_gflops,
        s=60,
        color=BLUE,
        edgecolor="white",
        linewidth=2,
        zorder=5,
        label="model forward pass, per batch size",
    )
    offsets = {1: (-30, 6), 2: (-6, -16), 4: (-34, 4), 24: (8, 2), 64: (8, -10)}
    for _, r in rows.iterrows():
        bi = int(r.batch_size)
        if bi in offsets:
            ax.annotate(
                f"b={bi}",
                (r.arithmetic_intensity, r.achieved_gflops),
                xytext=offsets[bi],
                textcoords="offset points",
                color=INK,
                fontsize=9,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(
        xlabel="arithmetic intensity (FLOP / byte, conservative)",
        ylabel="GFLOP/s",
        title=f"MEASURED - roofline ({device.upper()}, {meta['host']['torch_threads']} threads)",
    )
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(40, peak * 1.6)
    ax.legend(loc="lower right")
    out = config.FIGURES_DIR / f"roofline_{device}.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def simulation_panels(device: str) -> str:
    """Four SIMULATED panels: load curves, P-K validation, analytical vs simulated p95, breach distribution."""
    sim = config.SIMULATED_DIR
    grid = pd.read_csv(sim / "load_grid.csv")
    pk = pd.read_csv(sim / "pk_validation.csv")
    scen = pd.read_csv(sim / "scenarios.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(
        f"SIMULATED - discrete-event simulation driven by MEASURED {device.upper()} service times",
        color=INK,
        fontweight="bold",
    )

    # (1) arrival rate vs simulated p95, per max batch size
    ax = axes[0, 0]
    for color, (b, g) in zip(SERIES, grid.groupby("max_batch"), strict=True):
        ax.plot(g.arrival_rps, g.sim_p95_ms, color=color, marker="o", markersize=4, label=f"max batch {b}")
    for sla in config.SLA_CHOICES_MS:
        ax.axhline(sla, color=INK2, linestyle=":", linewidth=1)
        ax.annotate(
            f"SLA {sla:.0f} ms",
            (grid.arrival_rps.min(), sla),
            xytext=(2, 3),
            textcoords="offset points",
            color=INK2,
            fontsize=8,
        )
    ax.set_yscale("log")
    ax.set(
        title=f"Arrival rate vs p95 latency (max wait {grid.max_wait_ms.iloc[0]:.0f} ms)",
        xlabel="arrival rate (requests / s)",
        ylabel="simulated p95 latency, ms (log)",
    )
    ax.legend(loc="upper left")

    # (2) utilisation vs mean wait: simulator vs Pollaczek-Khinchine vs M/M/1 (B = 1)
    ax = axes[0, 1]
    ax.plot(pk.rho, pk.pk_mean_wait_ms, color=BLUE, label="M/G/1 Pollaczek-Khinchine (measured E[S²])")
    ax.plot(pk.rho, pk.mm1_mean_wait_ms, color=ORANGE, linestyle="--", label="M/M/1 (assumes CV = 1)")
    ax.scatter(pk.rho, pk.sim_mean_wait_ms, s=50, color=INK, zorder=5, label="simulator")
    worst = pk[pk.rho <= 0.9].pk_rel_error.abs().max()
    ax.set(
        title=f"Utilisation vs mean queueing wait (batch 1): max P-K error {worst:.1%}",
        xlabel="utilisation ρ",
        ylabel="mean wait, ms",
    )
    ax.legend(loc="upper left")

    # (3) analytical vs simulated p95 for scenarios the analytical model calls stable
    ax = axes[1, 0]
    st = scen[scen.pred_stable]
    bins = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.0)]
    for color, (lo, hi) in zip(SERIES, bins, strict=True):
        g = st[(st.rho >= lo) & (st.rho < hi)]
        ape = ((g.pred_p95_ms - g.out_p95_ms).abs() / g.out_p95_ms).mean()
        ax.scatter(
            g.out_p95_ms, g.pred_p95_ms, s=14, color=color, alpha=0.8, label=f"ρ {lo}-{hi} (n={len(g)}, MAPE {ape:.0%})"
        )
    lim = [min(st.out_p95_ms.min(), st.pred_p95_ms.min()) * 0.8, max(st.out_p95_ms.max(), st.pred_p95_ms.max()) * 1.2]
    ax.plot(lim, lim, color=INK2, linewidth=1, label="perfect agreement")
    ax.set_xscale("log")
    ax.set_yscale("log")
    n_unst = int((~scen.pred_stable).sum())
    ax.set(
        title=f"Analytical vs simulated p95 ({n_unst} configs predicted unstable not shown)",
        xlabel="simulated p95, ms (log)",
        ylabel="analytical p95, ms (log)",
    )
    ax.legend(loc="upper left", fontsize=8)

    # (4) breach rate by offered load and SLA
    ax = axes[1, 1]
    edges = [0.05, 0.3, 0.5, 0.7, 0.9, 1.1]
    scen["load_bin"] = pd.cut(scen.load_frac_of_max_capacity, edges, include_lowest=True)
    rates = scen.groupby(["load_bin", "sla_ms"], observed=True).breach.mean().unstack()
    x = np.arange(len(rates))
    width = 0.26
    for i, (color, sla) in enumerate(zip(SERIES, rates.columns, strict=False)):
        ax.bar(x + (i - 1) * width, rates[sla].to_numpy(), width - 0.02, color=color, label=f"SLA {sla:.0f} ms")
    ax.set_xticks(x, [f"{iv.left:.0%}-{iv.right:.0%}" for iv in rates.index])
    ax.set_ylim(0, 1.05)
    ax.set(
        title=f"SLA-breach rate by offered load ({len(scen)} scenarios, all batch/wait settings)",
        xlabel="arrival rate as a share of best measured capacity",
        ylabel="breach rate",
    )
    ax.legend(loc="upper left")

    fig.tight_layout()
    out = config.FIGURES_DIR / f"simulation_{device}.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def ml_panels(device: str) -> str:
    """SLA-breach predictor: held-out comparison, PR/ROC curves, confusion matrix, calibration, coefficients."""
    import joblib
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import precision_recall_curve, roc_curve

    comp = json.loads((config.ARTIFACTS_DIR / "model_comparison.json").read_text())
    res, sel = comp["results"], comp["selection"]["selected"]
    oof = pd.read_csv(config.SIMULATED_DIR / "oof_scores_repeat0.csv")
    names = list(res)
    color = dict(zip(names, SERIES6, strict=True))
    y = oof.y.to_numpy()

    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    fig.suptitle(
        "SLA-breach predictor - labels SIMULATED (800 configs on MEASURED service times); "
        f"selected: {sel} (pre-registered rule)",
        color=INK,
        fontweight="bold",
    )

    # (1) dot plot: AP per evaluation (no truncated bars)
    ax = axes[0, 0]
    evals = [
        ("cv_3x5", "3x5 CV"),
        ("leave_one_batch_out", "leave-one-batch-out"),
        ("high_load_top25", "unseen top-25% load"),
        ("unseen_sla_100", "unseen SLA 100"),
    ]
    ypos = np.arange(len(names))
    for c, (key, label) in zip(SERIES, evals, strict=True):
        ax.scatter(
            [res[n][key]["ap"] for n in names],
            ypos,
            s=46,
            color=c,
            edgecolor="white",
            linewidth=1.5,
            label=label,
            zorder=5,
        )
    ax.scatter([res[n]["mean_heldout_ap"] for n in names], ypos, marker="|", s=260, color=INK, label="mean held-out")
    ax.set_yticks(ypos, names)
    ax.invert_yaxis()
    ax.set(title="Average precision by evaluation", xlabel="average precision (PR-AUC)")
    ax.legend(loc="lower left", fontsize=8)

    # (2) PR curves, (3) ROC curves (CV repeat 0, out-of-fold)
    for n in names:
        s = oof[f"score::{n}"].to_numpy()
        p, r, _ = precision_recall_curve(y, s)
        axes[0, 1].plot(r, p, color=color[n], linewidth=2, label=n)
        fpr, tpr, _ = roc_curve(y, s)
        axes[0, 2].plot(fpr, tpr, color=color[n], linewidth=2, label=n)
    axes[0, 1].axhline(y.mean(), color=INK2, linestyle=":", linewidth=1)
    axes[0, 1].annotate(
        f"prevalence {y.mean():.2f}",
        (0.6, y.mean()),
        xytext=(0, 4),
        textcoords="offset points",
        color=INK2,
        fontsize=8,
    )
    axes[0, 1].set(
        title="Precision-recall (out-of-fold, CV repeat 1)", xlabel="recall", ylabel="precision", ylim=(0.3, 1.02)
    )
    axes[0, 1].legend(loc="center left", fontsize=8)
    axes[0, 2].plot([0, 1], [0, 1], color=INK2, linestyle=":", linewidth=1)
    axes[0, 2].set(title="ROC (out-of-fold, CV repeat 1)", xlabel="false-positive rate", ylabel="true-positive rate")
    axes[0, 2].legend(loc="lower right", fontsize=8)

    # (4) confusion matrix of the selected model at its fixed threshold
    ax = axes[1, 0]
    cv = res[sel]["cv_3x5"]
    cm = np.array([[cv["tn"], cv["fp"]], [cv["fn"], cv["tp"]]])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.6)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}\n({v / cm.sum():.1%})", ha="center", va="center", color=INK, fontsize=11)
    ax.set_xticks([0, 1], ["predicted OK", "predicted breach"])
    ax.set_yticks([0, 1], ["actual OK", "actual breach"])
    ax.grid(False)
    ax.set_title(f"Confusion matrix: {sel}\n(out-of-fold, 3 repeats x 800, threshold 0.5)")

    # (5) calibration of ML models
    ax = axes[1, 1]
    ax.plot([0, 1], [0, 1], color=INK2, linestyle=":", linewidth=1, label="perfect calibration")
    for n in names:
        col = f"proba::{n}"
        if col in oof:
            frac, mean_p = calibration_curve(y, oof[col], n_bins=10, strategy="uniform")
            ax.plot(
                mean_p, frac, color=color[n], marker="o", markersize=4, label=f"{n} (ECE {res[n]['cv_3x5']['ece']:.3f})"
            )
    ax.set(
        title="Calibration (out-of-fold, CV repeat 1)",
        xlabel="predicted probability",
        ylabel="observed breach frequency",
    )
    ax.legend(loc="lower right", fontsize=8)

    # (6) coefficients of the selected model (standardised features) or rule note
    ax = axes[1, 2]
    bundle = joblib.load(config.ARTIFACTS_DIR / "sla_model.joblib")
    model = bundle["model"]
    clf = getattr(getattr(model, "estimator", None), "named_steps", {}).get("clf")
    if clf is not None and hasattr(clf, "coef_"):
        coef = pd.Series(clf.coef_[0], index=model.features).sort_values()
        ax.barh(coef.index, coef.to_numpy(), color=BLUE, height=0.6)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set(
            title=f"Coefficients of {sel}\n(standardised features, fit on all 800 rows)",
            xlabel="log-odds change per 1 SD (positive = more breach risk)",
        )
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, f"selected model {sel} has no coefficients", ha="center", va="center", color=INK2)

    fig.tight_layout()
    out = config.FIGURES_DIR / f"ml_{device}.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def serving_panels(device: str) -> str:
    """Phase 5 load sweep (MEASURED) and simulation-vs-measured comparison."""
    runs = pd.read_csv(config.MEASURED_DIR / "load_sweep.csv")
    mv = pd.read_csv(config.MEASURED_DIR / "model_validation.csv")
    pols = list(dict.fromkeys(runs.policy))
    colors = dict(zip(pols, SERIES, strict=False))
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        f"Real server load sweep — MEASURED ({device.upper()}, HTTP on localhost, SLA 100 ms)", fontweight="bold"
    )

    a = ax[0, 0]
    po = runs[(runs.pattern == "poisson") & (runs.seq == "fixed64")]
    top = max(po.offered_rps.max(), po.throughput_rps.max()) * 1.05
    a.plot([0, top], [0, top], color=INK2, lw=1, ls="--", label="throughput = offered")
    for pol in pols:
        d = po[po.policy == pol].sort_values("offered_rps")
        v = d[d.valid]
        a.plot(v.offered_rps, v.throughput_rps, "o", color=colors[pol], ms=8, label=f"{pol} (valid)")
        a.plot(v.offered_rps, v.goodput_rps, "x", color=colors[pol], ms=8, mew=2, label=f"{pol} goodput ≤ SLA")
        iv = d[~d.valid]
        if len(iv):
            a.plot(
                iv.offered_rps,
                iv.throughput_rps,
                "o",
                mfc="none",
                color=colors[pol],
                ms=8,
                label=f"{pol} (invalid run)",
            )
    a.set(xlabel="offered load (req/s)", ylabel="requests/s", title="Throughput and goodput vs offered load (Poisson)")
    a.legend(fontsize=8)

    a = ax[0, 1]
    marks = {
        ("poisson", "fixed64"): ("o", "Poisson"),
        ("bursty", "fixed64"): ("^", "bursty MMPP-2"),
        ("poisson", "varlen"): ("s", "variable seq_len"),
    }
    for pol in pols:
        for (pat, seq), (m, lab) in marks.items():
            d = runs[(runs.policy == pol) & (runs.pattern == pat) & (runs.seq == seq)].sort_values("load")
            if d.empty:
                continue
            v = d[d.valid]
            a.plot(
                v.load * 100,
                v.p95_ms,
                m,
                color=colors[pol],
                ms=8,
                ls="-" if pat == "poisson" and seq == "fixed64" else "none",
                label=f"{pol}, {lab}",
            )
            iv = d[~d.valid]
            if len(iv):
                a.plot(iv.load * 100, iv.p95_ms, m, mfc="none", color=colors[pol], ms=8)
    a.axhline(100, color=INK, lw=1, ls=":")
    a.text(31, 104, "SLA 100 ms", color=INK, fontsize=9)
    a.set_yscale("log")
    a.set(
        xlabel="offered load (% of the policy's offline capacity)",
        ylabel="client p95 latency (ms, log)",
        title="p95 latency vs load (hollow = failed a validity gate)",
    )
    a.legend(fontsize=8)

    a = ax[1, 0]
    pol = pols[0]
    d = mv[(mv.policy == pol) & mv.valid].groupby("load").median(numeric_only=True).reset_index()
    for col, lab, c, ls in (
        ("meas_client_p95", "measured, client", INK, "-"),
        ("meas_server_p95", "measured, in-server", INK2, "-"),
        ("des_p95", "simulator (offline profile)", BLUE, "--"),
        ("mg1_p95", "M/G/1 (missing points: predicts unstable, ρ ≥ 1)", ORANGE, "--"),
        ("mm1_p95", "M/M/1", AQUA, "--"),
        ("des_inserver_http_p95", "simulator + in-server service + HTTP (diagnostic)", YELLOW, ":"),
    ):
        y = d[col].replace([np.inf], np.nan)
        a.plot(d.load * 100, y, ls, color=c, marker="o", label=lab)
    a.set_yscale("log")
    a.set(
        xlabel="offered load (% of offline capacity)",
        ylabel="p95 latency (ms, log)",
        title=f"Predicted vs measured p95 — {pol}",
    )
    a.legend(fontsize=8)

    a = ax[1, 1]
    d = mv[(mv.policy == pol) & mv.valid].groupby("load").median(numeric_only=True).reset_index()
    x = np.arange(len(d))
    parts = (
        ("meas_queue_wait_p50", "queue wait", BLUE),
        ("meas_exec_p50", "model execution", ORANGE),
        ("meas_http_p50", "HTTP + client + scheduling", AQUA),
    )
    tot = sum(d[c] for c, _, _ in parts)
    bottom = np.zeros(len(d))
    for col, lab, c in parts:
        share = (d[col] / tot * 100).to_numpy()
        a.bar(x, share, bottom=bottom, color=c, edgecolor="white", linewidth=2, label=lab, width=0.6)
        bottom += share
    for i, v in enumerate(d.meas_client_p50):
        a.text(i, 101.5, f"p50 {v:.0f} ms", ha="center", fontsize=8, color=INK)
    a.set_xticks(x, [f"{int(v * 100)}%" for v in d.load])
    a.set_ylim(0, 112)
    a.set(
        xlabel="offered load",
        ylabel="share of median time (%)",
        title=f"Where the median request spends its time — {pol}",
    )
    a.legend(fontsize=8, loc="center left")
    out = config.FIGURES_DIR / f"serving_sweep_{device}.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def controller_real_panels(device: str) -> str:
    """Phase 5 controller evaluation on identical seeded traces, real server (MEASURED)."""
    df = pd.read_csv(config.MEASURED_DIR / "controller_eval_real.csv")
    pols = list(dict.fromkeys(df.policy))
    colors = dict(zip(pols, SERIES6, strict=False))
    tr = list(dict.fromkeys(df.trace))
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f"Batching policies on identical seeded traces — MEASURED real server ({device.upper()}, SLA 100 ms)",
        fontweight="bold",
    )
    w = 0.8 / len(pols)
    for a, col, title in (
        (ax[0, 0], "violation_rate", "Overall SLA violation rate (late + rejected + errors + timeouts)"),
        (ax[0, 1], "p95_ms", "p95 latency of served requests"),
    ):
        for i, pol in enumerate(pols):
            d = df[df.policy == pol].set_index("trace").reindex(tr)
            a.bar(np.arange(len(tr)) + i * w, d[col], w, color=colors[pol], edgecolor="white", linewidth=1, label=pol)
        a.set_xticks(np.arange(len(tr)) + w * (len(pols) - 1) / 2, tr, rotation=20)
        a.set_title(title)
        if col == "p95_ms":
            a.axhline(100, color=INK, lw=1, ls=":")
            a.set_yscale("log")
            a.set_ylabel("ms (log)")
        else:
            a.set_ylabel("fraction of offered requests")
        a.legend(fontsize=8)
    a = ax[1, 0]
    for pol in pols:
        d = df[df.policy == pol]
        a.scatter(
            d.rejected_frac * 100, d.goodput_rps, s=60, color=colors[pol], edgecolor="white", linewidth=1.5, label=pol
        )
    a.set(
        xlabel="rejected (% of offered)",
        ylabel="goodput (req/s served within SLA)",
        title="Goodput vs rejection rate (one point per trace)",
    )
    a.legend(fontsize=8)
    a = ax[1, 1]
    ov = [t for t in ("steady_110", "bursty_heavy", "degraded") if t in tr]
    sub = df[df.trace.isin(ov)]
    labels = [f"{t}\n{p}" for t in ov for p in pols if not sub[(sub.trace == t) & (sub.policy == p)].empty]
    rows = [
        sub[(sub.trace == t) & (sub.policy == p)].iloc[0]
        for t in ov
        for p in pols
        if not sub[(sub.trace == t) & (sub.policy == p)].empty
    ]
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    for col, lab, c in (
        ("rejected_frac", "rejected (503)", BLUE),
        ("late_frac", "served late (> SLA)", ORANGE),
        ("timeout_frac", "timed out (5 s)", YELLOW),
        ("error_frac", "errors", MAGENTA),
    ):
        y = np.array([r[col] for r in rows])
        a.bar(x, y, bottom=bottom, color=c, edgecolor="white", linewidth=1, label=lab)
        bottom += y
    a.set_xticks(x, labels, rotation=90, fontsize=7)
    a.set(ylabel="fraction of offered requests", title="What the SLA violations are made of (overload traces)")
    a.legend(fontsize=8)
    out = config.FIGURES_DIR / f"serving_controller_{device}.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def hybrid_cpu_panel(device: str) -> str:
    """Pinned (P-cores) vs unpinned server: in-server execution time ratio and p95 (MEASURED)."""
    core = json.loads((config.MEASURED_DIR / "core_type_check.json").read_text())
    frames = []
    for tag, lab in (("", "pinned to P-cores"), ("_unpinned", "unpinned (Windows scheduler)")):
        f = config.MEASURED_DIR / f"model_validation{tag}.csv"
        if f.exists():
            d = pd.read_csv(f)
            d["setup"] = lab
            frames.append(d)
    mv = pd.concat(frames)
    pols = list(dict.fromkeys(mv.policy))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("Hybrid CPU effect — MEASURED (i5-12500H: 4 P-cores + 8 E-cores)", fontweight="bold")
    a = ax[0]
    names = list(core["results"])
    vals = [core["results"][n]["median_ms"] for n in names]
    a.bar(range(len(names)), vals, color=[BLUE, ORANGE, AQUA][: len(names)], edgecolor="white", linewidth=2, width=0.6)
    for i, v in enumerate(vals):
        a.text(i, v + 1, f"{v:.1f} ms", ha="center", color=INK)
    a.set_xticks(range(len(names)), [n.replace("_", " ") for n in names])
    a.set(ylabel=f"median batch time, b={core['batch_size']} (ms)", title="Same batch, pinned to each CPU half")
    styles = {"pinned to P-cores": "-", "unpinned (Windows scheduler)": ":"}
    colors = dict(zip(pols, SERIES, strict=False))
    for col, a, title, ylab in (
        ("inserver_exec_ratio", ax[1], "In-server exec time / offline profile", "ratio (1 = offline)"),
        ("meas_client_p95", ax[2], "Client p95 latency (white = failed a validity gate)", "ms (log)"),
    ):
        for (setup, pol), d in mv.groupby(["setup", "policy"]):
            d = d.sort_values("load")
            a.plot(d.load * 100, d[col], styles[setup], marker="o", color=colors[pol], label=f"{pol}, {setup}")
            iv = d[~d.valid]
            if len(iv):
                a.plot(iv.load * 100, iv[col], "o", ms=11, mfc="white", color=colors[pol])
        a.set(xlabel="offered load (% of offline capacity)", ylabel=ylab, title=title)
        if col == "meas_client_p95":
            a.set_yscale("log")
            a.axhline(100, color=INK, lw=1, ls="--")
        else:
            a.axhline(1.0, color=INK2, lw=1)
        a.legend(fontsize=7)
    out = config.FIGURES_DIR / f"serving_hybrid_cpu_{device}.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return str(out)


COST_LABELS = {
    "b1_w0": "no batching (b1)",
    "b32_w10": "original b32 / 10 ms",
    "b24_w0": "knee b24 / 0 ms",
    "b8_w5": "b8 / 5 ms",
}


def _cost_label(key: str) -> str:
    if key in COST_LABELS:
        return COST_LABELS[key]
    b, w = key[1:].split("_w")
    return f"b{b} / {w} ms"


def cost_pareto(device: str) -> str:
    """ESTIMATED monthly cost vs estimated p95 at the operating load, per SLA, at the demand scenario."""
    d = pd.read_csv(config.DATA_DIR / "estimated" / "cost_sizing.csv")
    summ = json.loads((config.DATA_DIR / "estimated" / "cost_summary.json").read_text())
    slas = sorted(d["sla_ms"].unique())
    fig, axes = plt.subplots(1, len(slas), figsize=(5.0 * len(slas), 4.4), sharey=True)
    for ax, sla in zip(np.atleast_1d(axes), slas, strict=True):
        s = d[(d["sla_ms"] == sla) & d["feasible"]].copy()
        s["k"] = s["monthly_usd"] / 1000
        ax.scatter(s["k"], s["p95_ms"], s=36, facecolors="none", edgecolors=INK2, linewidths=1, label="feasible config")
        f = s[s["pareto"] == True].sort_values("k")  # noqa: E712
        ax.plot(f["k"], f["p95_ms"], "-o", color=BLUE, ms=7, mec="white", mew=1.5, label="Pareto frontier", zorder=3)
        for key, col, mk in (("b1_w0", ORANGE, "s"), ("b32_w10", YELLOW, "D")):
            r = s[s["config"] == key]
            if len(r):
                ax.scatter(
                    r["k"],
                    r["p95_ms"],
                    s=60,
                    marker=mk,
                    color=col,
                    edgecolors="white",
                    zorder=4,
                    label=_cost_label(key),
                )
        rec = summ["recommendations"][str(int(sla))]
        seen = {}
        for name, short in (("cost_optimized", "cost"), ("balanced", "balanced"), ("latency_optimized", "latency")):
            if name in rec:
                seen.setdefault(rec[name]["config"], []).append(short)
        for key, names in seen.items():
            r = s[s["config"] == key].iloc[0]
            ax.annotate(
                f"{_cost_label(key)}\n({', '.join(names)})",
                (r["k"], r["p95_ms"]),
                xytext=(8, 6),
                textcoords="offset points",
                fontsize=8,
                color=INK,
            )
        ax.set_title(f"SLA {int(sla)} ms")
        ax.set_xlabel("monthly cost, $k (ESTIMATED)")
    np.atleast_1d(axes)[0].set_ylabel("estimated p95 at operating load, ms")
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="upper right")
    dem = summ["demand_rps"]
    inst = summ["pricing"][summ["defaults"]["instance"]]
    fig.suptitle(
        f"Cost vs latency at {dem:,.0f} req/s - {inst['provider']} {inst['type']} on-demand, "
        f"{summ['defaults']['replicas_per_host']} replicas/host "
        f"(capacity SIMULATED from laptop measurements; cost ESTIMATED)",
        fontsize=10,
    )
    out = config.FIGURES_DIR / f"cost_pareto_{device}.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def cost_overview(device: str) -> str:
    est = config.DATA_DIR / "estimated"
    d = pd.read_csv(est / "cost_sizing.csv")
    sens = pd.read_csv(est / "cost_sensitivity.csv")
    summ = json.loads((est / "cost_summary.json").read_text())
    rec = summ["recommendations"]["100"]
    dem = summ["demand_rps"]
    inst = summ["pricing"][summ["defaults"]["instance"]]
    keys = list(dict.fromkeys(["b1_w0", "b32_w10", "b24_w0", "b8_w5"] + [v["config"] for v in rec.values()]))
    colors = {k: SERIES6[i % len(SERIES6)] for i, k in enumerate(keys)}
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.6))

    # (a) monthly cost comparison, SLA 100, with the capacity-band range
    a = ax[0, 0]
    s = d[(d["sla_ms"] == 100) & d["config"].isin(keys)].set_index("config").loc[keys]
    y = np.arange(len(keys))[::-1]
    a.barh(y, s["monthly_usd"] / 1000, color=[colors[k] for k in keys], height=0.6)
    lo, hi = s["monthly_usd_optimistic"] / 1000, s["monthly_usd"] / 1000
    a.hlines(y, lo, hi, color=INK, lw=1.2)
    a.scatter(lo, y, marker="|", s=80, color=INK, label="optimistic band (uncorrected simulator)")
    for yi, k in zip(y, keys, strict=True):
        a.text(hi[k] + 0.2, yi, f"${hi[k]:,.1f}k  ({int(s.loc[k, 'hosts'])} hosts)", va="center", fontsize=8, color=INK)
    a.set_yticks(y, [_cost_label(k) for k in keys])
    a.set_xlabel("monthly cost, $k (conservative band; ESTIMATED)")
    a.set_title(f"Monthly cost at {dem:,.0f} req/s, SLA 100 ms")
    a.set_xlim(0, hi.max() * 1.35)
    a.legend(fontsize=8, loc="lower right")

    # (b) replicas vs demand
    b = ax[0, 1]
    dm = sens[(sens["factor"] == "demand_rps") & sens["feasible"]]
    for k in keys:
        r = dm[dm["config"] == k].sort_values("demand_rps")
        if len(r):
            b.plot(r["demand_rps"], r["replicas"], "-o", ms=4, color=colors[k], label=_cost_label(k))
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("demand, req/s (log)")
    b.set_ylabel("replicas needed (log)")
    b.set_title("Required replicas vs demand (SLA 100 ms)")
    b.legend(fontsize=8)

    # (c) savings vs baselines
    c = ax[1, 0]
    names = [n for n in ("cost_optimized", "balanced", "latency_optimized") if n in rec]
    base = (("no_batching", "vs no batching", ORANGE), ("original_baseline_b32_w10", "vs original b32 / 10 ms", YELLOW))
    width = 0.38
    for j, (bk, lab, col) in enumerate(base):
        vals = [100 * (rec[n]["savings"][bk] or {}).get("saving_frac", np.nan) for n in names]
        xs = np.arange(len(names)) + (j - 0.5) * width
        c.bar(xs, vals, width=width * 0.95, color=col, label=lab)
        for x, v in zip(xs, vals, strict=True):
            c.text(x, v + (0.6 if v >= 0 else -2.2), f"{v:.1f}%", ha="center", fontsize=8, color=INK)
    c.axhline(0, color=INK2, lw=0.8)
    c.set_xticks(np.arange(len(names)), [f"{n.replace('_', ' ')}\n{_cost_label(rec[n]['config'])}" for n in names])
    c.set_ylabel("estimated monthly saving, %")
    c.set_title("Estimated savings vs baselines (SLA 100 ms, same price and rules)")
    c.legend(fontsize=8)

    # (d) sensitivity to service-time slowdown
    e = ax[1, 1]
    sd = sens[(sens["factor"] == "slowdown") & sens["feasible"]].copy()
    sd["value"] = sd["value"].astype(float)
    for k in keys:
        r = sd[sd["config"] == k].sort_values("value")
        if len(r):
            e.plot(r["value"], r["monthly_usd"] / 1000, "-o", ms=4, color=colors[k], label=_cost_label(k))
    cheapest = sd.groupby("value")["monthly_usd"].min() / 1000
    e.plot(cheapest.index, cheapest.values, ":", color=INK, lw=1.5, label="cheapest of all configs")
    e.set_xlabel("service-time slowdown vs laptop in-server (x)")
    e.set_ylabel("monthly cost, $k (ESTIMATED)")
    e.set_title(f"Sensitivity: slower hardware (SLA 100 ms, {dem:,.0f} req/s)")
    e.legend(fontsize=8)
    fig.suptitle(
        "Phase 6 cost model - capacity SIMULATED on MEASURED laptop service times; costs ESTIMATED "
        f"({inst['provider']} {inst['type']} on-demand ${inst['hourly_usd']}/h, "
        f"{summ['defaults']['replicas_per_host']} replicas/host, "
        f"{100 * summ['defaults']['contention_derate']:.0f} % assumed throughput loss per co-hosted replica)",
        fontsize=10,
    )
    fig.tight_layout()
    out = config.FIGURES_DIR / f"cost_overview_{device}.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--only", choices=["measured", "simulated", "ml", "serving", "cost"], default=None)
    a = p.parse_args()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    if a.only in (None, "measured"):
        jobs += [batch_curve, roofline_plot]
    if a.only in (None, "simulated"):
        jobs += [simulation_panels]
    if a.only in (None, "ml"):
        jobs += [ml_panels]
    if a.only in (None, "serving"):
        jobs += [serving_panels, hybrid_cpu_panel, controller_real_panels]
    if a.only in (None, "cost"):
        jobs += [cost_pareto, cost_overview]
    for job in jobs:
        print(f"wrote {job(a.device)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
