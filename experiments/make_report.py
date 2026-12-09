"""Figures, tables and a numeric summary from results/*.json.

Writes docs/figures/*.png, docs/results_tables.md and results/summary.json.
Every number quoted in the README and technical note comes from these files.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from controlits.models import PAPER_LABELS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"

MARKERS = {"diff_x": "s", "diff_x_t": "^", "diff_x_spline": "D", "cits_fe_spline": "v", "did_fe_t": "x", "ctrl_cov_t": "P"}
KEY = ["cits_fe_t", "cits_fe_spline", "did_fe", "did_fe_t", "diff_x", "diff_x_t", "diff_x_spline", "ctrl_cov_t", "its_t"]
COLORS = {
    "cits_fe_t": "#1b4f72",
    "cits_fe_spline": "#5dade2",
    "did_fe": "#7d3c98",
    "did_fe_t": "#c39bd3",
    "diff_x": "#1e8449",
    "diff_x_t": "#52be80",
    "diff_x_spline": "#0b5345",
    "ctrl_cov_t": "#b9770e",
    "its_t": "#922b21",
    "cits_fgls_t": "#e67e22",
    "diff_spline": "#17a589",
}


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def cell_index(cells):
    return {(c["label"], c["n"]): c for c in cells}


def fig_grid(grid):
    idx = cell_index(grid["cells"])
    ns = grid["meta"]["ns"]
    panels = [
        ("homo/parallel/rho0", "Homoscedastic, parallel"),
        ("homo/unparallel/rho0", "Homoscedastic, unparallel"),
        ("het_int/parallel/rho0", "Heteroscedastic, parallel"),
        ("het_int/unparallel/rho0", "Heteroscedastic, unparallel"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.8), sharex=True)
    for j, (lab, title) in enumerate(panels):
        for m in KEY:
            b = [abs(idx[(lab, n)]["methods"][m]["bias"]) for n in ns]
            c = [idx[(lab, n)]["methods"][m]["coverage"] for n in ns]
            mk = MARKERS.get(m, "o")
            axes[0, j].plot(ns, b, marker=mk, ms=4, color=COLORS[m], label=PAPER_LABELS[m])
            axes[1, j].plot(ns, c, marker=mk, ms=4, color=COLORS[m])
        axes[0, j].set_yscale("log")
        axes[0, j].set_title(title, fontsize=10)
        axes[1, j].axhline(0.95, color="grey", lw=0.8, ls="--")
        axes[1, j].set_ylim(0, 1.02)
        tidy_x(axes[0, j], ns)
        tidy_x(axes[1, j], ns)
        axes[1, j].set_xlabel("time points per series")
    axes[0, 0].set_ylabel("|bias| (true effect 2)")
    axes[1, 0].set_ylabel("95% CI coverage")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle("Independent errors, 1,000 repetitions per point", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "bias_coverage_independent.png", dpi=150)
    plt.close(fig)


def fig_extensions(grid, irr, nw, irr2=None):
    ns = grid["meta"]["ns"]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    # (a, b) irregular trends
    for ax, res, lab, title in (
        (axes[0], irr, "homo/irregular/rho0", "(a) sin(3 pi u) control trend (pre-specified): |bias|"),
        (axes[1], irr2, "homo/irregular/rho0/freq2.5", "(b) sin(2.5 pi u) control trend (post hoc): |bias|"),
    ):
        if not res:
            continue
        idx = cell_index(res["cells"])
        for m in ["cits_fe_t", "cits_fgls_t", "did_fe", "diff_x_t", "diff_x_spline", "diff_spline"]:
            ax.plot(
                ns,
                [abs(idx[(lab, n)]["methods"][m]["bias"]) for n in ns],
                marker="o",
                ms=3,
                color=COLORS.get(m, "#555555"),
                label=PAPER_LABELS[m],
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    axes = [axes[0], axes[2], axes[3]]
    # (b) Newey-West under AR(1)
    if nw:
        for key, ls in (("default", "-"), ("nw", "--")):
            idx = cell_index(nw["runs"][key])
            for m in ["diff_x", "diff_x_spline"]:
                axes[1].plot(
                    ns,
                    [idx[("homo/parallel/rho0.7", n)]["methods"][m]["coverage"] for n in ns],
                    ls=ls,
                    marker="o",
                    ms=3,
                    color=COLORS[m],
                    label=f"{PAPER_LABELS[m]} {'Newey-West' if key == 'nw' else 'OLS SE'}",
                )
        axes[1].axhline(0.95, color="grey", lw=0.8, ls=":")
        axes[1].set_xscale("log")
        axes[1].set_ylim(0, 1.02)
        axes[1].set_title("(c) AR(1) errors, homoscedastic, parallel: coverage", fontsize=10)
        axes[1].legend(fontsize=7)
    # (c) pre-trend test power
    idx = cell_index(grid["cells"])
    for lab, col in (
        ("homo/unparallel/rho0", "#1b4f72"),
        ("het_int/unparallel/rho0", "#922b21"),
        ("het_ctl/unparallel/rho0", "#b9770e"),
        ("homo/parallel/rho0", "#7f8c8d"),
    ):
        axes[2].plot(ns, [idx[(lab, n)]["pretrend_reject_rate"] for n in ns], marker="o", ms=3, color=col, label=lab)
    axes[2].set_xscale("log")
    axes[2].set_ylim(0, 1.02)
    axes[2].set_title("(d) Pre-trend test: rejection rate", fontsize=10)
    axes[2].legend(fontsize=7)
    for ax in fig.axes:
        tidy_x(ax, ns)
        ax.set_xlabel("time points per series")
    fig.tight_layout()
    fig.savefig(FIG / "extensions.png", dpi=150)
    plt.close(fig)


def tidy_x(ax, ns):
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns], rotation=90, fontsize=7)


def fmt(v, p=3):
    return f"{v:.{p}f}"


def table(cells, labels, ns, methods, title):
    idx = cell_index(cells)
    lines = [f"### {title}", ""]
    for lab in labels:
        lines.append(f"**{lab}**")
        lines.append("")
        hdr = "| formulation | " + " | ".join(f"n={n} bias (MCSE) / cov" for n in ns) + " |"
        lines.append(hdr)
        lines.append("|" + "---|" * (len(ns) + 1))
        for m in methods:
            row = [PAPER_LABELS[m]]
            for n in ns:
                r = idx[(lab, n)]["methods"].get(m)
                row.append("-" if r is None else f"{fmt(r['bias'])} ({fmt(r['mcse_bias'])}) / {r['coverage']:.1%}")
            lines.append("| " + " | ".join(row) + " |")
        pre = " / ".join(f"n={n}: {idx[(lab, n)]['pretrend_reject_rate']:.1%}" for n in ns)
        lines.append("")
        lines.append(f"Pre-trend test rejection: {pre}")
        lines.append("")
    return lines


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    grid = load("paper_grid.json")
    irr = load("irregular.json")
    kn = load("ext_knots.json")
    nw = load("ext_newey_west.json")
    po = load("ext_poisson.json")
    fig_grid(grid)
    irr2 = load("irregular_freq2p5.json")
    fk = load("ext_fixed_knots.json")
    fig_extensions(grid, irr, nw, irr2)
    show = [24, 72, 312]
    methods = list(grid["cells"][0]["methods"])
    lines = [
        "# Results tables (generated by experiments/make_report.py)",
        "",
        f"Repetitions per cell: {grid['meta']['reps']}. Bias = mean estimate minus true effect (2); cov = coverage of 95% CIs.",
        "",
    ]
    labels = sorted({c["label"] for c in grid["cells"]}, key=lambda s: (s.split("/")[2], s.split("/")[1], s.split("/")[0]))
    lines += table(grid["cells"], labels, show, methods, "Paper grid (12 scenarios)")
    if irr:
        lines += table(irr["cells"], sorted({c["label"] for c in irr["cells"]}), show, methods, "Irregular control-only trend")
    if irr2:
        lines += table(
            irr2["cells"],
            sorted({c["label"] for c in irr2["cells"]}),
            show,
            methods,
            "Irregular control-only trend, sin(2.5 pi u) (post hoc)",
        )
    if po:
        lines += table(
            po["cells"], sorted({c["label"] for c in po["cells"]}), show, methods, "Extension: Poisson counts (White SEs)"
        )
    summary = {"reps": grid["meta"]["reps"]}
    if fk:
        gi0 = cell_index(grid["cells"])
        lines += [
            "### Extension: fixed knot number vs AIC-selected (3-5) knots, independent errors",
            "",
            "| scenario | n | method | coverage AIC | coverage 3 knots | coverage 5 knots "
            "| SE ratio AIC | SE ratio 3 | SE ratio 5 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        k3 = cell_index(fk["runs"]["knots3"])
        k5 = cell_index(fk["runs"]["knots5"])
        fks = {}
        for key in sorted(k3):
            for m in k3[key]["methods"]:
                base = gi0.get(key, {}).get("methods", {}).get(m) if key in gi0 else None
                if base is None and irr:
                    base = cell_index(irr["cells"]).get(key, {}).get("methods", {}).get(m)
                r3, r5 = k3[key]["methods"][m], k5[key]["methods"][m]
                if key[1] in show:
                    lines.append(
                        f"| {key[0]} | {key[1]} | {PAPER_LABELS[m]} | {base['coverage']:.1%} | "
                        f"{r3['coverage']:.1%} | {r5['coverage']:.1%} | "
                        f"{base['se_ratio']:.2f} | {r3['se_ratio']:.2f} | {r5['se_ratio']:.2f} |"
                    )
                fks[f"{key[0]}|{key[1]}|{m}"] = {
                    "cov_aic": base["coverage"],
                    "cov_k3": r3["coverage"],
                    "cov_k5": r5["coverage"],
                    "ratio_aic": base["se_ratio"],
                    "ratio_k3": r3["se_ratio"],
                    "ratio_k5": r5["se_ratio"],
                    "bias_aic": base["bias"],
                    "bias_k3": r3["bias"],
                    "bias_k5": r5["bias"],
                }
        summary["fixed_knots"] = fks
        lines.append("")
        lines.append(
            "Note: the AIC column for the irregular scenarios comes from results/irregular.json (different seeds); "
            "for the paper-grid scenarios the same simulated datasets are used (paired)."
        )
        lines.append("")
    if kn:
        lines += [
            "### Extension: knot placement",
            "",
            "| run | scenario | n | method | bias | coverage |",
            "|---|---|---|---|---|---|",
        ]
        ks = {}
        for run, cells in kn["runs"].items():
            for c in cells:
                for m, r in c["methods"].items():
                    lines.append(
                        f"| {run} | {c['label']} | {c['n']} | {PAPER_LABELS[m]} | {fmt(r['bias'])} | {r['coverage']:.1%} |"
                    )
                    ks[f"{run}|{c['label']}|{c['n']}|{m}"] = {
                        "bias": r["bias"],
                        "coverage": r["coverage"],
                        "mcse_coverage": r["mcse_coverage"],
                    }
        summary["knots"] = ks
        lines.append("")
    if nw:
        lines += [
            "### Extension: Newey-West SEs for the ITS of the difference (AR(1) errors, rho 0.7)",
            "",
            "| scenario | n | method | coverage OLS/White SE | coverage Newey-West | SE ratio OLS/White | SE ratio NW |",
            "|---|---|---|---|---|---|---|",
        ]
        a = cell_index(nw["runs"]["default"])
        b = cell_index(nw["runs"]["nw"])
        nws = {}
        for key in sorted(a):
            for m in a[key]["methods"]:
                ra, rb = a[key]["methods"][m], b[key]["methods"][m]
                if key[1] in show:
                    lines.append(
                        f"| {key[0]} | {key[1]} | {PAPER_LABELS[m]} | {ra['coverage']:.1%} | {rb['coverage']:.1%} | "
                        f"{ra['se_ratio']:.2f} | {rb['se_ratio']:.2f} |"
                    )
                nws[f"{key[0]}|{key[1]}|{m}"] = {
                    "cov_default": ra["coverage"],
                    "cov_nw": rb["coverage"],
                    "ratio_default": ra["se_ratio"],
                    "ratio_nw": rb["se_ratio"],
                }
        summary["newey_west"] = nws
        lines.append("")
    (ROOT / "docs" / "results_tables.md").write_text("\n".join(lines) + "\n")
    gi = cell_index(grid["cells"])
    summary["grid"] = {
        f"{k[0]}|{k[1]}": {
            m: {kk: v[kk] for kk in ("bias", "mcse_bias", "coverage", "se_ratio", "rmse")} for m, v in c["methods"].items()
        }
        | {"pretrend": c["pretrend_reject_rate"]}
        for k, c in gi.items()
    }
    if irr:
        summary["irregular"] = {
            f"{c['label']}|{c['n']}": {m: {kk: v[kk] for kk in ("bias", "coverage", "se_ratio")} for m, v in c["methods"].items()}
            for c in irr["cells"]
        }
    if irr2:
        summary["irregular_freq2p5"] = {
            f"{c['label']}|{c['n']}": {m: {kk: v[kk] for kk in ("bias", "coverage", "se_ratio")} for m, v in c["methods"].items()}
            for c in irr2["cells"]
        }
    if po:
        summary["poisson"] = {
            f"{c['label']}|{c['n']}": {m: {kk: v[kk] for kk in ("bias", "coverage", "se_ratio")} for m, v in c["methods"].items()}
            for c in po["cells"]
        }
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))
    print("report written")


if __name__ == "__main__":
    main()
