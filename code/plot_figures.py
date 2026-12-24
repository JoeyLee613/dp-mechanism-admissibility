# -*- coding: utf-8 -*-
"""Generate English-labelled figures for the JISA manuscript from the
objective-data tables in results/tables/*.md.

Output: results/figures/*.pdf (vector) and *.png (preview).
Every number is parsed from the Chinese data tables; nothing is re-derived.
"""
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "results/tables")
OUT = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT, exist_ok=True)

rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.6,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

C_LAP = "#1f77b4"
C_GAU = "#d62728"
C_DG = "#2ca02c"
C_SK = "#9467bd"
C_TRL = "#ff7f0e"


def read_md_table(fname):
    """Return (header, rows) of the first markdown table in fname."""
    path = os.path.join(DATA, fname)
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    header, rows = None, []
    for ln in lines:
        s = ln.strip()
        if not s.startswith("|"):
            if header is not None and rows:
                break
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if set(cells[0]) <= set("-: "):  # separator row
            continue
        rows.append(cells)
    return header, rows


def fnum(s):
    s = s.replace("%", "").replace(",", "").strip()
    return float(s)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1
def fig1():
    h, rows = read_md_table("01_variance.md")
    eps = np.array([fnum(r[0]) for r in rows])
    var = {k: np.array([fnum(r[i]) for r in rows]) for i, k in
           zip(range(1, 6), ["Laplace", "Gaussian", "Discrete Gaussian", "Skellam", "Truncated Laplace"])}
    util = {k: np.array([fnum(r[i]) for r in rows]) for i, k in
            zip(range(6, 11), ["Laplace", "Gaussian", "Discrete Gaussian", "Skellam", "Truncated Laplace"])}
    col = {"Laplace": C_LAP, "Gaussian": C_GAU, "Discrete Gaussian": C_DG,
           "Skellam": C_SK, "Truncated Laplace": C_TRL}
    lab = {"Laplace": "Laplace", "Gaussian": "Gaussian", "Discrete Gaussian": "Discrete Gaussian",
           "Skellam": "Skellam", "Truncated Laplace": "Truncated Laplace"}

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for k in var:
        ax[0].semilogy(eps, var[k], marker="o", color=col[k], label=lab[k])
    ax[0].set_xlabel(r"Privacy budget $\varepsilon$")
    ax[0].set_ylabel(r"Noise variance")
    ax[0].set_title("(a) Variance of the five mechanisms")
    for k in util:
        ax[1].plot(eps, util[k], marker="o", color=col[k], label=lab[k])
    ax[1].set_xlabel(r"Privacy budget $\varepsilon$")
    ax[1].set_ylabel(r"Expected utility")
    ax[1].set_title(r"(b) Expected utility at $s=2$ ($\hat{C}=1$)")
    ax[1].legend(loc="lower right", fontsize=6.4)
    ax[0].legend(loc="upper right", fontsize=6.4)
    ax[0].axvline(0.674, color="0.5", ls=":", lw=0.8)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig1_variance")


# ---------------------------------------------------------------- Fig 2
def fig2():
    h, rows = read_md_table("30_Bmin_tightness.md")
    eps = np.array([fnum(r[0]) for r in rows])
    bmin = np.array([fnum(r[1]) for r in rows])
    bstar = np.array([fnum(r[2]) for r in rows])
    gap = np.array([fnum(r[3]) for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    ax[0].semilogx(eps, bstar, marker="o", color=C_TRL, label=r"Exact bound $B^*$")
    ax[0].semilogx(eps, bmin, marker="s", color=C_LAP, label=r"Sufficient bound $B_{\min}$")
    ax[0].set_xlabel(r"Privacy budget $\varepsilon$")
    ax[0].set_ylabel("Truncation bound")
    ax[0].set_title("(a) Exact and sufficient bounds")
    ax[0].legend(loc="upper right")
    ax[1].semilogx(eps, gap, marker="o", color="#333333")
    ax[1].set_xlabel(r"Privacy budget $\varepsilon$")
    ax[1].set_ylabel(r"Relative gap $(\%)$")
    ax[1].set_title(r"(b) Conservatism $(B_{\min}-B^*)/B^*$")
    ax[1].axhline(0, color="0.7", lw=0.6)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig2_bounds")


# ---------------------------------------------------------------- Fig 3
def fig3():
    h, rows = read_md_table("02_skellam_comparison.md")
    eps = np.array([fnum(r[0]) for r in rows])
    lam = np.array([fnum(r[1]) for r in rows])
    lam_asym = np.array([fnum(r[2]) for r in rows])
    v_sk = np.array([fnum(r[3]) for r in rows])
    v_lap = np.array([fnum(r[4]) for r in rows])
    v_gau = np.array([fnum(r[5]) for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    ax[0].semilogy(eps, lam, marker="o", color=C_SK, label=r"Event-level $\lambda^*$")
    ax[0].semilogy(eps, lam_asym, marker="^", ls="--", color="0.4", label=r"Asymptotic $1/(4\varepsilon)$")
    ax[0].set_xlabel(r"Privacy budget $\varepsilon$")
    ax[0].set_ylabel(r"Poisson rate $\lambda$")
    ax[0].set_title("(a) Minimal legal rate")
    ax[0].legend(loc="upper right")
    ax[1].semilogy(eps, v_sk, marker="o", color=C_SK, label="Skellam")
    ax[1].semilogy(eps, v_lap, marker="s", color=C_LAP, label="Laplace")
    ax[1].semilogy(eps, v_gau, marker="^", color=C_GAU, label="Gaussian")
    ax[1].set_xlabel(r"Privacy budget $\varepsilon$")
    ax[1].set_ylabel("Noise variance")
    ax[1].set_title("(b) Variance at equal privacy")
    ax[1].legend(loc="upper right")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig3_skellam")


# ---------------------------------------------------------------- Fig 4
def fig4():
    path = os.path.join(DATA, "12_comprehensive.md")
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    # last table in the file: | Policy | avg rank | 95% CI |
    rows = []
    started = False
    for ln in lines:
        s = ln.strip()
        if not s.startswith("|"):
            if started and rows:
                break
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) == 3 and cells[0] == "算法":
            started = True
            continue
        if started and len(cells) == 3 and not set(cells[0]) <= set("-: "):
            row = cells
            rows.append(row)
    names, means, lo, hi = [], [], [], []
    for r in rows:
        names.append(r[0])
        means.append(fnum(r[1]))
        m = re.match(r"\[([^,]+),([^\]]+)\]", r[2])
        lo.append(fnum(m.group(1)))
        hi.append(fnum(m.group(2)))
    means, lo, hi = np.array(means), np.array(lo), np.array(hi)
    order = np.argsort(means)
    names = [names[i] for i in order]
    means, lo, hi = means[order], lo[order], hi[order]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    xerr = np.vstack([means - lo, hi - means])
    ax.barh(y, means, height=0.66, color="#9ecae1", edgecolor="#2b6a99", lw=0.5)
    ax.errorbar(means, y, xerr=xerr, fmt="none", ecolor="#333333", elinewidth=0.9, capsize=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Average rank (lower is better), 95% bootstrap CI")
    ax.set_xlim(0, max(hi) + 0.4)
    ax.set_title("Average rank across the thirteen scenarios")
    fig.tight_layout()
    save(fig, "fig4_rank")


# ---------------------------------------------------------------- Fig 5
def fig5():
    path = os.path.join(DATA, "46_deployment_criterion.md")
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    rows = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("|") and ("gmax" in s or "0.0006" in s or "0.1179" in s or "0.2031" in s):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if len(cells) == 6 and any(ch.isdigit() for ch in cells[1]):
                rows.append(cells)
    acc = [r[5] for r in rows[:3]]
    labels = ["Normal\ncalibration\n(acc. " + acc[0] + ")", "Comm.\nmisconfiguration\n(acc. " + acc[1] + ")",
              r"Skellam $\lambda\times10$" + "\n(acc. " + acc[2] + ")"]
    mean = np.array([fnum(r[1]) for r in rows[:3]])
    std = np.array([fnum(r[2]) for r in rows[:3]])
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.bar(x, mean, yerr=std, width=0.55, color=["#9ecae1", "#fdae6b", "#c7a2d8"],
           edgecolor="0.3", lw=0.5, capsize=3)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.4)
    ax.set_ylabel(r"Mean $g_{\max}$ (30 seeds)")
    ax.set_title("Deployment diagnostic: mean and SD of the maximum calibration gap")
    ax.set_ylim(2e-4, 0.8)
    ax.set_xlim(-0.65, 2.5)
    ax.axhline(0.0021, color="0.35", ls="--", lw=0.8)
    ax.text(-0.6, 0.0021, r"$\tau_1=0.0021$", fontsize=6.6, ha="left", va="bottom")
    ax.axhline(0.1777, color="0.35", ls=":", lw=0.8)
    ax.text(-0.6, 0.1777, r"$\tau_2=0.1777$", fontsize=6.6, ha="left", va="bottom")
    fig.tight_layout()
    save(fig, "fig5_deployment")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    print("figures written to", OUT)
