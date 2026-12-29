"""Appendix data-analysis figures, drawn from the raw C-MAPSS files.

Redraws the analyses of notebooks/01_eda_cmapss.ipynb in the paper's palette.
Run from the repo root:  python TMLR/figures/make_eda_figures.py  (needs matplotlib)
"""
from __future__ import annotations

import importlib.util
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from palette import BAD, COOL, FAINT, INK, MUTED, PAPER, PHI, PHI_LIGHT, PHI_MID, PSI, SIG_A, SIG_B, TINT  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATA = REPO / "Dataset" / "CMAPSS_NASA"
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
NAMES = ["T2", "T24", "T30", "T50", "P2", "P15", "P30", "Nf", "Nc", "epr", "Ps30", "phi", "NRf", "NRc",
         "BPR", "farB", "htBleed", "Nf_dmd", "PCNfR_dmd", "W31", "W32"]
DIVERGING = LinearSegmentedColormap.from_list("warm", [COOL, PAPER, BAD])

_spec = importlib.util.spec_from_file_location("constants", REPO / "src/fl_aircraft/data/constants.py")
_constants = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_constants)
DROPPED = _constants.CONSTANT_SENSORS_PER_SUBSET
# Columns of a raw file: unit, cycle, three operating settings, 21 sensors.
TRAIN = {s: np.loadtxt(DATA / f"train_{s}.txt") for s in SUBSETS}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED})


def units(subset):
    d = TRAIN[subset]
    return [d[d[:, 0] == u] for u in np.unique(d[:, 0])]


def raw_rul(subset):
    return np.concatenate([u[:, 1].max() - u[:, 1] for u in units(subset)])


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png", dpi=250)
    plt.close(fig)


def title(ax, text):
    ax.set_title(text, fontsize=7.5, loc="left")


def overview():
    fig = plt.figure(figsize=(16.5 / 2.54, 8.6 / 2.54), layout="constrained")
    grid = fig.add_gridspec(2, 4)
    top = [fig.add_subplot(grid[0, 0])]
    top += [fig.add_subplot(grid[0, i], sharey=top[0]) for i in range(1, 4)]
    for ax, s, letter in zip(top, SUBSETS, "abcd"):
        life = np.array([u[:, 1].max() for u in units(s)])
        ax.hist(life, bins=np.arange(120, 561, 20), color=PHI_MID, edgecolor="white", linewidth=0.4)
        ax.axvline(life.mean(), color=BAD, lw=1, ls="--")
        ax.set_xlabel("engine life (cycles)")
        title(ax, f"({letter}) {s}, n = {len(life)}")
        ax.text(0.97, 0.9, f"mean {life.mean():.0f}", transform=ax.transAxes, ha="right", color=BAD, fontsize=6.5)
        print(f"{s}: {len(life)} engines, mean life {life.mean():.0f}, range {life.min():.0f}-{life.max():.0f}")
    top[0].set_ylabel("engines")

    ax = fig.add_subplot(grid[1, :2])
    rul = np.concatenate([raw_rul("FD001"), raw_rul("FD003")])
    bins = np.arange(0, 530, 12.5)
    ax.hist(rul, bins=bins, color=PHI_LIGHT, label="raw RUL")
    ax.hist(np.minimum(rul, 125), bins=bins, histtype="step", color=INK, lw=0.9, label="capped at 125")
    ax.axvspan(0, 30, color=BAD, alpha=0.12, lw=0)
    ax.text(15, 0.62, "failure-imminent", transform=ax.get_xaxis_transform(), rotation=90, ha="center",
            va="center", fontsize=5.8, color=BAD)
    ax.set_yscale("log")
    ax.set(xlabel="RUL label (cycles)", ylabel="training rows (log)", xlim=(0, 400))
    ax.legend(frameon=False, fontsize=6)
    title(ax, "(e) The RUL target, FD001 + FD003")

    ax = fig.add_subplot(grid[1, 2:])
    share = [100 * np.mean(raw_rul(s) <= 30) for s in SUBSETS]
    bars = ax.bar(SUBSETS, share, color=[PHI_MID, PHI_LIGHT, PHI, PSI], width=0.6)
    ax.bar_label(bars, fmt="%.1f%%", fontsize=6.5, padding=1)
    ax.set(ylabel="rows with RUL $\\leq$ 30 (%)", ylim=(0, 18))
    title(ax, "(f) Failure-imminent rows are rare")
    print("failure-imminent share:", [round(v, 2) for v in share])
    save(fig, "fig_a1_data")


def sensors():
    fig = plt.figure(figsize=(16.5 / 2.54, 10.4 / 2.54), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[0.26, 1])
    ax = fig.add_subplot(grid[0, :])
    used = np.array([[0 if i in DROPPED[s] else 1 for i in range(1, 22)] for s in SUBSETS])
    ax.imshow(used, cmap=LinearSegmentedColormap.from_list("used", [TINT, PHI]), aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(21), NAMES, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(4), [f"{s} ({int(row.sum())})" for s, row in zip(SUBSETS, used)], fontsize=6.5)
    ax.set_xticks(np.arange(-0.5, 21), minor=True)
    ax.set_yticks(np.arange(-0.5, 4), minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    title(ax, "(a) Sensors used (filled) and dropped as uninformative, with the number used")

    keep = [i for i in range(1, 22) if i not in DROPPED["FD001"]]
    corr = {}
    for s in ("FD001", "FD003"):
        corr[s] = np.corrcoef(TRAIN[s][:, [4 + i for i in keep]].T)
    panels = [("(b) Correlation, FD001", corr["FD001"], 1), ("(c) Correlation, FD003", corr["FD003"], 1),
              ("(d) FD003 minus FD001", corr["FD003"] - corr["FD001"], 1)]
    labels = [NAMES[i - 1] for i in keep]
    maps = []
    for k, (name, m, lim) in enumerate(panels):
        ax = fig.add_subplot(grid[1, k])
        maps.append(ax)
        im = ax.imshow(m, cmap=DIVERGING, vmin=-lim, vmax=lim)
        ax.set_xticks(range(len(keep)), labels, rotation=90, fontsize=5.2)
        ax.set_yticks(range(len(keep)), labels if k == 0 else [""] * len(keep), fontsize=5.2)
        ax.tick_params(length=0)
        title(ax, name)
    bar = fig.colorbar(im, ax=maps, shrink=0.7, pad=0.01, aspect=25)
    bar.ax.tick_params(labelsize=5.5, length=2)
    bar.outline.set_linewidth(0.4)
    diff = np.abs(corr["FD003"] - corr["FD001"]).mean(axis=1)
    print("largest mean correlation change:", [(labels[i], round(float(diff[i]), 2)) for i in np.argsort(diff)[::-1][:6]])
    save(fig, "fig_a2_sensors")


def conditions():
    d = np.vstack([TRAIN["FD002"], TRAIN["FD004"]])
    condition = np.round(d[:, 2]).astype(int)
    t30 = d[:, 4 + 3]
    together = (t30 - t30.mean()) / t30.std()
    within = np.empty_like(t30)
    for c in np.unique(condition):
        rows = condition == c
        within[rows] = (t30[rows] - t30[rows].mean()) / t30[rows].std()
    engine = np.where(TRAIN["FD002"][:, 0] == 54)[0]  # rows of FD002 come first in d
    cycle = d[engine, 1]

    fig, axes = plt.subplots(1, 4, figsize=(16.5 / 2.54, 4.6 / 2.54), layout="constrained",
                             gridspec_kw={"width_ratios": [0.85, 1, 1, 1]})
    a, b, c, e = axes
    for k, value in enumerate(np.unique(condition)):
        rows = condition == value
        a.scatter(d[rows, 2].mean(), d[rows, 3].mean(), s=28, color=[SIG_A, SIG_B, PSI, BAD, COOL, PHI_MID][k])
    a.set(xlabel="setting 1 (altitude)", ylabel="setting 2 (Mach)", xlim=(-4, 46), ylim=(-0.08, 0.95))
    title(a, "(a) Six flight conditions")
    b.plot(cycle, t30[engine], color=PHI, lw=0.7)
    b.set(xlabel="cycle", ylabel="T30 (raw)")
    title(b, "(b) One engine, raw")
    for ax, z, name in ((c, together, "(c) All conditions"), (e, within, "(d) Per condition")):
        ax.axhspan(z.min(), z.max(), color=TINT, lw=0)
        ax.plot(cycle, z[engine], color=PHI, lw=0.7)
        ax.axhline(-3.5, color=BAD, lw=1, ls="--")
        ax.text(0.03, -3.3, "trigger $-3.5$", transform=ax.get_yaxis_transform(), color=BAD, fontsize=5.8)
        ax.set(xlabel="cycle", ylim=(-4.3, 4.8))
        title(ax, name)
        print(f"{name}: T30 range {z.min():.2f} to {z.max():.2f}")
    c.set_ylabel("T30 (standardized)")
    for ax in axes:
        ax.yaxis.label.set_color(INK)
        ax.spines["left"].set_color(FAINT)
    save(fig, "fig_a3_conditions")


if __name__ == "__main__":
    overview()
    sensors()
    conditions()
