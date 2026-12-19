"""Static figures for the README (PNG, light background)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

from . import data  # noqa: E402

# Palette: categorical slots in fixed order, plus neutral inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10.5,
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID,
        "axes.linewidth": 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def _pct(ax, axis="both", decimals=0):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=decimals)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)


# ---------------------------------------------------------------------------
# Part I: routing maps
# ---------------------------------------------------------------------------


def _routing_panel(ax, flows: pd.DataFrame, title: str, cost: float, site_load: pd.Series):
    relay = sorted(set(flows["destination"]) & set(data.PLANTS), key=data.PLANTS.index)
    ys_plants = dict(zip(data.PLANTS, np.linspace(1, 0, len(data.PLANTS))))
    ys_sites = dict(zip(data.SITES, [0.85, 0.5, 0.15]))
    relay_pos = {"Morganton": (0.45, 0.80), "Rockhill": (0.45, 0.48)}
    pos = {}
    for p in data.PLANTS:
        pos[p] = relay_pos.get(p, (0.45, ys_plants[p])) if p in relay else (0.0, ys_plants[p])
    for s in data.SITES:
        pos[s] = (1.0, ys_sites[s])

    max_bbl = 90.0
    for _, r in flows.iterrows():
        (x0, y0), (x1, y1) = pos[r.origin], pos[r.destination]
        via = r.destination in data.PLANTS
        color = SERIES[1] if via else SERIES[0]
        lw = 1.2 + 7 * r.barrels / max_bbl
        rad = 0.0
        if via and abs(x1 - x0) < 1e-9:  # plant-to-plant in the same column
            rad = -0.5
        arrow = FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10 + lw,
            linewidth=lw, color=color, alpha=0.9, shrinkA=16, shrinkB=18,
            connectionstyle=f"arc3,rad={rad}", zorder=1, capstyle="round",
        )
        ax.add_patch(arrow)
        # label near the arrow's midpoint, nudged along the line to reduce overlap
        if x0 > 0:  # leaving a relay plant
            t = {"Orangeburg": 0.3, "Florence": 0.62, "Macon": 0.8}[r.destination]
        else:
            t = 0.45 if via else 0.2
        mx, my = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        ax.text(mx, my, f"{r.barrels:.0f}", ha="center", va="center", fontsize=9,
                color=TEXT, zorder=3,
                bbox=dict(boxstyle="round,pad=0.18", fc=SURFACE, ec="none", alpha=0.95))

    for i, p in enumerate(data.PLANTS):
        x, y = pos[p]
        ax.scatter([x], [y], s=150, color=TEXT if p not in relay else SERIES[1],
                   edgecolor=SURFACE, linewidth=2, zorder=4)
        label = f"{p}\n{data.SUPPLY[i]:.0f} bbl"
        if x == 0:
            ax.text(x - 0.04, y, label, ha="right", va="center", fontsize=9.5, color=TEXT,
                    linespacing=1.15, zorder=5)
        else:
            above = p == "Morganton"
            ax.text(x if above else x + 0.035, y + 0.06 if above else y - 0.035,
                    f"via {p}\n({data.SUPPLY[i]:.0f} bbl own)", ha="center" if above else "left",
                    va="bottom" if above else "center", fontsize=9, color=TEXT,
                    linespacing=1.15, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=SERIES[1], lw=1))
    for j, s in enumerate(data.SITES):
        x, y = pos[s]
        ax.scatter([x], [y], s=260, marker="s", color=TEXT, edgecolor=SURFACE, linewidth=2, zorder=4)
        load = site_load[s]
        cap = data.CAPACITY[j]
        note = "full" if abs(load - cap) < 1e-6 else f"{cap - load:.0f} spare"
        ax.text(x + 0.05, y, f"{s}\n{load:.0f} / {cap:.0f} bbl ({note})", ha="left", va="center",
                fontsize=9.5, color=TEXT, linespacing=1.15)

    ax.set_title(f"{title}\n", loc="left", fontsize=12, fontweight="bold", color=TEXT)
    ax.text(0, 1.035, f"${cost:,.0f} per week", transform=ax.transAxes, fontsize=11, color=TEXT_2)
    ax.set_xlim(-0.42, 1.55)
    ax.set_ylim(-0.1, 1.08)
    ax.axis("off")


def routing_maps(direct, trans, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    _routing_panel(axes[0], direct.flows, "Direct shipping", direct.cost, direct.site_load)
    _routing_panel(axes[1], trans.flows, "With transshipment", trans.cost, trans.site_load)
    handles = [
        plt.Line2D([], [], color=SERIES[0], lw=3, label="Leg into a disposal site"),
        plt.Line2D([], [], color=SERIES[1], lw=3, label="Leg into another plant (relay)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02),
               fontsize=10)
    fig.text(0.5, -0.06, "Numbers on arrows are barrels per week; arrow width is proportional.",
             ha="center", fontsize=9, color=TEXT_2)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Part II: frontier and weights
# ---------------------------------------------------------------------------


def frontier_chart(front: pd.DataFrame, front_no_puts: pd.DataFrame, target_pt, path: Path):
    fig, ax = plt.subplots(figsize=(8.6, 5.6))

    ax.plot(front["volatility"], front["return"], color=SERIES[0], lw=2.2, zorder=3)
    ax.plot(front_no_puts["volatility"], front_no_puts["return"], color=SERIES[1], lw=2.2,
            ls=(0, (5, 3)), zorder=3)

    # Excel Solver points from 2023
    xl_t = np.array(list(data.EXCEL_FRONTIER))
    xl_v = np.sqrt(np.array(list(data.EXCEL_FRONTIER.values())))
    ax.scatter(xl_v, xl_t, s=46, facecolor=SURFACE, edgecolor=TEXT, linewidth=1.4, zorder=4,
               label="Excel Solver, 2023")

    # individual assets
    vols = np.sqrt(np.diag(data.COVARIANCE))
    ax.scatter(vols, data.EXPECTED_RETURN, s=60, color=TEXT_2, edgecolor=SURFACE, linewidth=2, zorder=4)
    offsets = {
        "Bonds": (6, -2), "High-tech stocks": (6, 4), "Foreign stocks": (6, -10),
        "Call options": (-8, 6), "Gold": (6, -2),
    }
    for name, v, r in zip(data.ASSETS, vols, data.EXPECTED_RETURN):
        if name == "Put options":
            continue  # same point as calls (11% vol, 14% return); labelled together
        if name == "Call options":
            name = "Call options, Put options"
        dx, dy = offsets["Call options" if name.startswith("Call") else name]
        ax.annotate(name, (v, r), xytext=(dx, dy), textcoords="offset points", fontsize=9,
                    color=TEXT_2, ha="left" if dx > 0 else "right")

    # 11% target
    tv, tr = target_pt
    ax.scatter([tv], [tr], s=110, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=5)
    ax.annotate(f"11% target: {tv:.1%} volatility", (tv, tr), xytext=(12, 6),
                textcoords="offset points", fontsize=9.5, color=TEXT, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.9), zorder=6)

    # direct labels at line ends
    end = front.iloc[-6]
    ax.annotate("All six assets", (end["volatility"], end["return"]), xytext=(-10, 6),
                textcoords="offset points", ha="right", fontsize=10, color=TEXT)
    end2 = front_no_puts.iloc[len(front_no_puts) // 5]
    ax.annotate("Without put options", (end2["volatility"], end2["return"]), xytext=(10, -8),
                textcoords="offset points", fontsize=10, color=TEXT)

    handles = [
        plt.Line2D([], [], color=SERIES[0], lw=2.2, label="Efficient frontier, all six assets"),
        plt.Line2D([], [], color=SERIES[1], lw=2.2, ls=(0, (5, 3)), label="Efficient frontier, no put options"),
        plt.Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=TEXT,
                   markersize=7, label="Excel Solver results, 2023"),
        plt.Line2D([], [], marker="o", ls="", color=TEXT_2, markersize=7, label="Single asset"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=9)
    ax.set_xlabel("Risk (annual volatility, standard deviation of return)")
    ax.set_ylabel("Expected annual return")
    _pct(ax, "both")
    ax.set_xlim(0, 0.12)
    ax.set_ylim(0.06, 0.145)
    ax.set_title("Minimum risk for each return target, long-only", loc="left",
                 fontsize=12, fontweight="bold")
    fig.savefig(path)
    plt.close(fig)


def weights_chart(front: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    x = front["return"].to_numpy()
    ys = [front[a].to_numpy() for a in data.ASSETS]
    polys = ax.stackplot(x, ys, colors=SERIES, edgecolor=SURFACE, linewidth=1.5, zorder=2)

    # direct labels where a band is thick enough
    cum = np.vstack([np.zeros_like(x), np.cumsum(ys, axis=0)])
    for k, name in enumerate(data.ASSETS):
        thick = cum[k + 1] - cum[k]
        inner = slice(int(0.08 * len(x)), int(0.92 * len(x)))
        i = inner.start + int(np.argmax(thick[inner]))
        if thick[i] > 0.07:
            ax.text(x[i], (cum[k][i] + cum[k + 1][i]) / 2, name, ha="center", va="center",
                    fontsize=9, color=TEXT,
                    bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))

    ax.axvline(0.11, color=TEXT, lw=1, ls=(0, (2, 2)), zorder=3)
    ax.text(0.1105, 0.03, "11% target", fontsize=9, color=TEXT, va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.9), zorder=4)
    ax.legend(polys, data.ASSETS, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 1)
    ax.grid(False)
    ax.set_xlabel("Target expected return")
    ax.set_ylabel("Share of the $10,000")
    _pct(ax, "both", decimals=0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    ax.set_title("How the optimal mix shifts as the return target rises", loc="left",
                 fontsize=12, fontweight="bold", pad=12)
    fig.savefig(path)
    plt.close(fig)
