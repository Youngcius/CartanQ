"""Figure of the mapping benchmark: the routing overhead of SABRE and Canopus, and what Canopus changes for each circuit.

Reads the CSV file that ``bench_mapping.py`` writes and draws one figure with two columns: the total cost at the left
and the cost of the critical path at the right, both in units of one CX gate. A column has a position for each of the
18 devices, the six instruction sets on each of the three topologies, and two panels that share these positions:

- above, the routing overhead of the two methods: the cost after mapping over that of the unmapped circuit with CX
  gates, as geometric mean over the circuits. Lower is better, and the dashed line is the unmapped circuit with CX
  gates. A dot is the mean over the seeds, and the bar through it reaches from the seed with the lowest geometric
  mean to that with the highest. A line joins the two methods on a device; it goes down to the right where Canopus
  is cheaper.
- below, the reduction by Canopus for every circuit, ``1 - Canopus / SABRE`` in percent with both as means over the
  seeds: blue where Canopus is cheaper, orange where SABRE is, white where the two are equal. The colors end at
  ``LIMIT`` percent; the numbers are not cut. The last row is the reduction for the dots of the panel above.

The SWAPs of both methods are merged by ``absorb_swaps``; with ``--merging adjacent`` they are merged only with the
gates directly next to them. In the names of the instruction sets, "+M" stands for "with the mirror gates" (a
trailing underscore in ``bench_mapping.py``).

    python experiments/plot_mapping.py           # experiments/figures/mapping.pdf
    python experiments/plot_mapping.py -i other.csv -o somewhere

The figure has the width of the text of a two-column paper (7.16 in for IEEE, 7 in for ACM), with text of 5 to 8 pt at
that size, so include it at its natural width. Needs matplotlib: ``pip install -e ".[notebook]"``. The style is shared
with the other benchmark figures in ``bench_utils.py``.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from bench_utils import BAND, GRID, INK, STYLE, WIDTH, minus, save_pdf

HERE = Path(__file__).parent

#: Topologies, instruction sets, methods and quantities in the order of the figure, with their names in it.
TOPOLOGIES = {"chain": "Chain", "hhex": "Heavy hexagon", "square": "Square grid"}
ISAS = {
    "cx": "CX",
    "zzphase": "ZZPhase",
    "sqisw": "SQiSW",
    "zzphase_": "ZZPhase+M",
    "sqisw_": "SQiSW+M",
    "het": "Het",
}
METHODS = {"sabre": "SABRE", "canopus": "Canopus"}
QUANTITIES = {"count": "total cost", "depth": "critical path"}

#: Gray is SABRE and blue is Canopus, as the other tools and CartanQ in the other figures.
COLORS = {"sabre": "#8E8E8E", "canopus": "#1B5AA6"}
WORSE = "#C8641E"  # where Canopus costs more than SABRE
LIMIT = 30  # percent: reductions beyond it have the full color
FAINT = "#A0A0A0"  # the zeros of the lower panels
REFERENCE = "#6E6E6E"  # the line of the unmapped circuit

# Sizes in inches. The lower panels have one cell per circuit and device.
LEFT, RIGHT = 0.60, 0.37  # room for the names of the circuits, and for the color bar
BETWEEN = 0.16  # between the two columns
TOP, UPPER, MIDDLE, CELL, BOTTOM = 0.37, 1.12, 0.30, 0.128, 0.56
GROUP_GAP = 0.45  # between two topologies, in cells
MEAN_GAP = 0.35  # between the circuits and their mean, in cells
SHIFT = 0.17  # of the two methods to the left and to the right of a position, in cells
STEP = 0.25  # distance of the ticks of the routing overhead

Key = tuple[str, str, str, str]  # circuit, topology, instruction set, method
Overheads = dict[Key, dict[str, float]]  # the routing overhead of a mapping, by its seed
Summary = dict[tuple[str, str, str], tuple[float, float, float]]  # by topology, instruction set and method


def load(path: Path, merging: str) -> tuple[list[str], dict[str, Overheads]]:
    """The circuits of a CSV file and, for each quantity, the routing overhead of every mapping."""
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    overheads: dict[str, Overheads] = {quantity: {} for quantity in QUANTITIES}
    for row in rows:
        key = row["circuit"], row["topology"], row["isa"], row["method"]
        for quantity in QUANTITIES:
            overhead = float(row[f"{quantity}_{merging}"]) / float(row[f"logical_{quantity}"])
            overheads[quantity].setdefault(key, {})[row["seed"]] = overhead
    return sorted({row["circuit"] for row in rows}), overheads


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def geometric_mean(values) -> float:
    return math.exp(mean(math.log(value) for value in values))


def summarize(circuits: list[str], overheads: Overheads) -> Summary:
    """The geometric mean over the circuits of the means over the seeds, and its range over the single seeds."""
    summary = {}
    for topology in TOPOLOGIES:
        for isa in ISAS:
            for method in METHODS:
                runs = [overheads[circuit, topology, isa, method] for circuit in circuits]
                center = geometric_mean(mean(run.values()) for run in runs)
                seeds = [geometric_mean(run[seed] for run in runs) for seed in runs[0]]
                summary[topology, isa, method] = center, min(*seeds, center), max(*seeds, center)
    return summary


def limits(summaries: list[Summary]) -> tuple[float, float]:
    """The range of the routing overhead that the upper panels share, with room for the names of the topologies."""
    lowest = min(low for summary in summaries for _, low, _ in summary.values())
    highest = max(high for summary in summaries for _, _, high in summary.values())
    return STEP * math.floor((lowest - 0.2 * STEP) / STEP), STEP * math.ceil((highest + 0.9 * STEP) / STEP)


def positions() -> dict[tuple[str, str], float]:
    """Where the devices are on the x axis: the instruction sets of a topology side by side."""
    width = len(ISAS) + GROUP_GAP
    return {(topology, isa): t * width + i for t, topology in enumerate(TOPOLOGIES) for i, isa in enumerate(ISAS)}


def draw_overheads(ax, summary: Summary, lower: float, upper: float) -> None:
    """An upper panel: the mean routing overhead of the two methods on every device."""
    where = positions()
    sides = dict(zip(METHODS, (-SHIFT, SHIFT)))  # SABRE at the left of a position, Canopus at its right
    for device, x in where.items():
        centers = []
        for method, side in sides.items():
            center, low, high = summary[(*device, method)]
            ax.plot([x + side] * 2, [low, high], color=COLORS[method], lw=0.9, solid_capstyle="butt", zorder=2)
            centers.append(center)
        ax.plot([x + side for side in sides.values()], centers, color=INK, lw=0.5, zorder=3)
        for (method, side), center in zip(sides.items(), centers):
            ax.plot(x + side, center, "o", ms=3.3, mfc=COLORS[method], mec="white", mew=0.3, zorder=4)

    for t, name in enumerate(TOPOLOGIES.values()):
        edge = t * (len(ISAS) + GROUP_GAP) - 0.5
        if t % 2:
            ax.axvspan(edge - GROUP_GAP / 2, edge + len(ISAS) + GROUP_GAP / 2, color=BAND, lw=0, zorder=0)
        ax.text(edge + len(ISAS) / 2, upper - 0.1 * STEP, name, ha="center", va="top", fontsize=7)
    ticks = [float(tick) for tick in np.arange(lower, upper - 0.5 * STEP, STEP)]
    span = -0.5, max(where.values()) + 0.5
    ax.hlines([tick for tick in ticks[1:] if tick != 1], *span, color=GRID, lw=0.5, zorder=1)
    if lower < 1 < upper:  # the cost of the unmapped circuit with CX gates
        ax.hlines(1, *span, color=REFERENCE, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.set_ylim(lower, upper)
    ax.set_yticks(ticks, [f"{tick:.2f}" for tick in ticks])
    ax.tick_params(axis="x", length=0, labelbottom=False)


def draw_reductions(ax, circuits: list[str], overheads: Overheads, summary: Summary, cmap, norm) -> None:
    """A lower panel: a cell for every circuit and device, and a row for the mean over the circuits."""
    where = positions()
    rows = [*range(len(circuits)), len(circuits) + MEAN_GAP]  # the circuits and their mean
    for (topology, isa), x in where.items():
        costs = [
            [mean(overheads[circuit, topology, isa, method].values()) for method in METHODS] for circuit in circuits
        ]
        costs.append([summary[topology, isa, method][0] for method in METHODS])
        for row, (sabre, canopus) in zip(rows, costs):
            value = 100 * (1 - canopus / sabre)
            box = {"facecolor": cmap(norm(value)), "edgecolor": "white", "lw": 0.5}
            ax.add_patch(plt.Rectangle((x - 0.5, row - 0.5), 1, 1, **box))
            text = "0" if abs(value) < 0.5 else minus(value)
            color = FAINT if text == "0" else "white" if abs(value) > 0.6 * LIMIT else INK
            weight = "bold" if row == rows[-1] else "normal"
            ax.text(x, row, text, ha="center", va="center_baseline", fontsize=5, color=color, fontweight=weight)

    ax.set_xlim(-0.5, max(where.values()) + 0.5)
    ax.set_ylim(rows[-1] + 0.5, -0.5)
    names = [ISAS[isa] for _, isa in where]
    ax.set_xticks(list(where.values()), names, rotation=60, ha="right", rotation_mode="anchor")
    ax.set_yticks(rows, [*circuits, "Avg."])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(length=0, pad=2)
    ax.tick_params(axis="x", pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw(circuits: list[str], overheads: dict[str, Overheads]) -> Figure:
    """The figure: a column for each quantity, the routing overheads above and the reductions by circuit below."""
    lower = (len(circuits) + MEAN_GAP + 1) * CELL  # height of the lower panels
    height = TOP + UPPER + MIDDLE + lower + BOTTOM
    width = (WIDTH - LEFT - RIGHT - BETWEEN) / 2
    summaries = {quantity: summarize(circuits, overheads[quantity]) for quantity in QUANTITIES}
    cmap = LinearSegmentedColormap.from_list("reduction", [WORSE, "#FFFFFF", COLORS["canopus"]])
    norm = Normalize(-LIMIT, LIMIT, clip=True)

    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH, height))
        above, below = [], []
        for index in range(len(QUANTITIES)):
            left = (LEFT + index * (width + BETWEEN)) / WIDTH
            box = left, (BOTTOM + lower + MIDDLE) / height, width / WIDTH, UPPER / height
            above.append(fig.add_axes(box, sharey=above[0] if above else None))
            below.append(fig.add_axes((left, BOTTOM / height, width / WIDTH, lower / height), sharex=above[-1]))

        labels = iter("abcdefgh")

        def name(ax, title: str) -> None:
            """The label of a panel and its title, 4 pt above the panel."""
            y = 1 + 4 / 72 / (ax.get_position().height * height)
            label = ax.text(0, y, f"({next(labels)})", transform=ax.transAxes, fontsize=8, fontweight="bold")
            # to the right of the label and on its baseline: the lower edge of the label is below the baseline
            where = {"xycoords": (label, ax.transAxes), "xytext": (4, 0), "textcoords": "offset points"}
            ax.annotate(title, (1, y), **where, fontsize=8)

        for ax, (quantity, title) in zip(above, QUANTITIES.items()):
            draw_overheads(ax, summaries[quantity], *limits(list(summaries.values())))
            name(ax, title.capitalize())
        for ax, (quantity, title) in zip(below, QUANTITIES.items()):
            draw_reductions(ax, circuits, overheads[quantity], summaries[quantity], cmap, norm)
            name(ax, f"Reduction of the {title} by Canopus (%)")
        above[0].set_ylabel("Routing overhead")
        for ax in (*above[1:], *below[1:]):  # the scale and the circuits are those of the first column
            ax.tick_params(labelleft=False)

        last = below[-1].get_position()
        bar = fig.add_axes((last.x1 + 0.09 / WIDTH, last.y0, 0.08 / WIDTH, last.height))
        colorbar = fig.colorbar(ScalarMappable(norm, cmap), cax=bar, extend="both", extendfrac=0.03)
        ticks = range(-LIMIT, LIMIT + 1, LIMIT // 2)
        colorbar.set_ticks(ticks, labels=[minus(tick) for tick in ticks])
        colorbar.outline.set_visible(False)
        bar.tick_params(length=2, width=0.6, pad=1.5)

        marker = {"marker": "o", "ls": "", "ms": 4.2, "mec": "white", "mew": 0.3}
        fig.legend(
            handles=[Line2D([], [], mfc=COLORS[method], label=name, **marker) for method, name in METHODS.items()],
            loc="upper center",
            bbox_to_anchor=(0.5, 1.004),
            ncol=len(METHODS),
            handletextpad=0.1,
            columnspacing=2.2,
        )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-i", "--input", type=Path, default=HERE / "results" / "mapping.csv", help="the CSV file")
    parser.add_argument("-o", "--output", type=Path, default=HERE / "figures", help="the folder for the figure")
    parser.add_argument(
        "--merging", choices=("absorb", "adjacent"), default="absorb", help="how the SWAPs are merged (default: absorb)"
    )
    args = parser.parse_args()

    fig = draw(*load(args.input, args.merging))
    name = "mapping.pdf" if args.merging == "absorb" else f"mapping_{args.merging}.pdf"
    save_pdf(fig, args.output / name)


if __name__ == "__main__":
    main()
