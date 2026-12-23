"""Shared code for the benchmark scripts: the figures and the canonical gate of BQSKit.

The figures share the width of the text of a two-column paper (7.16 in for IEEE, 7 in for ACM), with text of 6 to 8 pt
at that size, so include them at their natural width. A figure has a panel for every metric (rows) and instruction set
(columns). A bar is the reduction against the input of its instruction set in percent: higher is better, no bar means
no change, and a bar below zero is a circuit that got worse. The last group of a panel is the geometric mean of
``result / input`` over the circuits, shown in the same way, with its values written out. A bar that leaves the axis
is cut at its end and labelled with its value.

The figures are saved as PDF, with text kept as text. Needs matplotlib: ``pip install -e ".[notebook]"``.

BQSKit has no gate with the three parameters of a canonical gate, and a gate of one's own has to be a class that the
processes of its runtime can import by the name of its module. It is therefore in this module, which
``bench_resynthesis.py`` puts on ``PYTHONPATH`` before it starts BQSKit. The gate is that of ReQISC
(``regulus/ext/bqskit.py`` there).
"""

from __future__ import annotations

import csv
import math
from collections.abc import Collection, Mapping
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.figure import Figure
from matplotlib.patches import Patch

#: The instruction sets (columns of the figure) and the metrics (rows) with their names.
ISAS = {"can": "{Can, U}", "cx": "{CX, U}"}
METRICS = {"count": "#2Q reduction (%)", "depth": "Depth2Q reduction (%)"}

WIDTH, HEIGHT = 7.16, 3.45  # inches
INK, GRID, BAND = "#262626", "#E4E4E4", "#F4F4F4"
BAR_WIDTH = 0.8  # total width of the bars of one circuit, in units of the distance between two circuits
MEAN_BAR = 0.5  # the bars of the mean are wider, to make room for their values
STEP = 10  # distance of the ticks of the y axis, in percent

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7.5,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2,
    "ytick.major.size": 2.5,
    "text.color": INK,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,  # text stays text in the PDF file
}


def load(path: Path, methods: Mapping[str, str]) -> tuple[list[str], dict[tuple[str, str, str], list[float]]]:
    """The circuits of a CSV file and, by (metric, instruction set, method), the reduction in percent for each."""
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    circuits = list(dict.fromkeys(row["circuit"] for row in rows))
    values = {(row["circuit"], row["method"], row["isa"]): row for row in rows}
    reductions = {}
    for metric in METRICS:
        for isa in ISAS:
            for method in methods:
                reductions[metric, isa, method] = [
                    100 * (1 - int(values[circuit, method, isa][metric]) / int(values[circuit, "input", isa][metric]))
                    for circuit in circuits
                ]
    return circuits, reductions


def mean_reduction(reductions: list[float]) -> float:
    """The reduction that belongs to the geometric mean of the ratios ``result / input``."""
    ratios = [1 - reduction / 100 for reduction in reductions]
    if min(ratios) <= 0:  # a circuit without two-qubit gates left: the mean of the ratios is zero
        return 100.0
    return 100 * (1 - math.exp(sum(math.log(ratio) for ratio in ratios) / len(ratios)))


def limits(panel: list[list[float]]) -> tuple[int, int]:
    """The range of the y axis of a panel: all its bars above zero, and one step below zero if any is negative."""
    highest = max(max(values) for values in panel)
    upper = STEP * math.ceil((highest + 0.2 * STEP) / STEP)  # the tallest bar ends below the last tick
    lower = -STEP if min(min(values) for values in panel) < 0 else 0
    return lower, int(upper)


def minus(value: float, digits: int = 0) -> str:
    """A number with a proper minus sign."""
    return f"{value:.{digits}f}".replace("-", "\N{MINUS SIGN}")


def draw_panel(
    ax,
    circuits: list[str],
    series: dict[str, list[float]],
    colors: Mapping[str, str],
    bold: Collection[str],
) -> None:
    """The bars of one panel: a group for every circuit, and a wider one for the mean."""
    count, half = len(circuits), len(series) / 2
    bar = BAR_WIDTH / len(series)  # width of a bar, in units of the distance between two circuits
    lower, upper = limits(list(series.values()))
    # the band of the mean starts after a gap behind the last circuit
    left, band = -0.65, count - 1 + half * bar + 0.35
    mean_at = band + 0.17 + half * MEAN_BAR
    right = mean_at + half * MEAN_BAR + 0.17

    ax.axvspan(band, right, color=BAND, lw=0, zorder=0)
    # grid lines for the circuits only: in the band of the mean they would cross its values
    ax.hlines(range(lower + STEP, upper + 1, STEP), left, band, color=GRID, lw=0.5, zorder=0)
    cut = {}  # by circuit, the bars that leave the axis: position, value and color
    for index, (method, values) in enumerate(series.items()):
        offset = index - half + 0.5
        color = colors[method]
        style = {"color": color, "lw": 0, "zorder": 2}
        ax.bar([i + offset * bar for i in range(count)], [max(value, lower) for value in values], bar * 0.92, **style)
        for i, value in enumerate(values):
            if value < lower:
                cut.setdefault(i, []).append((i + offset * bar, value, color))
        mean = mean_reduction(values)
        x = mean_at + offset * MEAN_BAR
        ax.bar(x, mean, MEAN_BAR * 0.92, **style)
        ax.annotate(
            minus(mean, 1),
            (x, max(mean, 0)),
            xytext=(0, 1.8),
            textcoords="offset points",
            ha="left",
            va="center_baseline",
            rotation=90,
            rotation_mode="anchor",
            fontsize=6,
            fontweight="bold" if method in bold else "normal",
        )

    for i, bars in cut.items():  # a gap in each of these bars, and their values once next to them
        for x, _, _ in bars:
            ax.plot([x - 0.75 * bar, x + 0.75 * bar], [0.60 * lower, 0.42 * lower], color="white", lw=1.2, zorder=3)
        side = -1 if i == count - 1 else 1  # away from the band of the mean
        values = list(dict.fromkeys(minus(value) for _, value, _ in bars))
        ax.annotate(
            "/".join(values) + "%",
            (bars[0 if side < 0 else -1][0] + side * 0.5 * bar, 0.58 * lower),
            xytext=(side * 2.5, 0),
            textcoords="offset points",
            ha="right" if side < 0 else "left",
            va="center",
            fontsize=6,
            color=bars[0][2] if len(bars) == 1 else INK,
            fontweight="bold",
        )

    if lower < 0:
        ax.axhline(0, color=INK, lw=0.6, zorder=3)
    ax.set_ylim(lower, upper)
    ticks = range(lower, upper + 1, STEP)
    ax.set_yticks(ticks, [minus(tick) for tick in ticks])
    ax.set_xlim(left, right)
    ax.set_xticks([*range(count), mean_at], [*circuits, "Avg."], rotation=40, ha="right", rotation_mode="anchor")
    for label in ax.get_xticklabels()[-1:]:  # none in the upper panels, which share their labels with the lower ones
        label.set_fontweight("bold")
    ax.tick_params(axis="x", pad=1.5)


def draw(
    circuits: list[str],
    reductions: dict[tuple[str, str, str], list[float]],
    methods: Mapping[str, str],
    colors: Mapping[str, str],
    bold: Collection[str],
) -> Figure:
    """The figure: a panel for every metric (rows) and instruction set (columns).

    ``methods`` maps the method in the CSV file to its name in the legend and in the order of its bars, ``colors``
    gives the color of each method, and the methods in ``bold`` have their mean values in bold.
    """
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(len(METRICS), len(ISAS), figsize=(WIDTH, HEIGHT), sharex="col")
        fig.subplots_adjust(left=0.063, right=0.997, top=0.865, bottom=0.172, wspace=0.115, hspace=0.30)
        labels = iter("abcdefgh")
        for row, (metric, name) in zip(axes, METRICS.items()):
            for ax, (isa, title) in zip(row, ISAS.items()):
                draw_panel(ax, circuits, {method: reductions[metric, isa, method] for method in methods}, colors, bold)
                label = ax.text(0, 1.045, f"({next(labels)})", transform=ax.transAxes, fontsize=8, fontweight="bold")
                # to the right of the label and on its baseline: the lower edge of the label is below the baseline
                where = {"xycoords": (label, ax.transAxes), "xytext": (4, 0), "textcoords": "offset points"}
                ax.annotate(title, (1, 1.045), **where, fontsize=8)
            row[0].set_ylabel(name)
        fig.align_ylabels(axes[:, 0])
        fig.legend(
            handles=[Patch(color=colors[method], label=name) for method, name in methods.items()],
            loc="upper center",
            bbox_to_anchor=(0.53, 1.005),
            ncol=len(methods),
            handlelength=1.3,
            handleheight=0.8,
            handletextpad=0.5,
            columnspacing=2.2,
        )
    return fig


def save_pdf(fig: Figure, path: Path) -> None:
    """Save a figure as a PDF file, creating its folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        fig.savefig(path)
    print(path)


try:  # plotting needs only matplotlib; the gate needs bqskit
    from bqskit.ir.gates.qubitgate import QubitGate
    from bqskit.qis.unitary.differentiable import DifferentiableUnitary
    from bqskit.qis.unitary.unitary import RealVector
    from bqskit.qis.unitary.unitarymatrix import UnitaryMatrix
    from bqskit.utils.cachedclass import CachedClass
except ImportError:
    pass
else:
    _X = np.array([[0, 1], [1, 0]], dtype=complex)
    _Y = np.array([[0, -1j], [1j, 0]])
    _Z = np.diag([1.0 + 0j, -1.0])
    #: XX, YY and ZZ.
    _PAIRS = np.array([np.kron(pauli, pauli) for pauli in (_X, _Y, _Z)])

    class CanonicalGate(QubitGate, DifferentiableUnitary, CachedClass):
        """``Can(a, b, c) = exp(-i (a XX + b YY + c ZZ) / 2)`` with its three parameters free.

        The parameters are twice the Weyl coordinates of CartanQ, whose canonical gate is
        ``exp(-i (x XX + y YY + z ZZ))``. BQSKit fits them numerically and needs the derivatives of the matrix for
        that.
        """

        _num_qudits = 2
        _num_params = 3
        _qasm_name = "can"

        def _matrix(self, params: RealVector) -> np.ndarray:
            self.check_parameters(params)
            cos, sin = np.cos(np.asarray(params) / 2), np.sin(np.asarray(params) / 2)
            matrix = np.eye(4, dtype=complex)
            for k in range(3):  # XX, YY and ZZ commute: the product of the three rotations
                matrix = matrix @ (cos[k] * np.eye(4) - 1j * sin[k] * _PAIRS[k])
            return matrix

        def get_unitary(self, params: RealVector = ()) -> UnitaryMatrix:
            return UnitaryMatrix(self._matrix(params), check_arguments=False)

        def get_grad(self, params: RealVector = ()) -> npt.NDArray[np.complex128]:
            return -0.5j * _PAIRS @ self._matrix(params)
