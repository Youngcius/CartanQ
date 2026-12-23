"""Bar charts of the optimization benchmark: what each method removes from the circuits.

Reads the CSV file that ``bench_optimization.py`` writes and draws one figure with four panels: the two instruction
sets side by side, the number of two-qubit gates (#2Q) above and the depth in two-qubit gates (Depth2Q) below. The
methods are CartanQ, Qiskit and TKET, and CartanQ behind TKET.

A bar is the reduction against the input of its instruction set, ``1 - result / input`` in percent: higher is
better, no bar means no change, and a bar below zero is a circuit that got worse. The input is the circuit as it is
read for {CX, U}, and this circuit after ``rebase_to_canonical`` alone for {Can, U}, so that the change of the
instruction set by itself is no reduction. The last group is the geometric mean of ``result / input`` over the
circuits, shown in the same way, with its values written out. A bar that leaves the axis is cut at its end and
labelled with its value.

    python experiments/plot_optimization.py           # experiments/figures/optimization.pdf
    python experiments/plot_optimization.py -i other.csv -o somewhere

The figure has the width of the text of a two-column paper (7.16 in for IEEE, 7 in for ACM), with text of 6 to 8 pt
at that size, so include it at its natural width. Needs matplotlib: ``pip install -e ".[notebook]"``. The style and
the drawing code are shared with the other benchmark figures in ``bench_utils.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from matplotlib.figure import Figure

import bench_utils

HERE = Path(__file__).parent

#: The methods in the order of their bars, with their names in the legend and their colors. Blue is with CartanQ
#: and gray without; the darker blue is CartanQ by itself, the lighter one CartanQ behind TKET.
METHODS = {
    "qiskit": "Qiskit",
    "tket": "TKET",
    "cartanq": "CartanQ",
    "tket+cartanq": "TKET + CartanQ",
}
COLORS = {
    "qiskit": "#8E8E8E",
    "tket": "#D2D2D2",
    "cartanq": "#1B5AA6",
    "tket+cartanq": "#7FB0E8",
}
BOLD = {"cartanq", "tket+cartanq"}  # the methods with CartanQ


def draw(circuits: list[str], reductions: dict[tuple[str, str, str], list[float]]) -> Figure:
    """The figure: a panel for every metric (rows) and instruction set (columns)."""
    return bench_utils.draw(circuits, reductions, METHODS, COLORS, BOLD)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-i", "--input", type=Path, default=HERE / "results" / "optimization.csv", help="the CSV file")
    parser.add_argument("-o", "--output", type=Path, default=HERE / "figures", help="the folder for the figure")
    args = parser.parse_args()

    fig = draw(*bench_utils.load(args.input, METHODS))
    bench_utils.save_pdf(fig, args.output / "optimization.pdf")


if __name__ == "__main__":
    main()
