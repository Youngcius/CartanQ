"""Bar charts of the resynthesis benchmark: what a search for shorter blocks removes from the circuits.

Reads the CSV file that ``bench_resynthesis.py`` writes and draws the figure of ``plot_optimization.py`` for it: four
panels, the two instruction sets side by side, the number of two-qubit gates (#2Q) above and the depth in two-qubit
gates (Depth2Q) below. A bar is the reduction against the input of its instruction set in percent, and the last
group is the geometric mean over the circuits; how to read them is described there.

The two bars compare the systems as a whole: BQSKit with its workflow of ``optimization_level=2``, and CartanQ with
``resynthesize_blocks`` behind ``consolidate_commuting`` (``commute+resynth`` in the CSV file). ``resynthesize_blocks``
alone is in the tables of ``bench_resynthesis.py`` and not in the figure.

    python experiments/plot_resynthesis.py           # experiments/figures/resynthesis.pdf
    python experiments/plot_resynthesis.py -i other.csv -o somewhere

Size and style are those of ``plot_optimization.py``. Needs matplotlib: ``pip install -e ".[notebook]"``. The style
and the drawing code are shared with the other benchmark figures in ``bench_utils.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from matplotlib.figure import Figure

import bench_utils

HERE = Path(__file__).parent

#: The methods in the order of their bars, with their names in the legend and their colors: gray is BQSKit and
#: blue is CartanQ, as in the other figure.
METHODS = {
    "bqskit": "BQSKit",
    "commute+resynth": "CartanQ",
}
COLORS = {
    "bqskit": "#8E8E8E",
    "commute+resynth": "#1B5AA6",
}
BOLD = {"commute+resynth"}  # the method with CartanQ


def draw(circuits: list[str], reductions: dict[tuple[str, str, str], list[float]]) -> Figure:
    """The figure: a panel for every metric (rows) and instruction set (columns)."""
    return bench_utils.draw(circuits, reductions, METHODS, COLORS, BOLD)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-i", "--input", type=Path, default=HERE / "results" / "resynthesis.csv", help="the CSV file")
    parser.add_argument("-o", "--output", type=Path, default=HERE / "figures", help="the folder for the figure")
    args = parser.parse_args()

    fig = draw(*bench_utils.load(args.input, METHODS))
    bench_utils.save_pdf(fig, args.output / "resynthesis.pdf")


if __name__ == "__main__":
    main()
