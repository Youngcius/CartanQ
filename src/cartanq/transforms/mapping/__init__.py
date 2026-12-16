"""Mapping of circuits to devices with limited connectivity, and merging of SWAP gates."""

from .canopus import CanopusMapping, CanopusSwap
from .merge import AbsorbSwaps, absorb_swaps
from .target import map_to_target

__all__ = ["AbsorbSwaps", "CanopusMapping", "CanopusSwap", "absorb_swaps", "map_to_target"]
