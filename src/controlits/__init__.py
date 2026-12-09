"""controlits: include a control series in interrupted time series analyses.

Research and education use only. Not a medical device.
"""

from .dgp import PAPER_NS, Scenario, generate, paper_grid
from .models import METHODS, PAPER_LABELS, Estimate, Options, SeriesData, estimate, estimate_all, pretrend_test
from .performance import performance
from .simulate import run_cell, run_grid

__version__ = "1.0.0"

__all__ = [
    "METHODS",
    "PAPER_LABELS",
    "PAPER_NS",
    "Estimate",
    "Options",
    "Scenario",
    "SeriesData",
    "estimate",
    "estimate_all",
    "generate",
    "paper_grid",
    "performance",
    "pretrend_test",
    "run_cell",
    "run_grid",
]
