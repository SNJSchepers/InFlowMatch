"""InFlowMatch: turbulent inflow generation for LES with flow matching.

Two flow-matching models, conditioned in wall units on analytic laws: a plane
model draws a first velocity plane, an autoregressive model advances it in time.
Inputs are the bulk velocity, the half-height, the viscosity and the span.
"""

from . import constants
from .grid import Grid

__version__ = "0.1.0"
__all__ = ["constants", "Grid", "__version__"]
