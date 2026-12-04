"""Statistical evaluation of turbulent inlet ensembles.

Deliberately independent of :mod:`inflowmatch`: everything here consumes plain numpy
arrays of shape ``(n_samples, ny, nz, 3)`` in SI m/s plus a grid object.  That
way the same code scores the LES data and the generated planes without
modification.
"""

from . import metrics, reference      # report (matplotlib) is imported on demand

__all__ = ["metrics", "reference"]
