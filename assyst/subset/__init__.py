"""Reduction of structure sets to the configurations that carry the most information.

Holds the subset selection methods of ASSYST.  :mod:`assyst.subset.leverage` ranks structures by statistical
leverage, i.e. by how strongly each one constrains a linear fit, and draws a subset from that ranking.
"""

from . import leverage

__all__ = ["leverage"]
