"""Training set reduction via statistical leverage scores.

Implements the leverage-guided subset selection of

    A. Khosravi, M. Poul, J. Neugebauer, C. W. Sinclair,
    *Data-Efficient Training of Linear ACE Potentials through Leverage-Guided
    Subset Selection of ASSYST Structure Pools*, `arXiv:2607.18524
    <https://arxiv.org/abs/2607.18524>`__.

The idea is to keep only those structures of a (large) training set that carry the most information for a *linear*
model :math:`E = \\sum_i c \\cdot B_i`, where :math:`B_i` are per-atom features.  Each structure contributes one energy
row (and optionally its force rows) to a design matrix :math:`A`; the diagonal of the regularized hat matrix

.. math:: H_\\lambda = A (A^T A + \\lambda \\Gamma^T \\Gamma)^{-1} A^T

gives per-row leverage scores :math:`h_i \\in [0, 1]` that measure how strongly each observation constrains the fit.
Scores are summed per structure and structures are drawn without replacement with probability proportional to their
score until the requested training fraction is reached.  Selection uses only the feature geometry, never reference
energies or forces, so it can run *before* expensive labeling.

The design matrix requires per-atom features; any :class:`.Featurizer` works.  :class:`.RadialFeaturizer` is a simple
dependency-free default, :class:`.AceFeaturizer` wraps a linear ACE basis of the kind the paper selects on (not the
paper's own one, see there) and needs `pyace` installed.  Selecting on energy rows only corresponds to the
*energy-CUR* mode of the paper, passing a ``force_weight`` adds force rows and corresponds to the *block-CUR* mode.

Correspondence with the paper, equation by equation:

===========  =========================================================================================
Equation     Here
===========  =========================================================================================
16           :func:`.design_matrix`, whose weights are the :math:`w_{E,R}`, :math:`w_{F,R}` of Eq. 9
17, 18       :func:`.leverage_scores` with ``regularization=0``, the classical scores
19, 20       :func:`.leverage_scores`, with the prior precision as :math:`\\lambda \\Gamma^T \\Gamma`
21           :func:`.configuration_leverage`
22, 23       :func:`.select`, drawing with :func:`.sample_without_replacement`
===========  =========================================================================================

The likelihood precision :math:`\\beta` of Eq. 19 is not a parameter here: it scales every score by the same
factor, which cancels in the probabilities of Eq. 22 and 23, and rescales :math:`\\lambda`.  :math:`\\Gamma` is the
smoothness prior of the fit, which :meth:`.Featurizer.smoothness_prior` builds from the degrees of the basis
functions and which :func:`.configuration_leverage` uses by default.  Stress rows are not built, as in the paper,
which fits without them.

To see which part of an ASSYST pool a reduction keeps and which it drops, pass the selection to :func:`.trace` or
:func:`.summarize`; both group structures by the step ASSYST recorded on them, read with
:func:`assyst.utils.step_of`.

Everything is re-exported here; the pieces live in

* :mod:`assyst.subset.leverage.featurizers`: the :class:`.Featurizer` interface and the dependency-free
  :class:`.RadialFeaturizer`
* :mod:`assyst.subset.leverage.ace`: :class:`.AceFeaturizer`, a linear ACE basis of the kind the paper uses
* :mod:`assyst.subset.leverage.scores`: design matrix and leverage scores
* :mod:`assyst.subset.leverage.selection`: weighted sampling without replacement and :func:`.select`
* :mod:`assyst.subset.leverage.tracing`: which structure of which ASSYST step a selection keeps
"""

from .ace import PACEMAKER_FUNCTIONS, AceFeaturizer
from .featurizers import Featurizer, RadialFeaturizer
from .scores import Weight, configuration_leverage, design_matrix, leverage_scores
from .selection import sample_without_replacement, select
from .tracing import summarize, trace

__all__ = [
    "Featurizer",
    "RadialFeaturizer",
    "AceFeaturizer",
    "PACEMAKER_FUNCTIONS",
    "Weight",
    "design_matrix",
    "leverage_scores",
    "configuration_leverage",
    "sample_without_replacement",
    "select",
    "trace",
    "summarize",
]
