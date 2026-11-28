"""Drawing a subset of a structure pool from its leverage scores."""

from math import ceil
from typing import Iterable, Literal, Union

import numpy as np
from ase import Atoms

from .featurizers import Featurizer
from .scores import Weight, configuration_leverage


def sample_without_replacement(
    weights: np.ndarray,
    number: int,
    rng: Union[int, np.random.Generator, None] = None,
) -> np.ndarray:
    """Draw indices without replacement with probability proportional to `weights`.

    This is the sampling without replacement with probabilities :math:`p_R = L_R / \\sum_{R'} L_{R'}` of Eq. 22 and
    23 of the paper: drawing one index at a time with the probabilities renormalized over the remaining ones.  It is
    computed as an exponential race, which gives that distribution in one pass instead of `number` renormalizations
    of the whole weight vector (Efraimidis and Spirakis, `Inf. Process. Lett. 97, 181
    <https://doi.org/10.1016/j.ipl.2005.11.003>`__).

    Draws with the same generator state nest: the `number` drawn first are a prefix of a larger draw, because the
    race times do not depend on how many indices are taken from it.  That is the incremental protocol of the paper's
    experiments -- start at 10% of the pool and add 10% of the remainder each round -- which is therefore the same
    subset as one draw of the final fraction.

    Args:
        weights (:class:`numpy.ndarray`): non-negative selection weights
        number (:class:`int`): how many indices to draw
        rng (:class:`int`, :class:`numpy.random.Generator`): seed or random number generator

    Returns:
        :class:`numpy.ndarray`: ``(number,)`` drawn indices, in draw order

    Raises:
        ValueError: if weights are negative or fewer weights are positive than draws are requested
    """
    weights = np.asarray(weights, dtype=float).copy()
    if weights.ndim != 1:
        raise ValueError(f"weights must be 1D, not of shape {weights.shape}!")
    if (weights < 0).any():
        raise ValueError("weights must be non-negative!")
    if not 0 <= number <= len(weights):
        raise ValueError(f"number must be in range [0, {len(weights)}], not {number}!")
    positive = np.count_nonzero(weights)
    if number > positive:
        raise ValueError(f"Cannot draw {number} indices, only {positive} weights are positive!")
    rng = np.random.default_rng(rng)
    # the race: index i finishes at an exponential time of rate w_i, and the order in which the indices finish is
    # the order in which successive draws with renormalized probabilities would pick them.  Indices of zero weight
    # never finish, so they are left out rather than given an infinite time.
    candidates = np.flatnonzero(weights)
    times = rng.exponential(size=len(candidates)) / weights[candidates]
    return candidates[np.argsort(times, kind="stable")[:number]]


def select(
    structures: Iterable[Atoms],
    fraction: float | None = None,
    number: int | None = None,
    featurizer: Featurizer | None = None,
    energy_weight: Weight = 1.0,
    force_weight: Weight | None = None,
    regularization: float = 1e-8,
    tikhonov: np.ndarray | Literal["smoothness"] | None = "smoothness",
    rng: Union[int, np.random.Generator, None] = None,
    return_scores: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Select a leverage-guided subset of a structure pool.

    Computes per-structure leverage scores and samples structures without replacement with probability proportional
    to their score.  With the default ``force_weight=None`` this is the *energy-CUR* mode of the paper; passing e.g.
    ``force_weight=0.1`` (together with the default ``energy_weight=1.0``) adds force rows to the design matrix and
    corresponds to the *block-CUR* mode.

    >>> pool = [...]                                                      # doctest: +SKIP
    >>> featurizer = AceFeaturizer(("Al", "Cu"))                          # doctest: +SKIP
    >>> subset = [pool[i] for i in select(pool, fraction=0.3, featurizer=featurizer, rng=42)]   # doctest: +SKIP

    A larger draw at the same seed extends the smaller one, so acquiring data in rounds -- the protocol of the
    paper's experiments -- selects the same structures as asking for the final fraction once, see
    :func:`.sample_without_replacement`.

    Pass ``return_scores=True`` to get the scores the draw used along with it, which is what :func:`.trace` wants:
    it saves featurizing and decomposing the pool a second time, and cannot disagree with the selection about the
    weights or the regularization it was made with.

    >>> selected, scores = select(pool, fraction=0.3, featurizer=featurizer, rng=42, return_scores=True)  # doctest: +SKIP
    >>> report = trace(pool, selected, scores=scores)                              # doctest: +SKIP

    Args:
        structures (:class:`collections.abc.Iterable` of :class:`ase.Atoms`): candidate pool
        fraction (:class:`float`): fraction of the pool to select, in ``(0, 1]``; rounded up to whole structures,
            so that at least this fraction is selected
        number (:class:`int`): number of structures to select; give either this or `fraction`
        featurizer (:class:`.Featurizer`): computes the per-atom features.  Required, because a score is only as
            relevant as the basis it is computed on, and the basis that matters is the one the model will be
            fitted with: on a 1517 structure Al-Cu ASSYST pool, scores from the linear ACE basis and from the
            two-body :class:`.RadialFeaturizer` agree only moderately (Spearman 0.67, and the highest scoring 10%
            of the pool overlaps by 17%), so the two do not select the same training set
        energy_weight (:class:`float`, :class:`collections.abc.Sequence` or callable): weight of energy rows, see
            :func:`.design_matrix`
        force_weight (:class:`float`, :class:`collections.abc.Sequence`, callable or None): weight of force rows;
            if None only energy rows enter and the featurizer needs not implement gradients
        regularization (:class:`float`): Tikhonov parameter, see :func:`.leverage_scores`
        tikhonov (:class:`numpy.ndarray`, ``"smoothness"`` or None): diagonal regularization operator, see
            :func:`.configuration_leverage`
        rng (:class:`int`, :class:`numpy.random.Generator`): seed or random number generator
        return_scores (:class:`bool`): also return the per-structure scores the selection was drawn from

    Returns:
        :class:`numpy.ndarray`: indices of the selected structures into the pool, in draw order, or that array and
        the ``(len(structures),)`` scores it was drawn from if `return_scores` is given

    Raises:
        ValueError: if not exactly one of `fraction` and `number` is given, or it is out of range
    """
    structures = list(structures)
    if featurizer is None:
        raise ValueError(
            "select needs a featurizer: scores depend on the basis they are computed on, and the one that matters "
            "is the basis the model will be fitted with.  Pass AceFeaturizer(...) for a linear ACE fit, or "
            "RadialFeaturizer(elements) as a cheap dependency-free two-body stand-in!"
        )
    if (fraction is None) == (number is None):
        raise ValueError("Give exactly one of fraction and number!")
    if fraction is not None:
        if not 0 < fraction <= 1:
            raise ValueError(f"fraction must be in range (0, 1], not {fraction}!")
        # rounded, so that a fraction landing on a whole structure is not pushed past it by its own floating
        # point representation: 0.07 * 100 is 7.000000000000001, which would ask for 8 structures
        number = ceil(round(fraction * len(structures), 9))
    scores = configuration_leverage(
        structures,
        featurizer,
        energy_weight=energy_weight,
        force_weight=force_weight,
        regularization=regularization,
        tikhonov=tikhonov,
    )
    drawn = sample_without_replacement(scores, number, rng=rng)
    return (drawn, scores) if return_scores else drawn


__all__ = [
    "sample_without_replacement",
    "select",
]
