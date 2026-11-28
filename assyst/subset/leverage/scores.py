"""Design matrix of a linear model and the leverage scores of its rows and structures."""

from typing import Callable, Literal, Sequence, Union

import numpy as np
from ase import Atoms

from .featurizers import Featurizer

Weight = Union[float, Sequence[float], Callable[[Atoms], float]]
"""The weight of an observable, i.e. :math:`w_{E,R}` or :math:`w_{F,R}` of Eq. 9 of the paper.

One value for all structures, one value per structure, or a callable that is given a structure and returns its
weight.
"""


def _resolve_weights(weight: Weight, structures: Sequence[Atoms], name: str) -> np.ndarray:
    """One weight per structure, from a scalar, a sequence or a callable."""
    if callable(weight):
        weights = np.array([float(weight(s)) for s in structures], dtype=float)
    else:
        weights = np.asarray(weight, dtype=float)
        if weights.ndim == 0:
            weights = np.full(len(structures), float(weights))
    if weights.shape != (len(structures),):
        raise ValueError(
            f"{name} must be a scalar, a callable or one value per structure, not of shape {weights.shape}!"
        )
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError(f"{name} must be finite and non-negative!")
    return weights


def design_matrix(
    structures: Sequence[Atoms],
    featurizer: Featurizer,
    energy_weight: Weight = 1.0,
    force_weight: Weight | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack per-structure observation rows of a linear model into a design matrix.

    Each structure contributes one energy row :math:`w_{E,R} \\sum_i B_i` and, if `force_weight` is given,
    ``3 len(s)`` force rows :math:`-w_{F,R} \\partial (\\sum_i B_i) / \\partial r_{ka}`.  This is the weighted design
    matrix :math:`\\widetilde{A} = W A` of Eq. 16 of the paper, whose weights are those of its least-squares
    objective (Eq. 9); the paper fits with :math:`w_E = 1` and :math:`w_F = 0.1` for every structure.  Stress rows
    are not built, as in the paper, which sets :math:`w_V = 0`.

    Args:
        structures (:class:`collections.abc.Sequence` of :class:`ase.Atoms`): structures to featurize
        featurizer (:class:`.Featurizer`): computes the per-atom features
        energy_weight (:class:`float`, :class:`collections.abc.Sequence` or callable): weight of the energy rows,
            for all structures, per structure, or computed from each structure; ``lambda s: 1 / len(s)`` makes the
            extensive energy row intensive, see :func:`.configuration_leverage`
        force_weight (:class:`float`, :class:`collections.abc.Sequence`, callable or None): weight of the force
            rows; if None no force rows are included and the featurizer needs not implement
            :meth:`.Featurizer.gradient`

    Returns:
        ``(matrix, owners)``: the design matrix and an integer array mapping each of its rows to the index of the
        structure it belongs to
    """
    if len(structures) == 0:
        raise ValueError("structures must not be empty!")
    energy_weights = _resolve_weights(energy_weight, structures, "energy_weight")
    force_weights = None if force_weight is None else _resolve_weights(force_weight, structures, "force_weight")
    rows = []
    owners = []
    for index, structure in enumerate(structures):
        rows.append(energy_weights[index] * featurizer(structure).sum(axis=0))
        owners.append(np.full(1, index))
        if force_weights is not None:
            grad = featurizer.gradient(structure)
            rows.append(-force_weights[index] * grad.reshape(3 * len(structure), -1))
            owners.append(np.full(3 * len(structure), index))
    return np.vstack(rows), np.concatenate(owners)


def leverage_scores(
    matrix: np.ndarray,
    regularization: float = 1e-8,
    tikhonov: np.ndarray | None = None,
) -> np.ndarray:
    """Diagonal of the regularized hat matrix :math:`A (A^T A + \\lambda \\Gamma^T \\Gamma)^{-1} A^T`.

    These are the row-level scores :math:`h_i` of Eq. 19 and 20 of the paper, whose hat matrix
    :math:`H_\\lambda = \\widetilde{A} (\\beta \\widetilde{A}^T \\widetilde{A} + \\Sigma_0^{-1})^{-1}
    \\widetilde{A}^T` carries a likelihood precision :math:`\\beta` and a prior precision
    :math:`\\Sigma_0^{-1} = \\lambda \\Gamma^T \\Gamma`.  Dividing that by :math:`\\beta` shows the correspondence:
    this function returns :math:`\\beta` times the paper's scores when called with `regularization`
    :math:`\\lambda / \\beta`.  Since structures are drawn with probabilities normalized over the pool (Eq. 22 and
    23), that factor cancels and :math:`\\beta` need not be known.

    With `regularization` at its default the scores are, to numerical accuracy, the classical leverage scores of
    Eq. 17 and 18, which do not depend on :math:`\\Gamma` at all.  The paper's working definition instead uses the
    smoothness prior of its fit, which :meth:`.Featurizer.smoothness_prior` provides, together with a
    `regularization` of the order the fit uses.

    Args:
        matrix (:class:`numpy.ndarray`): ``(n_rows, n_features)`` weighted design matrix :math:`\\widetilde{A}`
        regularization (:class:`float`): Tikhonov parameter :math:`\\lambda`; with 0 the classical (pseudo-inverse)
            leverage scores with singular values below numerical rank tolerance discarded are returned.  Scores are
            insensitive to the exact value over many orders of magnitude.
        tikhonov (:class:`numpy.ndarray` or None): ``(n_features,)`` diagonal of the regularization operator
            :math:`\\Gamma`; identity if not given

    Returns:
        :class:`numpy.ndarray`: ``(n_rows,)`` leverage scores, each in ``[0, 1]``
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"matrix must be 2D, not of shape {matrix.shape}!")
    if regularization < 0:
        raise ValueError(f"regularization must be non-negative, not {regularization}!")
    if tikhonov is not None:
        tikhonov = np.asarray(tikhonov, dtype=float)
        if tikhonov.shape != (matrix.shape[1],) or (tikhonov <= 0).any():
            raise ValueError("tikhonov must be a vector of positive values, one per feature!")
        matrix = matrix / tikhonov
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    if regularization == 0:
        keep = s > s.max(initial=0.0) * max(matrix.shape) * np.finfo(float).eps
        return np.einsum("ik,ik->i", u[:, keep], u[:, keep])
    return u**2 @ (s**2 / (s**2 + regularization))


def configuration_leverage(
    structures: Sequence[Atoms],
    featurizer: Featurizer,
    energy_weight: Weight = 1.0,
    force_weight: Weight | None = None,
    regularization: float = 1e-8,
    tikhonov: np.ndarray | Literal["smoothness"] | None = "smoothness",
) -> np.ndarray:
    """Total leverage score of each structure.

    Sums the row-level leverage scores of all observations (energy and, if `force_weight` is given, forces)
    belonging to each structure, i.e. :math:`L_R = \\sum_{i \\in \\mathcal{I}_R} h_i` of Eq. 21 of the paper.
    Scores depend only on the feature geometry of the pool, not on reference labels.

    .. attention::
        The sum of Eq. 21 is extensive: a structure contributes one energy row of summed features and three force
        rows per atom, so a supercell scores far above the cell it repeats.  The paper states the assumption this
        rests on -- ASSYST cells are small and of comparable size, so :math:`|\\mathcal{I}_R|` hardly varies.  For a
        pool whose structures differ widely in size, make the rows intensive with per-structure weights, as in
        ``energy_weight=lambda s: 1 / len(s)``.

    Args:
        structures (:class:`collections.abc.Sequence` of :class:`ase.Atoms`): candidate pool
        featurizer (:class:`.Featurizer`): computes the per-atom features
        energy_weight (:class:`float`, :class:`collections.abc.Sequence` or callable): weight of energy rows, see
            :func:`.design_matrix`
        force_weight (:class:`float`, :class:`collections.abc.Sequence`, callable or None): weight of force rows;
            if None only energy rows enter, which is the paper's energy-CUR mode
        regularization (:class:`float`): Tikhonov parameter, see :func:`.leverage_scores`
        tikhonov (:class:`numpy.ndarray`, ``"smoothness"`` or None): diagonal regularization operator
            :math:`\\Gamma`, see :func:`.leverage_scores`.  ``"smoothness"``, the default, takes the smoothness
            prior of the featurizer (:meth:`.Featurizer.smoothness_prior`), None is the identity

    Returns:
        :class:`numpy.ndarray`: ``(len(structures),)`` non-negative structure scores
    """
    if isinstance(tikhonov, str):
        if tikhonov != "smoothness":
            raise ValueError(f"tikhonov must be an array, None or 'smoothness', not {tikhonov!r}!")
        tikhonov = featurizer.smoothness_prior()
    matrix, owners = design_matrix(structures, featurizer, energy_weight=energy_weight, force_weight=force_weight)
    scores = leverage_scores(matrix, regularization=regularization, tikhonov=tikhonov)
    return np.bincount(owners, weights=scores, minlength=len(structures))


__all__ = [
    "Weight",
    "design_matrix",
    "leverage_scores",
    "configuration_leverage",
]
