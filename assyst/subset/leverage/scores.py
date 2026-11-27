"""Design matrix of a linear model and the leverage scores of its rows and structures."""

from typing import Sequence

import numpy as np
from ase import Atoms

from .featurizers import Featurizer


def design_matrix(
    structures: Sequence[Atoms],
    featurizer: Featurizer,
    energy_weight: float = 1.0,
    force_weight: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack per-structure observation rows of a linear model into a design matrix.

    Each structure contributes one energy row :math:`w_E \\sum_i B_i` and, if `force_weight` is given, ``3 len(s)``
    force rows :math:`-w_F \\partial (\\sum_i B_i) / \\partial r_{ka}`.

    Args:
        structures (:class:`collections.abc.Sequence` of :class:`ase.Atoms`): structures to featurize
        featurizer (:class:`.Featurizer`): computes the per-atom features
        energy_weight (:class:`float`): weight of energy rows
        force_weight (:class:`float` or None): weight of force rows; if None no force rows are included and the
            featurizer needs not implement :meth:`.Featurizer.gradient`

    Returns:
        ``(matrix, owners)``: the design matrix and an integer array mapping each of its rows to the index of the
        structure it belongs to
    """
    if len(structures) == 0:
        raise ValueError("structures must not be empty!")
    rows = []
    owners = []
    for index, structure in enumerate(structures):
        rows.append(energy_weight * featurizer(structure).sum(axis=0))
        owners.append(np.full(1, index))
        if force_weight is not None:
            grad = featurizer.gradient(structure)
            rows.append(-force_weight * grad.reshape(3 * len(structure), -1))
            owners.append(np.full(3 * len(structure), index))
    return np.vstack(rows), np.concatenate(owners)


def leverage_scores(
    matrix: np.ndarray,
    regularization: float = 1e-8,
    tikhonov: np.ndarray | None = None,
) -> np.ndarray:
    """Diagonal of the regularized hat matrix :math:`A (A^T A + \\lambda \\Gamma^T \\Gamma)^{-1} A^T`.

    Args:
        matrix (:class:`numpy.ndarray`): ``(n_rows, n_features)`` design matrix `A`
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
    energy_weight: float = 1.0,
    force_weight: float | None = None,
    regularization: float = 1e-8,
    tikhonov: np.ndarray | None = None,
) -> np.ndarray:
    """Total leverage score of each structure.

    Sums the row-level leverage scores of all observations (energy and, if `force_weight` is given, forces) belonging
    to each structure.  Scores depend only on the feature geometry of the pool, not on reference labels.

    Args:
        structures (:class:`collections.abc.Sequence` of :class:`ase.Atoms`): candidate pool
        featurizer (:class:`.Featurizer`): computes the per-atom features
        energy_weight (:class:`float`): weight of energy rows
        force_weight (:class:`float` or None): weight of force rows; if None only energy rows enter
        regularization (:class:`float`): Tikhonov parameter, see :func:`.leverage_scores`
        tikhonov (:class:`numpy.ndarray` or None): diagonal regularization operator, see :func:`.leverage_scores`

    Returns:
        :class:`numpy.ndarray`: ``(len(structures),)`` non-negative structure scores
    """
    matrix, owners = design_matrix(structures, featurizer, energy_weight=energy_weight, force_weight=force_weight)
    scores = leverage_scores(matrix, regularization=regularization, tikhonov=tikhonov)
    return np.bincount(owners, weights=scores, minlength=len(structures))


__all__ = [
    "design_matrix",
    "leverage_scores",
    "configuration_leverage",
]
