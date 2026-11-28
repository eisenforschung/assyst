"""Per-atom features of a structure, the input of every leverage score."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from ase import Atoms

from ...neighbors import neighbor_list


class Featurizer(ABC):
    """Compute per-atom features of a structure.

    Features must be linear in the sense that the total energy of a structure is modeled as
    :math:`E = \\sum_i c \\cdot B_i` with one coefficient vector :math:`c` shared by all structures.
    """

    @abstractmethod
    def __call__(self, structure: Atoms) -> np.ndarray:
        """Compute per-atom features.

        Args:
            structure (:class:`ase.Atoms`): structure to featurize

        Returns:
            :class:`numpy.ndarray`: ``(len(structure), n_features)`` array of per-atom features
        """
        pass

    def gradient(self, structure: Atoms) -> np.ndarray:
        """Compute position gradients of the summed features.

        Element ``[k, a, f]`` is :math:`\\partial (\\sum_i B_{if}) / \\partial r_{ka}`, i.e. the negative force design
        row of atom `k` along direction `a`.  Optional; required only to build design matrices with force rows.

        Args:
            structure (:class:`ase.Atoms`): structure to featurize

        Returns:
            :class:`numpy.ndarray`: ``(len(structure), 3, n_features)`` array of gradients
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement feature gradients.")

    def smoothness_prior(self) -> np.ndarray | None:
        """Diagonal of the smoothness operator :math:`\\Gamma`, one entry per feature.

        Entry `k` is the effective degree :math:`\\gamma_k` of feature `k`.  It penalizes the rough, high-degree
        directions of a fit (Eq. 11 of the paper) and enters the regularized leverage scores as the prior precision
        :math:`\\Sigma_0^{-1} = \\lambda \\Gamma^T \\Gamma`, see :func:`.leverage_scores`.  Entries must be positive.

        Optional; a featurizer whose features carry no notion of degree returns None and its scores are computed
        with :math:`\\Gamma = 1`.

        Returns:
            :class:`numpy.ndarray` or None: ``(n_features,)`` degrees, or None if the features have no degrees
        """
        return None


@dataclass(frozen=True, eq=True)
class RadialFeaturizer(Featurizer):
    """Species-resolved two-body radial basis features.

    For a central atom of species `a` the feature vector holds a constant channel (one per species, capturing the
    atomic reference energy) and, per neighbor species `b`, the radial sums
    :math:`\\phi^{abn}_i = \\sum_{j \\in a_i, |r_{ij}| < r_c} g_n(|r_{ij}|)` over Bessel basis functions
    :math:`g_n(r) = \\sin(n \\pi r / r_c) / r \\cdot f_c(r)` with the smooth cutoff
    :math:`f_c(r) = (1 + \\cos(\\pi r / r_c)) / 2`.

    This is equivalent to a two-body linear ACE and meant as a cheap, dependency-free stand-in for the full ACE basis
    used in the paper.
    """

    elements: tuple[str, ...]
    """Elements the featurizer accepts; determines the feature layout and must cover all featurized structures."""
    n_radial: int = 8
    """Number of radial basis functions per species pair."""
    cutoff: float = 5.0
    """Cutoff radius in Å."""

    def __post_init__(self):
        if len(self.elements) == 0:
            raise ValueError("elements must not be empty!")
        if len(set(self.elements)) != len(self.elements):
            raise ValueError(f"elements must be unique, not {self.elements}!")
        if self.n_radial < 1:
            raise ValueError(f"n_radial must be at least 1, not {self.n_radial}!")
        if self.cutoff <= 0:
            raise ValueError(f"cutoff must be positive, not {self.cutoff}!")

    @property
    def n_features(self) -> int:
        """Total number of features per atom."""
        s = len(self.elements)
        return s * (1 + s * self.n_radial)

    def smoothness_prior(self, power: float = 1.0) -> np.ndarray:
        """Effective degree of each feature, i.e. ``(1 + n)**power`` for the `n`-th radial function.

        The radial index `n` is the degree of this basis; there is no angular part, so the paper's :math:`w_L` has
        nothing to weight here.  The constant channel of a species is its one-body term and carries degree zero, so
        it is penalized as ``1``, rather than left as an unpenalized direction.

        Args:
            power (:class:`float`): exponent applied to the degrees; ``1`` is the plain degree

        Returns:
            :class:`numpy.ndarray`: ``(n_features,)`` positive degrees
        """
        degrees = np.concatenate(
            [[0.0], np.tile(np.arange(1, self.n_radial + 1), len(self.elements))]
        )
        return np.tile(1 + degrees, len(self.elements)) ** power

    def _species_indices(self, structure: Atoms) -> np.ndarray:
        index = {e: i for i, e in enumerate(self.elements)}
        try:
            return np.array([index[s] for s in structure.symbols])
        except KeyError as e:
            raise ValueError(f"Structure contains element {e} not covered by featurizer {self}!") from None

    def _basis(self, distances: np.ndarray) -> np.ndarray:
        r = distances[:, None]
        k = np.arange(1, self.n_radial + 1)[None, :] * np.pi / self.cutoff
        smooth_cutoff = (1 + np.cos(np.pi * r / self.cutoff)) / 2
        return np.sin(k * r) / r * smooth_cutoff

    def _basis_derivative(self, distances: np.ndarray) -> np.ndarray:
        r = distances[:, None]
        k = np.arange(1, self.n_radial + 1)[None, :] * np.pi / self.cutoff
        smooth_cutoff = (1 + np.cos(np.pi * r / self.cutoff)) / 2
        d_smooth_cutoff = -np.pi / (2 * self.cutoff) * np.sin(np.pi * r / self.cutoff)
        radial = np.sin(k * r) / r
        d_radial = k * np.cos(k * r) / r - np.sin(k * r) / r**2
        return d_radial * smooth_cutoff + radial * d_smooth_cutoff

    def _pair_columns(self, species: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """First feature column of the radial block of each pair, resolved by central and neighbor species."""
        block = 1 + len(self.elements) * self.n_radial
        return species[i] * block + 1 + species[j] * self.n_radial

    def __call__(self, structure: Atoms) -> np.ndarray:
        species = self._species_indices(structure)
        features = np.zeros((len(structure), self.n_features))
        block = 1 + len(self.elements) * self.n_radial
        features[np.arange(len(structure)), species * block] = 1.0
        i, j, d = neighbor_list("ijd", structure, self.cutoff)
        if len(i) > 0:
            columns = self._pair_columns(species, i, j)[:, None] + np.arange(self.n_radial)[None, :]
            np.add.at(features, (i[:, None], columns), self._basis(d))
        return features

    def gradient(self, structure: Atoms) -> np.ndarray:
        species = self._species_indices(structure)
        grad = np.zeros((len(structure), 3, self.n_features))
        i, j, d, D = neighbor_list("ijdD", structure, self.cutoff)
        if len(i) > 0:
            # D points from atom i to atom j, so a pair contributes +g'(d) D/d to the gradient wrt j and -g'(d) D/d
            # to the gradient wrt i
            values = D[:, :, None] / d[:, None, None] * self._basis_derivative(d)[:, None, :]
            columns = (self._pair_columns(species, i, j)[:, None] + np.arange(self.n_radial)[None, :])[:, None, :]
            directions = np.arange(3)[None, :, None]
            np.add.at(grad, (j[:, None, None], directions, columns), values)
            np.add.at(grad, (i[:, None, None], directions, columns), -values)
        return grad


__all__ = [
    "Featurizer",
    "RadialFeaturizer",
]
