"""Linear Atomic Cluster Expansion features, the kind of basis the paper selects on.

Needs `pyace <https://github.com/ICAMS/python-ace>`__; everything else in :mod:`assyst.subset.leverage` works without
it.
"""

import os
from dataclasses import dataclass, fields
from functools import lru_cache
from typing import Union

import numpy as np
from ase import Atoms
from pyiron_snippets.import_alarm import ImportAlarm

from .featurizers import Featurizer

with ImportAlarm(
    "AceFeaturizer requires pyace; install with 'pip install assyst[ace]', "
    "'conda install -c conda-forge python-ace' or from https://github.com/ICAMS/python-ace",
    raise_exception=True,
) as ace_alarm:
    import pyace
    from pyace.atomicenvironment import aseatoms_to_atomicenvironment
    from pyace.linearacefit import compute_nfunc_func_ind_shift


PACEMAKER_FUNCTIONS = {
    "UNARY": {"nradmax_by_orders": (15, 6, 4, 3, 2, 2), "lmax_by_orders": (0, 3, 3, 2, 2, 1)},
    "BINARY": {"nradmax_by_orders": (15, 6, 3, 2, 2, 1), "lmax_by_orders": (0, 3, 2, 1, 1, 0)},
    "TERNARY": {"nradmax_by_orders": (15, 3, 3, 2, 1), "lmax_by_orders": (0, 2, 2, 1, 1)},
    "ALL": {"nradmax_by_orders": (15, 3, 2, 1, 1), "lmax_by_orders": (0, 2, 2, 1, 1)},
}
"""Basis shape per bond block that ``pacemaker -t`` writes into its ``input.yaml`` template.

A copy of the template pyace ships (verified against python-ace 0.4.0).  The tests read the installed template and
compare, so that a change upstream fails loudly instead of leaving this default silently misdescribed.
"""

BASIS_FIELDS = ("n_radial", "l_max", "cutoff", "radial_base", "radial_parameters", "n_functions_per_element")
"""Fields of :class:`.AceFeaturizer` that specify a basis; a potential file replaces all of them."""


@ace_alarm
def _load_basis(potential: str):
    """Read a B-basis from a potential file, passing on what went wrong and what the file might be instead."""
    try:
        return pyace.ACEBBasisSet(potential)
    except Exception as e:
        raise ValueError(
            f"Could not read a B-basis from {potential}: {e}. pacemaker writes a B-basis as "
            "'output_potential.yaml'; a '.yace' file holds the C-tilde basis instead, which cannot give B-basis "
            "projections."
        ) from e


def _potential_fingerprint(potential: str) -> tuple[int, int]:
    """Size and modification time of a potential file, to tell a rewritten file from the one that was read.

    pacemaker overwrites ``output_potential.yaml`` on every fit, so the path alone does not identify a basis.
    """
    info = os.stat(potential)
    return info.st_size, info.st_mtime_ns


def _functions_block(featurizer: "AceFeaturizer") -> dict:
    """The ``functions`` section of the pyace configuration."""
    if featurizer.n_radial is None:
        functions = {block: dict(spec) for block, spec in PACEMAKER_FUNCTIONS.items()}
    else:
        block = "UNARY" if len(featurizer.elements) == 1 else "ALL"
        functions = {block: {"nradmax_by_orders": featurizer.n_radial, "lmax_by_orders": featurizer.l_max}}
    functions = {b: {k: list(v) for k, v in spec.items()} for b, spec in functions.items()}
    if featurizer.n_functions_per_element is not None:
        functions["number_of_functions_per_element"] = featurizer.n_functions_per_element
    return functions


def _ace_engine(featurizer: "AceFeaturizer"):
    """Build the (expensive, unpicklable) pyace objects for a featurizer and keep them cached.

    Held outside :class:`.AceFeaturizer` so that it stays a plain, picklable dataclass.  A featurizer that reads a
    potential file is cached together with the fingerprint of that file, so that a refit under the same name is
    picked up rather than served from the cache.
    """
    fingerprint = None if featurizer.potential is None else _potential_fingerprint(featurizer.potential)
    return _cached_ace_engine(featurizer, fingerprint)


@lru_cache(maxsize=4)
def _cached_ace_engine(featurizer: "AceFeaturizer", fingerprint: tuple[int, int] | None):
    if featurizer.potential is not None:
        basis = _load_basis(featurizer.potential)
        stored = tuple(basis.elements_name)
        if stored != tuple(featurizer.elements):
            raise ValueError(
                f"Potential {featurizer.potential} is fitted for elements {stored}, "
                f"but featurizer declares {tuple(featurizer.elements)}!"
            )
    else:
        configuration = pyace.create_multispecies_basis_config(
            {
                "elements": list(featurizer.elements),
                "deltaSplineBins": 0.001,
                # the embedding is the non-linearity and does not enter the B-basis projections at all; a linear one
                # is used so the featurizer matches the model that consumes it
                "embeddings": {"ALL": {"fs_parameters": [1, 1], "ndensity": 1, "npot": "FinnisSinclair"}},
                "bonds": {
                    "ALL": {
                        "NameOfCutoffFunction": "cos",
                        "dcut": 0.01,
                        "radbase": featurizer.radial_base,
                        "radparameters": list(featurizer.radial_parameters),
                        "rcut": featurizer.cutoff,
                    }
                },
                "functions": _functions_block(featurizer),
            }
        )
        basis = pyace.ACEBBasisSet(configuration)
    # the calculator keeps a raw pointer to the evaluator and the evaluator one to the basis, so all three have to
    # be kept alive together
    evaluator = pyace.ACEBEvaluator(basis)
    calculator = pyace.ACECalculator(evaluator)
    n_features, shifts = compute_nfunc_func_ind_shift(basis)
    return basis, evaluator, calculator, n_features, shifts


@dataclass(frozen=True, eq=True)
class AceFeaturizer(Featurizer):
    """Linear Atomic Cluster Expansion features, the kind of basis the paper selects on.

    Wraps the B-basis of `pyace <https://github.com/ICAMS/python-ace>`__: :meth:`~.AceFeaturizer.__call__` returns
    the per-atom B-basis projections and :meth:`~.AceFeaturizer.gradient` their position derivatives, so both
    energy-CUR and block-CUR selection work.  Species are laid out in blocks, one per element.

    This is *a* linear ACE basis, not the paper's own one: the paper fits with `ACEpotentials.jl`, i.e. a
    total-degree truncated basis (body order 3, ``totaldegree`` 17, ``rcut`` 6.5 Å) over Legendre radials in an
    element-dependent distance transform, while pyace truncates per body order with ``nradmax``/``lmax`` over
    (by default) spherical Bessel radials.  The selection math of :mod:`assyst.subset.leverage` does not care which
    linear basis it scores on, but the scores of the two are not numerically identical.

    By default the basis is the one ``pacemaker -t`` writes into its ``input.yaml`` template
    (:data:`.PACEMAKER_FUNCTIONS`), but *without* its ``number_of_functions_per_element`` filter, so the full basis
    is used.  Set :attr:`.n_functions_per_element` to truncate it the way a template-generated fit would; that is
    worth doing for large pools, since the untruncated basis has 945 functions for a unary and 4452 for a binary
    system.

    An existing potential can be used as the basis specification instead, which is the way to score structures on
    exactly the basis a fit already uses::

        featurizer = AceFeaturizer.from_potential("output_potential.yaml")

    .. attention::
        This class needs additional dependencies!
        Install `pyace` with ``pip install assyst[ace]``, ``conda install -c conda-forge python-ace`` or from
        `Github <https://github.com/ICAMS/python-ace>`__.
    """

    elements: tuple[str, ...]
    """Elements the featurizer accepts; determines the feature layout and must cover all featurized structures."""
    n_radial: tuple[int, ...] | None = None
    """Number of radial functions per body order, i.e. ``nradmax_by_orders``; its length sets the body order.

    ``None`` uses the per-block :data:`.PACEMAKER_FUNCTIONS` defaults, otherwise the given shape applies to all bonds.
    """
    l_max: tuple[int, ...] | None = None
    """Maximum angular momentum per body order, i.e. ``lmax_by_orders``; must be as long as :attr:`.n_radial`."""
    cutoff: float = 7.0
    """Cutoff radius in Å; the ``pacemaker -t`` default."""
    radial_base: str = "SBessel"
    """Radial basis family passed to pyace."""
    radial_parameters: tuple[float, ...] = (5.25,)
    """Parameters of the radial basis family, i.e. ``radparameters``."""
    n_functions_per_element: int | None = None
    """Keep only this many functions per element, i.e. ``number_of_functions_per_element``; ``None`` keeps all."""
    potential: str | None = None
    """Path to a B-basis potential file to take the basis from; overrides all other basis settings.

    Prefer :meth:`.from_potential`, which fills :attr:`.elements` from the file.
    """

    @classmethod
    def from_potential(cls, potential: Union[str, "os.PathLike"], **kwargs) -> "AceFeaturizer":
        """Take the basis from an existing ACE potential, so structures are scored on the basis a fit already uses.

        Args:
            potential (str): path to a B-basis potential file, i.e. pacemaker's ``output_potential.yaml``; the
                ``.yace`` C-tilde files written for LAMMPS cannot provide B-basis projections
            **kwargs: passed to the constructor; the basis settings of :data:`.BASIS_FIELDS` are refused, since the
                file is the basis and the fields would not describe it

        Returns:
            :class:`.AceFeaturizer`: featurizer over the elements the potential was fitted for
        """
        potential = str(potential)
        if not os.path.exists(potential):
            raise FileNotFoundError(f"No such potential file: {potential}!")
        return cls(elements=tuple(_load_basis(potential).elements_name), potential=potential, **kwargs)

    @ace_alarm
    def __post_init__(self):
        if len(self.elements) == 0:
            raise ValueError("elements must not be empty!")
        if len(set(self.elements)) != len(self.elements):
            raise ValueError(f"elements must be unique, not {self.elements}!")
        # pyace lays the species blocks out in sorted order, whatever order they are given in, so two featurizers
        # that differ only in that order must not compare unequal and build two engines for the same basis
        object.__setattr__(self, "elements", tuple(sorted(self.elements)))
        if self.n_functions_per_element is not None and self.n_functions_per_element < 1:
            raise ValueError(
                f"n_functions_per_element must be positive, not {self.n_functions_per_element}!"
            )
        if self.cutoff <= 0:
            raise ValueError(f"cutoff must be positive, not {self.cutoff}!")
        if self.potential is not None:
            if not os.path.exists(self.potential):
                raise FileNotFoundError(f"No such potential file: {self.potential}!")
            given = [
                field.name
                for field in fields(self)
                if field.name in BASIS_FIELDS and getattr(self, field.name) != field.default
            ]
            if given:
                raise ValueError(
                    f"The basis comes from {self.potential}, so {', '.join(given)} must not be given as well; "
                    "the fields of this featurizer would not describe the basis it uses!"
                )
            return
        if (self.n_radial is None) != (self.l_max is None):
            raise ValueError("n_radial and l_max must be given together, or neither of them!")
        if self.n_radial is None:
            return
        if len(self.n_radial) != len(self.l_max):
            raise ValueError(
                f"n_radial and l_max must be of same length, not {self.n_radial} and {self.l_max}!"
            )
        if len(self.n_radial) == 0:
            raise ValueError("n_radial must not be empty!")
        if any(n < 1 for n in self.n_radial):
            raise ValueError(f"n_radial must be positive, not {self.n_radial}!")
        if any(lmax < 0 for lmax in self.l_max):
            raise ValueError(f"l_max must be non-negative, not {self.l_max}!")
        if self.l_max[0] != 0:
            raise ValueError(f"The rank-1 block is radial only, so l_max[0] must be 0, not {self.l_max[0]}!")

    @property
    def n_features(self) -> int:
        """Total number of basis functions over all species."""
        return _ace_engine(self)[3]

    def smoothness_prior(self, l_weight: float = 1.5, power: float = 1.0) -> np.ndarray:
        """Effective degree of each basis function, i.e. ``(1 + sum(n_t + l_weight * l_t))**power``.

        Builds the paper's smoothness operator :math:`\\Gamma` from the radial and angular indices of the B-basis
        functions, with the mixed degree of Eq. 7, so that regularized leverage scores can be computed as in
        Eq. 19::

            scores = configuration_leverage(pool, featurizer, regularization=lam,
                                            tikhonov=featurizer.smoothness_prior())

        The degrees are shifted by one, so that the lowest function is penalized as ``1`` instead of ``0``.  The
        paper gives neither the exponent of the prior nor the regularization strength :math:`\\lambda` it fits with
        (both come out of the Bayesian fit of `ACEpotentials.jl`), hence the defaults here are the plain degrees of
        Eq. 7 with its :math:`w_L = 1.5`.

        Args:
            l_weight (:class:`float`): weight :math:`w_L` of the angular indices against the radial ones
            power (:class:`float`): exponent applied to the degrees; ``1`` is the plain mixed degree

        Returns:
            :class:`numpy.ndarray`: ``(n_features,)`` positive degrees, laid out like the features
        """
        basis, _, _, n_features, shifts = _ace_engine(self)
        degrees = np.zeros(n_features)
        for element, shift in enumerate(shifts):
            functions = list(basis.basis_rank1[element]) + list(basis.basis[element])
            for index, function in enumerate(functions):
                degrees[shift + index] = sum(n + l_weight * l for n, l in zip(function.ns, function.ls))
        return (1 + degrees) ** power

    def _evaluate(self, structure: Atoms, gradient: bool):
        basis, _, calculator, _, shifts = _ace_engine(self)
        unknown = set(structure.symbols) - set(self.elements)
        if unknown:
            raise ValueError(f"Structure contains elements {sorted(unknown)} not covered by featurizer {self}!")
        environment = aseatoms_to_atomicenvironment(
            structure, cutoff=basis.cutoffmax, elements_mapper_dict=basis.elements_to_index_map
        )
        calculator.compute(environment, compute_projections=True, compute_b_grad=gradient)
        return environment, calculator, shifts

    def __call__(self, structure: Atoms) -> np.ndarray:
        environment, calculator, shifts = self._evaluate(structure, gradient=False)
        features = np.zeros((len(structure), self.n_features))
        for atom, (species, projection) in enumerate(zip(environment.species_type, calculator.projections)):
            features[atom, shifts[species]: shifts[species] + len(projection)] = projection
        return features

    def gradient(self, structure: Atoms) -> np.ndarray:
        _, calculator, _ = self._evaluate(structure, gradient=True)
        # pyace returns the force per unit coefficient, i.e. the negative gradient, as (atoms, features, directions)
        return -np.asarray(calculator.forces_bfuncs).transpose((0, 2, 1))


__all__ = [
    "AceFeaturizer",
    "PACEMAKER_FUNCTIONS",
]
