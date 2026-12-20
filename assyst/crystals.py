"""Crystal structure generation step of ASSYST."""

from dataclasses import dataclass
from collections.abc import Sequence
from itertools import product, islice
from warnings import catch_warnings, warn
from typing import Self, Iterable, Iterator, Literal, overload, Union

import numpy as np
from .filters import DistanceFilter
from .utils import update_uuid
from ase import Atoms
from pyxtal import pyxtal as _pyxtal
from pyxtal.msg import Comp_CompatibilityError
from pyxtal.tolerance import Tol_matrix
from pymatgen.core import Element, Molecule
from tqdm.auto import tqdm


def _get_real_spacegroup(s):
    """Use pyxtal to sniff spacegroup of generated crystals.

    The pyxtal object does not update the space group after a call to from_random, but keeps the requested one around.
    Since the generated atoms may actually be of higher symmetry, reinitialize here to make sure what we've got.
    """
    p = _pyxtal()
    p.from_seed(s.copy())
    return p.group.number


def _formula_string(species: Iterable[str], num_ions: Iterable[int]) -> str:
    """Render a stoichiometry as a chemical formula, e.g. ``('Cu', 'Ag'), (2, 1)`` to ``Cu2Ag1``."""
    return "".join(f"{s}{n}" for s, n in zip(species, num_ions))


def _structure_info(atoms: Atoms, group: int, repeat: int = 0) -> dict:
    """Metadata that every generated structure carries.

    Defined in one place so that all ways of drawing a structure describe it identically.
    """
    return {
        "symmetry": group,
        "repeat": repeat,
        "requested spacegroup": group,
        "spacegroup": _get_real_spacegroup(atoms),
    }


MOLECULAR_VOLUME_FACTOR = (0.5, 1.1)
"""Default range of pyxtal's volume factor for molecular crystals.

pyxtal estimates the cell volume of a molecular crystal as the factor times the summed volume of a padded box around
each molecule, without any random spread.  At pyxtal's default factor of 1.1 this gives cells 1.5-1.7x less dense than
experiment for H2O, NH3 and benzene; a factor of about 0.7 matches their experimental densities.  Drawing the factor
from this range covers roughly 0.7-1.6x the experimental volume.  Below about 0.4 pyxtal can take very long to place
larger molecules such as benzene.
"""


def _check_volume_factor(
    volume_factor: float | tuple[float, float] | list[float] | None,
) -> float | tuple[float, float] | None:
    """Return `volume_factor` with a range as a tuple; raise ValueError if it is not positive or not ordered."""
    if volume_factor is None:
        return None
    if isinstance(volume_factor, (tuple, list)):
        volume_factor = tuple(volume_factor)
        if len(volume_factor) != 2 or not 0 < volume_factor[0] <= volume_factor[1]:
            raise ValueError(f"volume_factor range must be (low, high) with 0 < low <= high, not {volume_factor}!")
    elif not volume_factor > 0:
        raise ValueError(f"volume_factor must be positive, not {volume_factor}!")
    return volume_factor


def pyxtal(
    group: Union[int, list[int]],
    species: tuple[str | Molecule],
    num_ions: tuple[int],
    dim: Literal[0, 1, 2, 3] = 3,
    repeat: int = 1,
    allow_exceptions: bool = True,
    rng: Union[int, np.random.Generator, None] = None,
    volume_factor: float | tuple[float, float] | None = None,
    **kwargs,
) -> Union[Atoms, list[dict]]:
    """
    Generate random crystal structures with PyXtal.

    `group` must be between 1 and the largest possible value for the given dimensionality:
        dim=3 => 1 - 230 (space groups)
        dim=2 => 1 -  80 (layer groups)
        dim=1 => 1 -  75 (rod groups)
        dim=0 => 1 -  58 (point groups)

    When `group` is passed as a :class:`list` of :class:`int` or `repeat>1`, generate multiple structures and return them in a :class:`list`
    of :class:`dict` containing the keys `atoms`, `symmetry` and `repeat` for the ASE structure, the symmetry group
    number and which iteration it is, respectively.

    `species` may also be a list of pyxtal molecule or strings specifing molecules recognized by pyxtal like "H2O".
    In this case all species must be molecules and pyxtal will be instructed to build a molecular crystal instead.
    Depending on the point group of the molecule this can significantly restrict the space groups which can be sampled.
    Test and tread with care.

    pyxtal sets the cell volume from the species and `volume_factor`.  For atomic crystals it already draws the volume
    per atom at random between covalent and van der Waals radii; for molecular crystals the volume is fixed by the
    factor alone.  Passing a range `(low, high)` as `volume_factor` draws a new factor uniformly from it for every
    structure, so that molecular crystals, too, are sampled over a range of densities.

    Args:
        group (list of int, or int): the symmetry group to generate or a list of them
        species (tuple of str or :class:`pymatgen.core.structure.Molecule`): which species to include, defines the stoichiometry together with `num_ions`
        num_ions (tuple of int): how many of each species to include, defines the stoichiometry together with `species`
        dim (int): dimensionality of the symmetry group, 0 is point groups, 1 is rod groups, 2 is layer groups and 3 is space groups
        repeat (:class:`int`): how many random structures to generate
        allow_exceptions (:class:`bool`): when generating multiple structures, silence errors when the requested stoichiometry and symmetry group are incompatible
        rng (:class:`int`, :class:`numpy.random.Generator`): seed or random number generator
        volume_factor (float or tuple of two floats, optional): scales the cell volume pyxtal estimates; if a tuple,
            a factor is drawn uniformly from this range for each structure; if None, use
            :data:`.MOLECULAR_VOLUME_FACTOR` for molecular crystals and pyxtal's default (1.1) for atomic ones
        **kwargs: passed to `pyxtal.pyxtal` function verbatim

    Returns:
        :class:`ase.Atoms`: the generated structure, if repeat==1 and only one symmetry group is requested
        :class:`list` of :class:`dict` of all generated structures, if repeat>1 or multiple symmetry groups are requested

    Raises:
        ValueError: if `species` and `num_ions` are not of the same length
        ValueError: if stoichiometry and symmetry group are incompatible and allow_exceptions==False or only one structure is requested
        ValueError: if only some of `species` are molecules
        ValueError: if `volume_factor` is not positive or not an ordered range
        TypeError: if both `volume_factor` and pyxtal's own `factor` keyword are given
    """

    if len(species) != len(num_ions):
        raise ValueError(
            "species and num_ions must be of same length, "
            f"not {species} and {num_ions}!"
        )
    def is_atom(name):
        return isinstance(name, str) and Element.is_valid_symbol(name)

    # anything that is not an element symbol is left to pyxtal to resolve as a molecule
    molecular = not any(is_atom(name) for name in species)
    if not molecular and not all(is_atom(name) for name in species):
        raise ValueError("All species must be all atoms or molecules. Mixed crystals are not supported yet.")
    if "factor" in kwargs:
        if volume_factor is not None:
            raise TypeError("Pass the volume factor either as volume_factor or as factor, not both!")
        volume_factor = kwargs.pop("factor")
    volume_factor = _check_volume_factor(volume_factor)
    if volume_factor is None and molecular:
        volume_factor = MOLECULAR_VOLUME_FACTOR
    stoich = _formula_string(species, num_ions)

    _rng = np.random.default_rng(rng)

    def generate(group):
        if isinstance(volume_factor, tuple):
            kwargs["factor"] = _rng.uniform(*volume_factor)
        elif volume_factor is not None:
            kwargs["factor"] = volume_factor
        s = _pyxtal(molecular=molecular)
        try:
            s.from_random(
                dim=dim,
                group=group,
                species=species,
                numIons=num_ions,
                random_state=_rng,
                **kwargs,
            )
        except Comp_CompatibilityError:
            if not allow_exceptions:
                raise ValueError(
                    f"Symmetry group {group} incompatible with stoichiometry {stoich}!"
                ) from None
            else:
                return None
        s = s.to_ase()
        update_uuid(s, step="pyxtal")
        s.wrap(center=(0, 0, 0))
        return s

    # return a single structure
    if repeat == 1 and isinstance(group, int):
        allow_exceptions = False
        return generate(group)
    else:
        structures = []
        if isinstance(group, int):
            group = [group]
        failed_groups = []
        for g in tqdm(group, desc="Spacegroups"):
            for i in range(repeat):
                s = generate(g)
                if s is None:
                    failed_groups.append(g)
                    continue
                structures.append({"atoms": s} | _structure_info(s, g, repeat=i))
        if len(failed_groups) > 0:
            warn(
                f"Groups [{', '.join(map(str, failed_groups))}] could not be generated with stoichiometry {stoich}!",
                stacklevel=2,
            )
        return structures


@dataclass(eq=True, frozen=True)
class Formulas(Sequence):
    """Simple helper to generate lists of structure compositions.

    :func:`.sample` is the intended consumer and expects an iterable of dictionaries, where each dictionary
    maps an element name to the number of atoms of this type in one structure.
    :class:`.Formulas` behaves as if it were such a tuple, but extends the basic python arithmetic operations to make
    building the list a bit simpler.

    The class can be initialized from any tuple of dictionaries.

    >>> el_manual = Formulas(({'Cu': 1}, {'Cu': 2}))

    :meth:`.range` is a helper class method that initializes `Formulas` for a single element and takes the same
    arguments as the builtin `range`.

    >>> Formulas.range('Cu', 3)
    Formulas(atoms=({'Cu': 0}, {'Cu': 1}, {'Cu': 2}))

    The zero is retained by default, but is ignored by :func:`sample` or can be
    removed explicitly with :meth:`.trim`.

    >>> Formulas.range('Cu', 3).trim() == el_manual
    True
    >>> Formulas.range('Cu', 1, 3) == el_manual
    True

    Addition is overloaded to the addition of the underlying tuples.

    >>> Formulas.range('Cu', 1, 5) == Formulas.range('Cu', 1, 3) + Formulas.range('Cu', 3, 5)
    True

    The bitwise or operation is akin to the inner product

    >>> Formulas.range('Cu', 1, 3) | Formulas.range('Ag', 1, 3)
    Formulas(atoms=({'Cu': 1, 'Ag': 1}, {'Cu': 2, 'Ag': 2}))

    >>> Formulas.range('Cu', 1, 3) * Formulas.range('Ag', 1, 3)
    Formulas(atoms=({'Cu': 1, 'Ag': 1}, {'Cu': 1, 'Ag': 2}, {'Cu': 2, 'Ag': 1}, {'Cu': 2, 'Ag': 2}))
    """

    atoms: tuple[dict[str, int], ...]

    @property
    def elements(self) -> set[str]:
        """Set of elements present in all formula units."""
        e: set[str] = set()
        for s in self.atoms:
            e = e.union(s.keys())
        return e

    @classmethod
    def range(cls, elements: str | Iterable[str], *range_args) -> Self:
        """Creates formulas with number of atoms as given by the builtin `range`.

        Multiple elements are combined as the outer product.

        Args:
            elements (:class:`str` or :class:`collections.abc.Iterable` of :class:`str`): element symbol(s) to generate formulas for
            *range_args: passed to the builtin :func:`range`; e.g. ``(1, 3)`` gives counts 1, 2
        """
        if isinstance(elements, str):
            return cls(tuple({elements: i} for i in range(*range_args)))
        formulas = [cls.range(e, *range_args) for e in elements]
        total = formulas[0]
        for f in formulas[1:]:
            total *= f
        return total

    def __add__(self, other: Self) -> Self:
        """Extend underlying list of stoichiometries."""
        return type(self)(self.atoms + other.atoms)

    def __or__(self, other: Self) -> Self:
        """Inner product of underlying stoichiometries.

        Truncates to the length of the shortest of the two element sequences.
        Must not share elements with other.elements."""
        assert self.elements.isdisjoint(
            other.elements
        ), "Can only or stoichiometries of different elements!"
        s = tuple(me | you for me, you in zip(self.atoms, other.atoms))
        return type(self)(s)

    def __mul__(self, other: Self) -> Self:
        """Outer product of underlying stoichiometries.

        Must not share elements with other.elements."""
        assert self.elements.isdisjoint(
            other.elements
        ), "Can only multiply stoichiometries of different elements!"
        s = tuple(me | you for me, you in product(self.atoms, other.atoms))
        return type(self)(s)

    # Sequence Impl'
    @overload
    def __getitem__(self, index: int) -> dict[str, int]: ...
    @overload
    def __getitem__(self, index: slice) -> Sequence[dict[str, int]]: ...
    def __getitem__(self, index):
        return self.atoms[index]

    def __len__(self) -> int:
        return len(self.atoms)

    def trim(self, min_atoms: int = 1, max_atoms: int | None = None) -> Self:
        """Returns a copy of itself with formulas with lesser or more atoms than given limits removed.

        Args:
            min_atoms (:class:`int`): minimum total number of atoms per formula (default: 1)
            max_atoms (:class:`int` or None): maximum total number of atoms per formula; if None, no upper limit is applied
        """
        if max_atoms is not None:
            return type(self)(
                tuple(f for f in self if min_atoms <= sum(f.values()) <= max_atoms)
            )
        else:
            return type(self)(tuple(f for f in self if min_atoms <= sum(f.values())))


def _stoichiometries(
    formulas: Iterable[dict[str, int]],
) -> Iterator[tuple[tuple[str, ...], tuple[int, ...]]]:
    """Split formulas into the (species, num_ions) pairs that :func:`.pyxtal` takes."""
    for stoich in formulas:
        # pyxtal never returns structures when one element with zero atoms is present, so filter here first for
        # robustness
        stoich = {e: n for e, n in stoich.items() if n > 0}
        if len(stoich) == 0:
            continue
        yield tuple(stoich.keys()), tuple(stoich.values())


def _draw_structures(grid, dim, tm, rng, volume_factor=None) -> Iterator[Atoms]:
    """Draw one structure per (formula, space group) pair in `grid`, in the order given.

    Pairs :mod:`pyxtal` cannot combine (stoichiometry incompatible with the group) are skipped, so a structure is
    not guaranteed per grid point.
    """
    for (elements, num_atoms), group in (bar := tqdm(grid)):
        bar.set_description(f"{_formula_string(elements, num_atoms)} ({group})")
        with catch_warnings(category=UserWarning, action="ignore"):
            try:
                atoms = pyxtal(
                    group, elements, num_atoms, dim=dim, tm=tm, rng=rng, volume_factor=volume_factor
                )
            except ValueError:
                # formula and space group are incompatible; pyxtal() raises instead of warning when only a
                # single structure is requested
                continue
        atoms.info.update(_structure_info(atoms, group))
        yield atoms


def sample(
    formulas: Formulas | Iterable[dict[str, int]],
    spacegroups: list[int] | tuple[int, ...] | Iterable[int] | None = None,
    min_atoms: int = 1,
    max_atoms: int = 10,
    max_structures: int | None = None,
    dim: Literal[0, 1, 2, 3] = 3,
    tolerance: (
        Literal["metallic", "atomic", "molecular", "vdW"] | DistanceFilter | dict
    ) = "metallic",
    shuffle: bool = False,
    rng: Union[int, np.random.Generator, None] = None,
    volume_factor: float | tuple[float, float] | None = None,
) -> Iterator[Atoms]:
    """
    Create symmetric random structures.

    Structures are drawn one at a time from the (formula x space group) grid.  By default the grid is walked in its
    natural order -- all requested space groups for the first formula, then all of them for the second, and so on --
    which is what ASSYST itself wants, since it consumes the whole set at once.  It is a poor fit for a consumer that
    pulls structures one at a time and stops early, though: such a consumer sees only the first formula.

    Pass `shuffle=True` for those: it walks the same grid in random order instead, so any prefix of the stream is a
    spread over all formulas and space groups.  The generated structures are the same either way, only the order
    differs.  In both cases formulas and space groups that :mod:`pyxtal` cannot combine are skipped, so fewer
    structures come out than the grid has points.

    Args:
        formulas (:class:`.Formulas` or :class:`collections.abc.Iterable` of :class:`dict` from :class:`str` to :class:`int`): :class:`list` of chemical formulas
        spacegroups (list of int): which space groups to generate
        min_atoms (int): do not generate structures smaller than this
        max_atoms (int): do not generate structures larger than this
        max_structures (int): generate at most this many structures
        dim (one of 0, 1, 2, or 3): the dimensionality of the structures to generate; if lower than 3 the code generates
            samples no longer from space groups, but from the subperiodic layer, rod, or point groups.
        tolerance (str, dict of elements to radii):
            specifies minimum allowed distances between atoms in generated structures;
            if str then it should be one values understood by :class:`pyxtal.tolerance.Tol_matrix`;
            if dict each value gives the minimum *radius* allowed for an atom, whether a given distance is allowed then
            depends on the sum of the radii of the respective elements
        shuffle (bool): draw (formula, space group) pairs in random order and generate one structure at a time,
            instead of one formula after the other
        rng (:class:`int`, :class:`numpy.random.Generator`): seed or random number generator
        volume_factor (float or tuple of two floats, optional): scales the cell volume pyxtal estimates, see
            :func:`.pyxtal`; a tuple draws a new factor from that range for every structure

    Yields:
        :class:`ase.Atoms`: random symmetric crystal structures
    """

    if not 0 <= dim <= 3:
        raise ValueError(f"dim must be in range [0, 3], not {dim}!")
    volume_factor = _check_volume_factor(volume_factor)

    # number of (sub-)periodic symmetry groups available in 0-3 dimensions
    max_group = [58, 75, 80, 230][dim]

    if spacegroups is None:
        spacegroups = range(1, max_group + 1)
    spacegroups = list(spacegroups)

    min_spg = min(spacegroups)
    max_spg = max(spacegroups)
    if min_spg <= 0 or max_group < max_spg:
        raise ValueError(
            f"spacegroups must be in range [1, {max_group}], not [{min_spg}, {max_spg}] (dim={dim})!"
        )

    tm: Tol_matrix | None
    match tolerance:
        case "metallic" | "atomic" | "molecular" | "vdW":
            tm = Tol_matrix(prototype=tolerance)
        case dict():
            tm = (
                DistanceFilter(tolerance).to_tol_matrix()
                if len(tolerance) > 0
                else None
            )
        case DistanceFilter():
            tm = tolerance.to_tol_matrix()
        case _:
            raise ValueError("invalid value tolerance={tolerance}!")

    formulas = Formulas(tuple(formulas)).trim(min_atoms, max_atoms)
    stoichiometries = list(_stoichiometries(formulas))
    grid = list(product(stoichiometries, spacegroups))
    # one generator for the whole grid: passing a seed straight to pyxtal() would reseed it on every draw
    rng = np.random.default_rng(rng)
    if shuffle:
        grid = [grid[i] for i in rng.permutation(len(grid))]
    yield from islice(_draw_structures(grid, dim, tm, rng, volume_factor), max_structures)


__all__ = [
    "MOLECULAR_VOLUME_FACTOR",
    "pyxtal",
    "Formulas",
    "sample",
]
