import pytest
from ase import Atoms
from assyst.crystals import pyxtal
from pyxtal.msg import AtomTypeError, ConformerError
from pyxtal.tolerance import Tol_matrix


def test_num_ions_and_species_length_mismatch_one():
    """ValueError must be raised if num_ions and species lengths should not match"""
    with pytest.raises(ValueError):
        pyxtal(1, species=["Fe"], num_ions=[1, 2])

    with pytest.raises(ValueError):
        pyxtal(1, species=["Fe", "Cr"], num_ions=[1])


def test_allow_exceptions_true_warns():
    """allow_exceptions=True should suppress the error and emit a warning!"""
    try:
        with pytest.warns(
            UserWarning,
            match=r"Groups \[193, 194\] could not be generated with stoichiometry Mg1!",
        ) as record:
            pyxtal([193, 194], ["Mg"], num_ions=[1], allow_exceptions=True)

        assert len(record) == 1, "warning count should be exactly 1!"
    except ValueError:
        pytest.fail("Error should not be raised when allow_exceptions=True is passed!")


def test_allow_exceptions_false_raises():
    """allow_exceptions=False should let the ValueError propagate!"""
    with pytest.raises(ValueError):
        pyxtal(194, ["Mg"], num_ions=[1], allow_exceptions=False)


def test_return_is_atoms_instance():
    """pyxtal should return an Atoms instance for scalar arguments!"""
    result = pyxtal(1, species=["Fe"], num_ions=[1])
    assert isinstance(result, Atoms), "result should be an Atoms instance!"


def test_return_is_list_for_multiple_groups():
    """pyxtal should return a list when multiple space‑group numbers are supplied!"""
    result = pyxtal([1, 2], species=["Fe"], num_ions=[1])
    assert isinstance(result, list), "result should be a list when multiple groups are supplied!"


def test_return_is_list_when_repeat_given():
    """pyxtal should return a list when the repeat argument is used!"""
    result = pyxtal(1, species=["Fe"], num_ions=[1], repeat=5)
    assert isinstance(result, list), "result should be a list when repeat is given!"


def test_repeat_length_matches_requested():
    """pyxtal should produce exactly the requested number of structures when repeat is set!"""
    result = pyxtal(1, species=["Fe"], num_ions=[1], repeat=5)
    assert len(result) == 5, "length of result should match the repeat value!"


def test_repeat_elements_are_dicts():
    """pyxtal should return a list of dicts when repeat is used!"""
    result = pyxtal(1, species=["Fe"], num_ions=[1], repeat=5)
    assert all(isinstance(d, dict) for d in result), "every element in result should be a dict!"


def test_molecular_species_generates_whole_molecules():
    """Species named by a molecular formula should be placed as whole molecules!"""
    atoms = pyxtal(1, species=["H2O"], num_ions=[2], rng=0)
    assert isinstance(atoms, Atoms), "result should be an Atoms instance!"
    symbols = atoms.get_chemical_symbols()
    assert len(atoms) == 6, "two water molecules should give six atoms!"
    assert symbols.count("O") == 2, "there should be one O per molecule!"
    assert symbols.count("H") == 4, "there should be two H per molecule!"


def test_molecular_species_as_molecule_instance():
    """pymatgen Molecule instances should be accepted as molecular species!"""
    from pymatgen.core import Molecule

    water = Molecule(["O", "H", "H"], [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
    atoms = pyxtal(1, species=[water], num_ions=[1], rng=0)
    assert sorted(atoms.get_chemical_symbols()) == ["H", "H", "O"], "one water molecule should give H2O!"


def test_atomic_species_still_supported():
    """Plain element species must keep producing atomic crystals!"""
    atoms = pyxtal(1, species=["Fe", "Cr"], num_ions=[1, 1], rng=0)
    assert sorted(atoms.get_chemical_symbols()) == ["Cr", "Fe"], "atomic species should be placed as single atoms!"


def test_mixed_atomic_and_molecular_species():
    """Atoms mixed with molecules should be placed as single atoms next to whole molecules!"""
    atoms = pyxtal(14, species=["H2O", "Na", "Cl"], num_ions=[4, 2, 2], rng=0)
    symbols = atoms.get_chemical_symbols()
    assert len(atoms) == 16, "four waters, two Na and two Cl should give sixteen atoms!"
    assert symbols.count("O") == 4, "there should be one O per water!"
    assert symbols.count("H") == 8, "there should be two H per water!"
    assert symbols.count("Na") == 2, "Na must stay a single atom!"
    assert symbols.count("Cl") == 2, "Cl must stay a single atom!"


def test_lowercase_molecule_name_is_molecular():
    """Molecule names without capitals or digits, like 'benzene', must still be treated as molecules!"""
    atoms = pyxtal(1, species=["benzene"], num_ions=[1], rng=0)
    symbols = atoms.get_chemical_symbols()
    assert len(atoms) == 12, "one benzene molecule should give twelve atoms!"
    assert symbols.count("C") == 6, "benzene should contain six C!"
    assert symbols.count("H") == 6, "benzene should contain six H!"


def test_pyxtal_molecule_instance_is_molecular():
    """pyxtal_molecule instances should be accepted as molecular species!"""
    from pyxtal.molecule import pyxtal_molecule

    atoms = pyxtal(1, species=[pyxtal_molecule("H2O")], num_ions=[1], rng=0)
    assert sorted(atoms.get_chemical_symbols()) == ["H", "H", "O"], "one water molecule should give H2O!"


@pytest.mark.parametrize(
    "species, expected",
    [
        (["benzene", "Fe"], ["C"] * 6 + ["Fe"] + ["H"] * 6),
        (["C", "CH4"], ["C", "C", "H", "H", "H", "H"]),
    ],
)
def test_mixed_species_detected_by_element_symbol(species, expected):
    """Element symbols are atoms and everything else is a molecule, so these lists are mixed!"""
    atoms = pyxtal(1, species=species, num_ions=[1, 1], rng=0)
    assert sorted(atoms.get_chemical_symbols()) == expected, "atoms and molecules should both be placed whole!"


# minimum distances no structure can satisfy, so pyxtal.from_random gives up and raises RuntimeError
_IMPOSSIBLE_TOLERANCE = {"tm": Tol_matrix(("Fe", "Fe", 50.0)), "max_count": 1}


def test_molecule_incompatible_with_group_raises_value_error():
    """A molecule whose point group fits no Wyckoff site of the group must raise ValueError, not pyxtal's error!"""
    with pytest.raises(ValueError, match="Symmetry group 225 incompatible"):
        pyxtal(225, ["H2O"], [1], rng=0)


def test_molecule_incompatible_with_group_is_skipped():
    """allow_exceptions=True should skip incompatible molecular groups and keep the compatible ones!"""
    with pytest.warns(UserWarning, match=r"Groups \[225, 4\] could not be generated with stoichiometry H2O1!") as record:
        result = pyxtal([1, 225, 4], ["H2O"], [1], rng=0, allow_exceptions=True)
    ours = [w for w in record if "stoichiometry" in str(w.message)]
    assert len(ours) == 1, "only the incompatible groups should warn!"
    assert [r["symmetry"] for r in result] == [1], "the compatible group should still be generated!"


def test_give_up_raises_value_error():
    """pyxtal giving up after max_count attempts must raise ValueError for a single structure!"""
    with pytest.raises(ValueError, match="gave up on symmetry group 2 with stoichiometry Fe2") as info:
        pyxtal(2, ["Fe"], [2], rng=0, **_IMPOSSIBLE_TOLERANCE)
    assert isinstance(info.value.__cause__, RuntimeError), "pyxtal's RuntimeError should be chained!"


def test_give_up_is_skipped_and_marked_in_single_warning():
    """With allow_exceptions=True, one warning lists all failed groups and marks those pyxtal gave up on!"""
    with pytest.warns(UserWarning) as record:
        result = pyxtal([2, 194, 1], ["Fe"], [1], rng=0, allow_exceptions=True, **_IMPOSSIBLE_TOLERANCE)
    assert result == [], "no structure can satisfy the tolerance!"
    messages = [str(w.message) for w in record if "stoichiometry" in str(w.message)]
    assert messages == [
        "Groups [2 (gave up), 194, 1 (gave up)] could not be generated with stoichiometry Fe1!"
    ], "there should be one warning per call, however many groups pyxtal gives up on!"


@pytest.mark.parametrize("error", [AtomTypeError, ConformerError])
def test_other_pyxtal_errors_propagate(monkeypatch, error):
    """pyxtal errors about bad input must not be mistaken for an incompatible group!"""

    def from_random(self, **kwargs):
        raise error("bad input")

    monkeypatch.setattr("assyst.crystals._pyxtal.from_random", from_random)
    with pytest.raises(error):
        pyxtal([1, 2], ["Fe"], [1], allow_exceptions=True)


@pytest.mark.parametrize("kwargs, expected", [({}, 10), ({"max_count": 3}, 3)])
def test_max_count_is_number_of_attempts(monkeypatch, kwargs, expected):
    """pyxtal must give up after exactly max_count attempts, 10 by default!"""
    import pyxtal as pyxtal_package

    attempts = []
    original = pyxtal_package.random_crystal

    def random_crystal(*args, **kw):
        attempts.append(1)
        return original(*args, **kw)

    monkeypatch.setattr(pyxtal_package, "random_crystal", random_crystal)
    with pytest.raises(ValueError, match="gave up"):
        pyxtal(2, ["Fe"], [1], rng=0, tm=_IMPOSSIBLE_TOLERANCE["tm"], **kwargs)
    assert len(attempts) == expected, "pyxtal should try max_count times before giving up!"
