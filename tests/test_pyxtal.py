import pytest
from ase import Atoms
from assyst.crystals import pyxtal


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


def test_mixed_atomic_and_molecular_species_raises():
    """Mixing atoms and molecules is not supported and must raise!"""
    with pytest.raises(ValueError, match="Mixed crystals are not supported"):
        pyxtal(1, species=["H2O", "Fe"], num_ions=[1, 1])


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


@pytest.mark.parametrize("species", [["benzene", "Fe"], ["Co", "CO"]])
def test_mixed_species_detected_by_element_symbol(species):
    """Element symbols are atoms and everything else is a molecule, so these lists are mixed and must raise!"""
    with pytest.raises(ValueError, match="Mixed crystals are not supported"):
        pyxtal(1, species=species, num_ions=[1, 1])
