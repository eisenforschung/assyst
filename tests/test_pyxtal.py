import numpy as np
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


def _volumes_per_molecule(species, n, **kwargs):
    from pyxtal.molecule import pyxtal_molecule

    box = pyxtal_molecule(species[0]).volume
    result = pyxtal(1, species=species, num_ions=[n], repeat=20, rng=0, **kwargs)
    return np.array([r["atoms"].get_volume() / n for r in result]), box


def test_molecular_volume_factor_range_is_sampled():
    """A volume_factor range must give one volume per draw, spread over exactly that range of the box volume!"""
    volumes, box = _volumes_per_molecule(["H2O"], 2, volume_factor=(0.5, 1.0))
    factors = volumes / box
    assert np.all((factors >= 0.5 - 1e-9) & (factors <= 1.0 + 1e-9)), "factors must lie in the requested range!"
    assert len(np.unique(np.round(volumes, 6))) == len(volumes), "every structure should get its own volume!"


def test_molecular_default_volume_factor_is_range():
    """Without volume_factor, molecular crystals must be drawn from MOLECULAR_VOLUME_FACTOR, not at fixed volume!"""
    from assyst.crystals import MOLECULAR_VOLUME_FACTOR

    volumes, box = _volumes_per_molecule(["H2O"], 2)
    low, high = MOLECULAR_VOLUME_FACTOR
    factors = volumes / box
    assert np.all((factors >= low - 1e-9) & (factors <= high + 1e-9)), "default factors must lie in the default range!"
    assert np.ptp(factors) > 0.1 * (high - low), "default draws should spread over the range!"


@pytest.mark.parametrize("kw", ["volume_factor", "factor"])
def test_molecular_fixed_volume_factor(kw):
    """A single volume factor, given either way, must give exactly that multiple of the box volume every time!"""
    volumes, box = _volumes_per_molecule(["H2O"], 2, **{kw: 0.7})
    np.testing.assert_allclose(volumes / box, 0.7, err_msg="fixed factor should fix the volume!")


def test_atomic_default_volume_unchanged():
    """Atomic crystals keep pyxtal's own volume draw when volume_factor is not given!"""
    default = pyxtal(1, species=["Cu"], num_ions=[2], repeat=5, rng=0)
    explicit = pyxtal(1, species=["Cu"], num_ions=[2], repeat=5, rng=0, volume_factor=1.1)
    np.testing.assert_allclose(
        [r["atoms"].get_volume() for r in default],
        [r["atoms"].get_volume() for r in explicit],
        err_msg="default for atoms must equal pyxtal's own factor of 1.1 with no extra random draws!",
    )


def test_volume_factor_reproducible():
    """The same seed must give the same drawn volumes!"""
    a, _ = _volumes_per_molecule(["H2O"], 2, volume_factor=(0.5, 1.1))
    b, _ = _volumes_per_molecule(["H2O"], 2, volume_factor=(0.5, 1.1))
    np.testing.assert_array_equal(a, b, err_msg="volumes must not depend on anything but the seed!")


@pytest.mark.parametrize("bad", [0, -1.0, (1.1, 0.5), (0.0, 1.0), (0.5, 0.7, 0.9)])
def test_invalid_volume_factor_raises(bad):
    """Non-positive factors and unordered or malformed ranges must be rejected!"""
    with pytest.raises(ValueError, match="volume_factor"):
        pyxtal(1, species=["H2O"], num_ions=[1], volume_factor=bad)


def test_volume_factor_and_factor_both_raise():
    """Giving the factor twice is ambiguous and must raise!"""
    with pytest.raises(TypeError, match="not both"):
        pyxtal(1, species=["H2O"], num_ions=[1], volume_factor=0.7, factor=0.8)


def test_sample_passes_volume_factor():
    """sample() must hand volume_factor on to pyxtal, here as a fixed factor that sets every volume exactly!"""
    from pyxtal.molecule import pyxtal_molecule

    from assyst.crystals import sample

    box = pyxtal_molecule("H2O").volume
    structures = list(sample([{"H2O": 2}], spacegroups=[1, 2], volume_factor=[0.6, 0.6], rng=0, tolerance={}))
    assert len(structures) == 2, "both space groups should give a structure!"
    for atoms in structures:
        assert atoms.get_volume() / 2 == pytest.approx(0.6 * box), "sample() should apply the given factor!"
