import unittest
from unittest.mock import patch
from math import inf

import pytest
from hypothesis import given, strategies as st
import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.data import atomic_numbers

from assyst.perturbations import rattle, element_scaled_rattle, stretch, Rattle, Stretch, Series, RandomChoice, perturb
from tests.strategies.strategies import random_element_structures


class TestPerturbations(unittest.TestCase):

    def setUp(self):
        """Create a simple Atoms object for testing."""
        self.structure = Atoms('H2', positions=[[0, 0, 0], [0.74, 0, 0]], cell=[10, 10, 10])
        self.single_atom_structure = Atoms('H', positions=[[0, 0, 0]], cell=[10, 10, 10])

    def test_rattle_modifies_positions(self):
        """Test that rattle modifies the positions of the atoms."""
        original_positions = self.structure.get_positions().copy()
        rattled_structure = rattle(self.structure.copy(), sigma=0.1)
        rattled_positions = rattled_structure.get_positions()
        self.assertFalse(np.allclose(original_positions, rattled_positions))

    def test_rattle_raises_value_error_for_single_atom(self):
        """Test that rattle raises a ValueError for a single-atom structure."""
        with self.assertRaises(ValueError):
            rattle(self.single_atom_structure.copy(), sigma=0.1)

    def test_rattle_returns_different_structure_on_multiple_calls(self):
        """Test that rattle returns distinct values on subsequent calls with same input."""
        positions1 = rattle(self.structure.copy(), sigma=1).positions
        positions2 = rattle(self.structure.copy(), sigma=1).positions
        self.assertTrue(not np.array_equal(positions1, positions2))

    def test_stretch_modifies_cell(self):
        """Test that stretch modifies the cell of the structure."""
        original_cell = self.structure.get_cell().copy()
        stretched_structure = stretch(self.structure.copy(), hydro=0.1, shear=0.1)
        stretched_cell = stretched_structure.get_cell()
        self.assertFalse(np.allclose(original_cell, stretched_cell))

    def test_rattle_class(self):
        """Test the Rattle class."""
        rattle_pert = Rattle(sigma=0.1)
        rattled_structure = rattle_pert(self.structure.copy())
        self.assertIn('rattle(0.1)', rattled_structure.info['perturbation'])

    def test_rattle_class_records_step(self):
        """Test that applying a perturbation also records it under 'step'."""
        rattle_pert = Rattle(sigma=0.1)
        rattled_structure = rattle_pert(self.structure.copy())
        self.assertEqual(rattled_structure.info['step'], 'rattle(0.1)')

    def test_series_records_last_step(self):
        """Test that a Series records only its last step under 'step', unlike the cumulative 'perturbation'."""
        series = Series((Rattle(sigma=0.1), Stretch(hydro=0.1, shear=0.1)))
        result = series(self.structure.copy())
        self.assertEqual(result.info['step'], str(Stretch(hydro=0.1, shear=0.1)))
        self.assertEqual(result.info['perturbation'], 'rattle(0.1)+stretch(hydro=0.1, shear=0.1)')

    def test_rattle_class_supercell(self):
        """Test the Rattle class with create_supercells=True."""
        rattle_pert = Rattle(sigma=0.1, create_supercells=True)
        rattled_structure = rattle_pert(self.single_atom_structure.copy())
        self.assertEqual(len(rattled_structure), 8)

    def test_stretch_class(self):
        """Test the Stretch class."""
        stretch_pert = Stretch(hydro=0.1, shear=0.1)
        stretched_structure = stretch_pert(self.structure.copy())
        self.assertIn('stretch(hydro=0.1, shear=0.1)', stretched_structure.info['perturbation'])

    def test_series_class(self):
        """Test the Series class."""
        rattle_pert = Rattle(sigma=0.1)
        stretch_pert = Stretch(hydro=0.1, shear=0.1)
        series_pert = Series((rattle_pert, stretch_pert))
        perturbed_structure = series_pert(self.structure.copy())
        self.assertIn('rattle(0.1)+stretch(hydro=0.1, shear=0.1)', perturbed_structure.info['perturbation'])

    def test_series_addition(self):
        """Test the addition of perturbations."""
        rattle_pert = Rattle(sigma=0.1)
        stretch_pert = Stretch(hydro=0.1, shear=0.1)
        series_pert = rattle_pert + stretch_pert
        perturbed_structure = series_pert(self.structure.copy())
        self.assertIn('rattle(0.1)+stretch(hydro=0.1, shear=0.1)', perturbed_structure.info['perturbation'])

    def test_random_choice_class(self):
        """Test the RandomChoice class."""
        rattle_pert = Rattle(sigma=0.1)
        stretch_pert = Stretch(hydro=0.1, shear=0.1)

        # choice_a is rattle, choice_b is stretch
        # Use a Generator and mock its random method
        with patch('numpy.random.default_rng') as mock_rng_factory:
            # We want default_rng to return a mock when called with None (from RandomChoice)
            # but maybe something more real or another mock when called from stretch.

            mock_rng = mock_rng_factory.return_value
            # For the call in RandomChoice
            mock_rng.random.return_value = 0.8

            # For the calls in stretch (if it uses the same mock)
            mock_rng.choice.return_value = np.array([1, 1, 1])
            mock_rng.uniform.return_value = np.array([0.05, 0.05, 0.05])

            random_pert = RandomChoice(rattle_pert, stretch_pert, chance=0.5)

            # With random()=0.8, 0.8 > 0.5 is true, so choice_a (rattle) should be called.
            mock_rng.random.return_value = 0.8
            perturbed_structure_A = random_pert(self.structure.copy())
            self.assertIn('rattle(0.1)', perturbed_structure_A.info['perturbation'])
            self.assertNotIn('stretch', perturbed_structure_A.info['perturbation'])

            # With random()=0.2, 0.2 > 0.5 is false, so choice_b (stretch) should be called.
            mock_rng.random.return_value = 0.2
            perturbed_structure_B = random_pert(self.structure.copy())
            self.assertIn('stretch(hydro=0.1, shear=0.1)', perturbed_structure_B.info['perturbation'])
            self.assertNotIn('rattle', perturbed_structure_B.info['perturbation'])

    def test_perturb(self):
        """Test the perturb function."""
        structures = [self.structure.copy() for _ in range(3)]
        perturbations = [Rattle(sigma=0.1), Stretch(hydro=0.1, shear=0.1)]

        perturbed_structures = list(perturb(structures, perturbations))

        self.assertEqual(len(perturbed_structures), 6)  # 3 structures * 2 perturbations

    def test_perturb_with_filter(self):
        """Test the perturb function with a filter."""
        structures = [self.structure.copy()]
        perturbations = [Rattle(sigma=0.1)]

        # This filter should always return False
        false_filter = lambda s: False

        perturbed_structures = list(perturb(structures, perturbations, filters=false_filter))
        self.assertEqual(len(perturbed_structures), 0)

    def test_perturb_value_error(self):
        """Test that perturb handles ValueError."""
        structures = [self.single_atom_structure.copy()]
        perturbations = [Rattle(sigma=0.1, create_supercells=False)]  # This will raise ValueError

        # The ValueError from Rattle should be caught, and no structures should be yielded.
        perturbed_structures = list(perturb(structures, perturbations))
        self.assertEqual(len(perturbed_structures), 0)

    def test_stretch_strain_distribution(self):
        """Test that stretch applies strain within the correct ranges."""
        for _ in range(10):  # Repeat test 10 times with different random values
            hydro = np.random.uniform(0.05, 0.3)
            shear = np.random.uniform(0.05, 0.3)
            minimum_strain = np.random.uniform(1e-4, 1e-2)

            # Ensure hydro and shear are greater than minimum_strain
            hydro = max(hydro, minimum_strain + 1e-3)
            shear = max(shear, minimum_strain + 1e-3)

            original_cell = self.structure.get_cell().copy()
            stretched_structure = stretch(self.structure.copy(), hydro=hydro, shear=shear, minimum_strain=minimum_strain)
            stretched_cell = stretched_structure.get_cell()

            strain_modifier = np.linalg.inv(original_cell) @ stretched_cell

            epsilon = strain_modifier - np.identity(3)

            self.assertTrue(np.allclose(epsilon, epsilon.T), "Strain matrix should be symmetric")

            # Check diagonal elements
            diag_strains = np.diag(epsilon)
            for strain_val in diag_strains:
                self.assertTrue(minimum_strain <= abs(strain_val) <= hydro)

            # Check off-diagonal elements
            off_diag_indices = np.triu_indices(3, k=1)
            off_diag_strains = epsilon[off_diag_indices]
            for strain_val in off_diag_strains:
                self.assertTrue(minimum_strain <= abs(strain_val) <= shear)

    def test_perturbation_info_concatenation(self):
        """Test that perturbation info is concatenated."""
        rattle_pert = Rattle(sigma=0.1)
        stretch_pert = Stretch(hydro=0.1, shear=0.1)

        structure = self.structure.copy()
        structure = rattle_pert(structure)
        structure = stretch_pert(structure)

        self.assertIn('rattle(0.1)+stretch(hydro=0.1, shear=0.1)', structure.info['perturbation'])

    def _diagonal_strains(self, original, stretched):
        epsilon = np.linalg.inv(original.cell.array) @ stretched.cell.array - np.identity(3)
        return np.diag(epsilon), epsilon[np.triu_indices(3, k=1)]

    def test_stretch_coupling_true_scales_uniformly(self):
        """Test that coupling=True scales all axes by one factor within range and keeps fractional positions."""
        structure = Atoms('Cu3', scaled_positions=[[0, 0, 0], [0.3, 0.1, 0.5], [0.6, 0.7, 0.2]],
                          cell=[[3.0, 0.2, 0.1], [0.4, 3.5, 0.3], [0.2, 0.5, 4.0]], pbc=True)
        hydro, minimum_strain = 0.5, 0.05
        signs = set()
        for seed in range(50):
            stretched = stretch(structure.copy(), hydro=hydro, shear=0.0, minimum_strain=minimum_strain,
                                coupling=True, rng=seed)
            factor = stretched.cell.array / structure.cell.array
            self.assertTrue(np.allclose(factor, factor[0, 0]), "All cell entries must be scaled by the same factor")
            self.assertTrue(minimum_strain <= abs(factor[0, 0] - 1) <= hydro)
            self.assertTrue(np.allclose(stretched.get_scaled_positions(), structure.get_scaled_positions()))
            signs.add(np.sign(factor[0, 0] - 1))
        self.assertEqual(signs, {-1.0, 1.0}, "Both compression and expansion must occur")

    def test_stretch_coupling_direction(self):
        """Test that a coupling direction fixes the ratios of the diagonal strains and scales the largest into range."""
        hydro, minimum_strain = 0.3, 0.01
        for direction in [(1, 1, 0), (2, -1, 0), np.array([0.0, 0.0, 5.0])]:
            d = np.asarray(direction, dtype=float)
            for seed in range(20):
                stretched = stretch(self.structure.copy(), hydro=hydro, shear=0.0, minimum_strain=minimum_strain,
                                    coupling=direction, rng=seed)
                diag, off = self._diagonal_strains(self.structure, stretched)
                s = diag[np.argmax(np.abs(d))]
                self.assertTrue(minimum_strain <= abs(s) <= hydro)
                self.assertTrue(np.allclose(diag, s * d / np.abs(d).max()))
                self.assertTrue(np.allclose(off, 0))

    def test_stretch_coupling_keeps_independent_shear(self):
        """Test that shear strains are still drawn when the diagonal is coupled."""
        stretched = stretch(self.structure.copy(), hydro=0.1, shear=0.1, minimum_strain=0.01, coupling=True, rng=0)
        diag, off = self._diagonal_strains(self.structure, stretched)
        self.assertTrue(np.allclose(diag, diag[0]))
        self.assertTrue(np.all((0.01 <= np.abs(off)) & (np.abs(off) <= 0.1)))

    def test_stretch_coupling_invalid(self):
        """Test that invalid coupling values raise ValueError in the function and the class."""
        for coupling in [(0, 0, 0), (1, 1), (1, np.nan, 0), [[1, 1, 1]]]:
            with self.assertRaises(ValueError):
                stretch(self.structure.copy(), hydro=0.1, shear=0.1, coupling=coupling)
            with self.assertRaises(ValueError):
                Stretch(hydro=0.1, shear=0.1, coupling=coupling)

    def test_stretch_class_coupling_str(self):
        """Test that the coupling appears in the perturbation string only when set."""
        self.assertEqual(str(Stretch(hydro=0.1, shear=0.0)), 'stretch(hydro=0.1, shear=0.0)')
        self.assertEqual(str(Stretch(hydro=0.1, shear=0.0, coupling=True)),
                         'stretch(hydro=0.1, shear=0.0, coupling=True)')
        self.assertEqual(str(Stretch(hydro=0.1, shear=0.0, coupling=np.array([1, 1, 0]))),
                         'stretch(hydro=0.1, shear=0.0, coupling=(1.0, 1.0, 0.0))')

    def test_stretch_options_keyword_only(self):
        """Test that minimum_strain, coupling and rng must be passed by keyword."""
        with self.assertRaises(TypeError):
            stretch(self.structure.copy(), 0.1, 0.1, 1e-3)
        with self.assertRaises(TypeError):
            Stretch(0.1, 0.1, 1e-3)


@pytest.fixture
def reference_dict():
    """
    Per‑element scaling factors that will be multiplied by the global
    ``sigma`` argument inside ``element_scaled_rattle``.
    """
    return {
        "H": 0.8,   # Å
        "C": 1.2,   # Å
        "O": 1.0,   # Å
    }


def test_element_scaled_rattle_raises_value_error_for_single_atom():
    """element_scaled_rattle should raise a ValueError for a single-atom structure."""
    single_atom_structure = Atoms('H', positions=[[0, 0, 0]], cell=[10, 10, 10])
    with pytest.raises(ValueError):
        element_scaled_rattle(single_atom_structure.copy(), sigma=0.1, reference={"H": 1})


def test_element_scaled_rattle_missing_reference_raises():
    """element_scaled_rattle should raise a ValueError if reference dict does not contain all elements!"""
    structure = bulk("Fe")
    bad_reference = {"Cu": 1.0}   # No entry for Fe
    with pytest.raises(ValueError, match="No value for element Fe"):
        element_scaled_rattle(structure.copy(), sigma=0.2, reference=bad_reference)


@given(random_element_structures(), st.floats(min_value=0.01, max_value=10))
def test_element_scaled_rattle_respects_element_specific_sigma(simple_structure, sigma):
    """
    For each element present in the structure we verify two things:

    1. The *mean* displacement of every Cartesian component is (close to) zero.
    2. The *standard deviation* of the displacement matches the expected
       ``sigma * reference[element]`` value.
    """
    unique_symbols = set(simple_structure.symbols)
    reference_dict = {sym: (i+1)/len(unique_symbols) for i, sym in enumerate(unique_symbols)}
    n_repeat = 500

    displacements = np.stack([
        element_scaled_rattle(simple_structure.copy(), sigma, reference_dict).positions
        - simple_structure.positions for _ in range(n_repeat)
    ])
    displacements = displacements.transpose([1, 0, 2])

    for sym, disp in zip(simple_structure.symbols, displacements):
        element_sigma = sigma * reference_dict[sym]
        # Instead of fancy hypothesis testing, just check that mean and variance are within five times their standard
        # error, implying they should almost never fail
        assert np.allclose(disp.mean(axis=0), 0.0,
                           atol=5 * element_sigma / np.sqrt(n_repeat))
        assert np.allclose(disp.var(axis=0),  element_sigma**2,
                           atol=5 * np.sqrt(2 * sigma**4 / (n_repeat - 1)))


if __name__ == '__main__':
    unittest.main()
