import numpy as np
import pytest

from assyst.subset.leverage import RadialFeaturizer


def test_featurizer_validation():
    with pytest.raises(ValueError):
        RadialFeaturizer(())
    with pytest.raises(ValueError):
        RadialFeaturizer(("Cu", "Cu"))
    with pytest.raises(ValueError):
        RadialFeaturizer(("Cu",), n_radial=0)
    with pytest.raises(ValueError):
        RadialFeaturizer(("Cu",), cutoff=0.0)


def test_featurizer_unknown_element(copper):
    with pytest.raises(ValueError):
        RadialFeaturizer(("Al",))(copper)


def test_featurizer_shape(copper, salt):
    featurizer = RadialFeaturizer(("Cu",), n_radial=4)
    assert featurizer.n_features == 1 + 4
    assert featurizer(copper).shape == (len(copper), featurizer.n_features)
    featurizer = RadialFeaturizer(("Cl", "Na"), n_radial=3)
    assert featurizer.n_features == 2 * (1 + 2 * 3)
    assert featurizer(salt).shape == (len(salt), featurizer.n_features)
    assert featurizer.gradient(salt).shape == (len(salt), 3, featurizer.n_features)


def test_featurizer_constant_channel(salt):
    featurizer = RadialFeaturizer(("Cl", "Na"), n_radial=2)
    block = 1 + 2 * 2
    totals = featurizer(salt).sum(axis=0)
    assert totals[0 * block] == 4.0, "Constant channel must count Cl atoms!"
    assert totals[1 * block] == 4.0, "Constant channel must count Na atoms!"


def test_featurizer_species_blocks(salt):
    featurizer = RadialFeaturizer(("Cl", "Na"), n_radial=2)
    features = featurizer(salt)
    block = 1 + 2 * 2
    chlorine = np.array([s == "Cl" for s in salt.symbols])
    assert (features[chlorine, block:] == 0).all(), "Cl atoms must only fill the Cl feature block!"
    assert (features[~chlorine, :block] == 0).all(), "Na atoms must only fill the Na feature block!"


def test_featurizer_isolated_atom():
    from ase import Atoms

    atom = Atoms("Cu", cell=[20, 20, 20], pbc=True)
    featurizer = RadialFeaturizer(("Cu",), n_radial=3, cutoff=4.0)
    np.testing.assert_array_equal(featurizer(atom), [[1.0, 0, 0, 0]])
    np.testing.assert_array_equal(featurizer.gradient(atom), np.zeros((1, 3, 4)))


def test_featurizer_permutation_invariance(salt, rng):
    featurizer = RadialFeaturizer(("Cl", "Na"), n_radial=3)
    permutation = rng.permutation(len(salt))
    np.testing.assert_allclose(
        featurizer(salt[permutation]),
        featurizer(salt)[permutation],
        atol=1e-12,
        err_msg="Per-atom features must permute with the atoms!",
    )


def test_featurizer_translation_invariance(copper):
    featurizer = RadialFeaturizer(("Cu",), n_radial=3)
    translated = copper.copy()
    translated.positions += [0.31, -1.7, 0.05]
    translated.wrap()
    np.testing.assert_allclose(
        featurizer(translated).sum(axis=0),
        featurizer(copper).sum(axis=0),
        atol=1e-10,
        err_msg="Summed features must be invariant under rigid translations!",
    )


@pytest.mark.parametrize("fixture", ["copper", "salt"])
def test_featurizer_gradient_finite_differences(fixture, request):
    structure = request.getfixturevalue(fixture)
    featurizer = RadialFeaturizer(tuple(sorted(set(structure.symbols))), n_radial=3, cutoff=4.0)
    gradient = featurizer.gradient(structure)
    step = 1e-5
    for atom in range(len(structure)):
        for direction in range(3):
            plus, minus = structure.copy(), structure.copy()
            plus.positions[atom, direction] += step
            minus.positions[atom, direction] -= step
            finite_difference = (featurizer(plus).sum(axis=0) - featurizer(minus).sum(axis=0)) / (2 * step)
            np.testing.assert_allclose(
                gradient[atom, direction],
                finite_difference,
                atol=1e-6,
                err_msg="Analytic gradient must match finite differences!",
            )


def test_radial_smoothness_prior():
    """The prior is the degree of each feature: the radial index, and zero for the one-body channel."""
    featurizer = RadialFeaturizer(("Al", "Cu"), n_radial=2)
    prior = featurizer.smoothness_prior()
    assert prior.shape == (featurizer.n_features,)
    assert (prior > 0).all(), "Every direction must be penalized, so that Gamma stays invertible!"
    block = 1 + 2 * 2
    np.testing.assert_array_equal(prior[:block], [1, 2, 3, 2, 3], err_msg="One-body channel first, then 1 + n!")
    np.testing.assert_array_equal(prior[:block], prior[block:], err_msg="Species blocks must repeat!")
    np.testing.assert_allclose(featurizer.smoothness_prior(power=2), prior**2)


def test_radial_featurizer_is_picklable(copper):
    """Featurizers travel to worker processes, so they must survive a round trip unchanged."""
    import pickle

    featurizer = RadialFeaturizer(("Cu",), n_radial=5, cutoff=4.5)
    restored = pickle.loads(pickle.dumps(featurizer))
    assert restored == featurizer
    np.testing.assert_allclose(restored(copper), featurizer(copper))
    np.testing.assert_allclose(restored.smoothness_prior(), featurizer.smoothness_prior())
