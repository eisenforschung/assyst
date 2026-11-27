import numpy as np
import pytest
from ase.build import bulk

from assyst.subset.leverage import (
    Featurizer,
    RadialFeaturizer,
    configuration_leverage,
    design_matrix,
    leverage_scores,
    select,
)

# --- leverage_scores ---

def brute_force_scores(matrix, regularization, tikhonov=None):
    if tikhonov is None:
        tikhonov = np.ones(matrix.shape[1])
    hat = matrix @ np.linalg.solve(
        matrix.T @ matrix + regularization * np.diag(tikhonov**2), matrix.T
    )
    return np.diag(hat)


def test_leverage_scores_match_hat_matrix(rng):
    matrix = rng.normal(size=(20, 5))
    for regularization in (1e-6, 1e-2, 1.0):
        np.testing.assert_allclose(
            leverage_scores(matrix, regularization=regularization),
            brute_force_scores(matrix, regularization),
            atol=1e-12,
            err_msg="Leverage scores must equal the diagonal of the regularized hat matrix!",
        )


def test_leverage_scores_tikhonov(rng):
    matrix = rng.normal(size=(20, 5))
    tikhonov = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    np.testing.assert_allclose(
        leverage_scores(matrix, regularization=0.1, tikhonov=tikhonov),
        brute_force_scores(matrix, 0.1, tikhonov),
        atol=1e-12,
        err_msg="Tikhonov vector must act as a diagonal regularization operator!",
    )


def test_leverage_scores_classical(rng):
    matrix = rng.normal(size=(20, 5))
    scores = leverage_scores(matrix, regularization=0)
    np.testing.assert_allclose(
        scores,
        np.diag(matrix @ np.linalg.pinv(matrix)),
        atol=1e-12,
        err_msg="Unregularized scores must be the diagonal of the classical hat matrix!",
    )
    assert abs(scores.sum() - 5) < 1e-12, "Classical scores must sum to the rank of the matrix!"


def test_leverage_scores_rank_deficient(rng):
    matrix = rng.normal(size=(20, 5))
    matrix[:, 4] = matrix[:, 0]
    scores = leverage_scores(matrix, regularization=0)
    assert abs(scores.sum() - 4) < 1e-9, "Scores of a rank-deficient matrix must sum to its rank!"


def test_leverage_scores_bounds(rng):
    matrix = rng.normal(size=(30, 8))
    for regularization in (0, 1e-8, 1e-2):
        scores = leverage_scores(matrix, regularization=regularization)
        assert (scores >= 0).all() and (scores <= 1 + 1e-12).all(), "Scores must lie in [0, 1]!"


def test_leverage_scores_trace(rng):
    matrix = rng.normal(size=(30, 8))
    regularization = 0.1
    s = np.linalg.svd(matrix, compute_uv=False)
    assert abs(
        leverage_scores(matrix, regularization=regularization).sum()
        - (s**2 / (s**2 + regularization)).sum()
    ) < 1e-12, "Scores must sum to the effective degrees of freedom!"


def test_leverage_scores_duplicate_rows(rng):
    matrix = rng.normal(size=(10, 4))
    matrix[5] = matrix[3]
    scores = leverage_scores(matrix, regularization=1e-3)
    assert abs(scores[3] - scores[5]) < 1e-12, "Identical rows must have identical scores!"


def test_leverage_scores_zero_matrix():
    for regularization in (0, 1e-3):
        np.testing.assert_array_equal(
            leverage_scores(np.zeros((5, 3)), regularization=regularization),
            np.zeros(5),
            err_msg="Zero rows must have zero score!",
        )


def test_leverage_scores_input_validation(rng):
    matrix = rng.normal(size=(10, 4))
    with pytest.raises(ValueError):
        leverage_scores(np.zeros(5))
    with pytest.raises(ValueError):
        leverage_scores(matrix, regularization=-1)
    with pytest.raises(ValueError):
        leverage_scores(matrix, tikhonov=np.ones(3))
    with pytest.raises(ValueError):
        leverage_scores(matrix, tikhonov=-np.ones(4))


# --- design_matrix ---

def test_design_matrix_energy_rows(copper):
    featurizer = RadialFeaturizer(("Cu",), n_radial=3)
    structures = [copper, copper.repeat((1, 2, 1))]
    matrix, owners = design_matrix(structures, featurizer, energy_weight=2.0)
    assert matrix.shape == (2, featurizer.n_features)
    np.testing.assert_array_equal(owners, [0, 1])
    np.testing.assert_allclose(
        matrix[0],
        2.0 * featurizer(copper).sum(axis=0),
        err_msg="Energy row must be the weighted sum of per-atom features!",
    )


def test_design_matrix_force_rows(copper):
    featurizer = RadialFeaturizer(("Cu",), n_radial=3)
    matrix, owners = design_matrix([copper], featurizer, force_weight=0.1)
    assert matrix.shape == (1 + 3 * len(copper), featurizer.n_features)
    assert (owners == 0).all()
    np.testing.assert_allclose(
        matrix[1:],
        -0.1 * featurizer.gradient(copper).reshape(3 * len(copper), -1),
        err_msg="Force rows must be the weighted negative feature gradients!",
    )


def test_design_matrix_empty():
    with pytest.raises(ValueError):
        design_matrix([], RadialFeaturizer(("Cu",)))


class CountFeaturizer(Featurizer):
    """Minimal custom featurizer: one constant channel per atom, no gradients."""

    def __call__(self, structure):
        return np.ones((len(structure), 1))


def test_custom_featurizer(copper):
    """Any Featurizer subclass plugs in; only force rows need gradients."""
    structures = [copper, copper.repeat((1, 2, 1))]
    matrix, owners = design_matrix(structures, CountFeaturizer())
    np.testing.assert_array_equal(matrix, [[len(copper)], [2 * len(copper)]])
    np.testing.assert_array_equal(owners, [0, 1])
    assert len(select(structures, number=1, featurizer=CountFeaturizer(), rng=0)) == 1


def test_featurizer_without_gradient_rejects_force_rows(copper):
    with pytest.raises(NotImplementedError, match="CountFeaturizer"):
        design_matrix([copper], CountFeaturizer(), force_weight=0.1)


def test_design_matrix_fits_pair_potential(rng):
    """The featurizer spans pair potentials, so a linear fit on the design matrix must reproduce one."""
    from ase.calculators.morse import MorsePotential

    structures = []
    for _ in range(30):
        s = bulk("Cu", cubic=True, a=3.6 * rng.uniform(0.97, 1.15))
        s.rattle(stdev=0.05, rng=rng)
        structures.append(s)
    # ASE's Morse potential cuts off at rcut2 * r0 = 2.7 * 2.5
    featurizer = RadialFeaturizer(("Cu",), n_radial=12, cutoff=6.75)
    energies = []
    forces = []
    for s in structures:
        s.calc = MorsePotential(epsilon=0.3, r0=2.5, rho0=4)
        energies.append(s.get_potential_energy())
        forces.append(s.get_forces())

    matrix, _ = design_matrix(structures, featurizer, force_weight=0.1)
    targets = np.concatenate(
        [np.concatenate(([e], 0.1 * f.ravel())) for e, f in zip(energies, forces)]
    )
    coefficients = np.linalg.lstsq(matrix, targets, rcond=None)[0]
    residuals = matrix @ coefficients - targets
    energy_rows = np.concatenate([[True] + [False] * (3 * len(s)) for s in structures])
    assert np.sqrt((residuals[energy_rows] ** 2).mean()) < 1e-3, \
        "Linear fit on the design matrix must reproduce a pair potential's energies!"
    assert np.sqrt((residuals[~energy_rows] ** 2).mean()) / 0.1 < 5e-3, \
        "Linear fit on the design matrix must reproduce a pair potential's forces!"


# --- configuration_leverage ---

def test_configuration_leverage_shape_and_sign(copper):
    featurizer = RadialFeaturizer(("Cu",), n_radial=3)
    structures = [copper, copper.repeat((1, 2, 1)), copper.repeat((1, 1, 2))]
    scores = configuration_leverage(structures, featurizer)
    assert scores.shape == (3,)
    assert (scores > 0).all(), "Energy rows always carry the constant channel, so scores must be positive!"


def test_configuration_leverage_outlier(rng):
    """A structure far from an otherwise homogeneous pool must get the highest score."""
    pool = []
    for _ in range(10):
        s = bulk("Cu", cubic=True)
        s.rattle(stdev=0.01, rng=rng)
        pool.append(s)
    outlier = bulk("Cu", cubic=True, a=4.7)
    outlier.rattle(stdev=0.3, rng=rng)
    pool.append(outlier)
    featurizer = RadialFeaturizer(("Cu",), n_radial=4)
    for force_weight in (None, 0.1):
        scores = configuration_leverage(pool, featurizer, force_weight=force_weight)
        assert scores.argmax() == len(pool) - 1, "The outlier structure must have the highest leverage!"
