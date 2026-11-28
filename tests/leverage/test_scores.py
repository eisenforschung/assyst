import numpy as np
import pytest
from ase.build import bulk

from assyst.subset.leverage import (
    Featurizer,
    RadialFeaturizer,
    configuration_leverage,
    design_matrix,
    leverage_scores,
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

def test_configuration_leverage_sums_to_the_effective_degrees_of_freedom(copper):
    """Eq. 21 only regroups the rows of Eq. 19, so the structure scores must still add up to their total."""
    featurizer = RadialFeaturizer(("Cu",), n_radial=3)
    structures = [copper, copper.repeat((1, 2, 1)), copper.repeat((1, 1, 2))]
    regularization = 1e-4
    matrix, _ = design_matrix(structures, featurizer)
    singular = np.linalg.svd(matrix / featurizer.smoothness_prior(), compute_uv=False)

    scores = configuration_leverage(structures, featurizer, regularization=regularization)
    assert scores.shape == (3,)
    assert (scores > 0).all(), "Energy rows always carry the constant channel, so scores must be positive!"
    assert abs(scores.sum() - (singular**2 / (singular**2 + regularization)).sum()) < 1e-9, \
        "Summed structure scores must equal the effective degrees of freedom of the design matrix!"


def test_configuration_leverage_does_not_depend_on_the_pool_order(pool, rng):
    """A structure's score is a property of it and the pool, not of where in the pool it sits."""
    featurizer = RadialFeaturizer(("Al", "Cu"), n_radial=4)
    permutation = rng.permutation(len(pool))
    np.testing.assert_allclose(
        configuration_leverage([pool[i] for i in permutation], featurizer),
        configuration_leverage(pool, featurizer)[permutation],
        atol=1e-12,
        err_msg="Scores must permute with the pool, not change with it!",
    )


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


# --- correspondence with the paper ---

def test_leverage_scores_match_paper_hat_matrix(rng):
    """Eq. 19 of the paper carries a likelihood precision beta, which only scales the scores.

    ``H_lambda = A (beta A^T A + lambda G^T G)^-1 A^T`` equals ``beta^-1`` times what this module computes with
    ``regularization = lambda / beta``, so the probabilities of Eq. 22 and 23 do not depend on beta at all.
    """
    matrix = rng.normal(size=(25, 6))
    gamma = np.linspace(1.0, 3.0, 6)
    regularization, beta = 0.3, 7.0
    paper = np.diag(
        matrix @ np.linalg.solve(beta * matrix.T @ matrix + regularization * np.diag(gamma**2), matrix.T)
    )
    scores = leverage_scores(matrix, regularization=regularization / beta, tikhonov=gamma)
    np.testing.assert_allclose(
        scores, beta * paper, atol=1e-12,
        err_msg="Scores must be the diagonal of the paper's regularized hat matrix, up to the factor beta!",
    )
    np.testing.assert_allclose(
        scores / scores.sum(), paper / paper.sum(), atol=1e-12,
        err_msg="The selection probabilities must not depend on beta!",
    )


def test_configuration_leverage_takes_the_smoothness_prior_by_default(pool):
    """The default regularization operator is the featurizer's smoothness prior, not the identity."""
    featurizer = RadialFeaturizer(("Al", "Cu"), n_radial=4)
    prior = featurizer.smoothness_prior()
    np.testing.assert_allclose(
        configuration_leverage(pool, featurizer, regularization=1.0),
        configuration_leverage(pool, featurizer, regularization=1.0, tikhonov=prior),
        err_msg="'smoothness' must use the prior the featurizer provides!",
    )
    assert not np.allclose(
        configuration_leverage(pool, featurizer, regularization=1.0),
        configuration_leverage(pool, featurizer, regularization=1.0, tikhonov=None),
    ), "The prior must actually change the scores where the regularization is strong enough to matter!"
    with pytest.raises(ValueError, match="smoothness"):
        configuration_leverage(pool, featurizer, tikhonov="nonsense")


def test_configuration_leverage_without_a_prior(copper):
    """A featurizer that reports no degrees falls back to the identity, rather than failing."""
    assert CountFeaturizer().smoothness_prior() is None
    structures = [copper, copper.repeat((1, 2, 1))]
    np.testing.assert_allclose(
        configuration_leverage(structures, CountFeaturizer()),
        configuration_leverage(structures, CountFeaturizer(), tikhonov=None),
    )


def test_design_matrix_per_structure_weights(copper):
    """The weights of Eq. 9 are per configuration, so a scalar, a sequence and a callable must agree."""
    featurizer = RadialFeaturizer(("Cu",), n_radial=3)
    structures = [copper, copper.repeat((1, 2, 1))]
    reference, _ = design_matrix(structures, featurizer, energy_weight=2.0, force_weight=0.1)
    for energy_weight in ([2.0, 2.0], np.full(2, 2.0), lambda s: 2.0):
        matrix, _ = design_matrix(structures, featurizer, energy_weight=energy_weight, force_weight=0.1)
        np.testing.assert_allclose(matrix, reference, err_msg="Equal weights must give an equal design matrix!")

    weights = [1.0, 3.0]
    matrix, _ = design_matrix(structures, featurizer, energy_weight=weights)
    for index, weight in enumerate(weights):
        np.testing.assert_allclose(matrix[index], weight * featurizer(structures[index]).sum(axis=0))

    forces, _ = design_matrix(structures, featurizer, force_weight=lambda s: 0.5 / len(s))
    rows = 1 + 3 * len(copper)
    np.testing.assert_allclose(
        forces[1:rows],
        -0.5 / len(copper) * featurizer.gradient(copper).reshape(3 * len(copper), -1),
        err_msg="A callable force weight must be evaluated per structure!",
    )

    for bad in (np.ones(3), lambda s: -1.0, np.inf):
        with pytest.raises(ValueError):
            design_matrix(structures, featurizer, energy_weight=bad)


def test_configuration_leverage_is_extensive(copper):
    """Eq. 21 sums over rows, so scores grow with cell size unless the rows are made intensive.

    The paper notes the assumption behind that -- ASSYST cells are small and of comparable size.  Per-structure
    weights lift it: with an energy row per atom, a supercell and the cell it repeats become the same observation.
    """
    featurizer = RadialFeaturizer(("Cu",), n_radial=4)
    structures = [copper, copper.repeat((2, 2, 2))]
    extensive = configuration_leverage(structures, featurizer)
    assert extensive[1] / extensive[0] > 10, "The plain sum of Eq. 21 must scale with the number of rows!"
    intensive = configuration_leverage(structures, featurizer, energy_weight=lambda s: 1 / len(s))
    np.testing.assert_allclose(
        intensive[1], intensive[0], rtol=1e-10,
        err_msg="Per-atom rows must score a supercell like the cell it repeats!",
    )
