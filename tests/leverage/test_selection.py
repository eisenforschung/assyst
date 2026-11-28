import numpy as np
import pytest
from ase.build import bulk

from assyst.subset.leverage import (
    Featurizer,
    RadialFeaturizer,
    configuration_leverage,
    sample_without_replacement,
    select,
)


@pytest.fixture
def featurizer():
    return RadialFeaturizer(("Al", "Cu"), n_radial=4)


# --- sample_without_replacement ---

def test_sample_reproducible():
    weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    first = sample_without_replacement(weights, 3, rng=123)
    second = sample_without_replacement(weights, 3, rng=123)
    np.testing.assert_array_equal(first, second, err_msg="Equal seeds must give equal draws!")
    third = sample_without_replacement(weights, 3, rng=np.random.default_rng(123))
    np.testing.assert_array_equal(first, third, err_msg="Seed and equally seeded generator must agree!")


def test_sample_unique_and_in_range():
    weights = np.arange(1.0, 21.0)
    drawn = sample_without_replacement(weights, 20, rng=0)
    assert sorted(drawn) == list(range(20)), "Drawing everything must return every index exactly once!"


def test_sample_skips_zero_weights():
    weights = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    for seed in range(20):
        drawn = sample_without_replacement(weights, 2, rng=seed)
        assert set(drawn) == {1, 3}, "Zero weight structures must never be drawn!"
    with pytest.raises(ValueError):
        sample_without_replacement(weights, 3)


def test_sample_prefers_heavy_weights():
    weights = np.array([1e12, 1.0, 1.0, 1.0])
    for seed in range(20):
        assert sample_without_replacement(weights, 1, rng=seed)[0] == 0, \
            "An overwhelming weight must dominate the first draw!"


def test_sample_input_validation():
    with pytest.raises(ValueError):
        sample_without_replacement(np.array([1.0, -1.0]), 1)
    with pytest.raises(ValueError):
        sample_without_replacement(np.array([[1.0]]), 1)
    with pytest.raises(ValueError):
        sample_without_replacement(np.ones(3), 4)
    with pytest.raises(ValueError):
        sample_without_replacement(np.ones(3), -1)


# --- select ---

def test_select_fraction(pool, featurizer):
    indices = select(pool, fraction=0.3, featurizer=featurizer, rng=0)
    assert len(indices) == 6, "fraction must be rounded up to full structures!"
    assert len(set(indices)) == len(indices), "Selection must be without replacement!"
    assert all(0 <= i < len(pool) for i in indices)
    np.testing.assert_array_equal(
        indices, select(pool, fraction=0.3, featurizer=featurizer, rng=0), err_msg="Selection must be reproducible!"
    )


def test_select_number(pool, featurizer):
    assert len(select(pool, number=5, featurizer=featurizer, rng=0)) == 5
    assert sorted(select(pool, number=len(pool), featurizer=featurizer, rng=0)) == list(range(len(pool)))


def test_select_block_mode(pool, featurizer):
    """Block-CUR adds the force rows of Eq. 21, which must reweight the pool rather than only enlarge the matrix."""
    energy_scores = configuration_leverage(pool, featurizer)
    block_scores = configuration_leverage(pool, featurizer, force_weight=0.1)
    assert not np.allclose(energy_scores, block_scores), "Force rows must change the scores!"
    energy_order = np.argsort(energy_scores)[::-1]
    block_order = np.argsort(block_scores)[::-1]
    assert not np.array_equal(energy_order, block_order), "Force rows must change the ranking, not just the values!"
    assert block_scores.sum() > energy_scores.sum(), "Every force row adds leverage of its own!"


def test_select_input_validation(pool, featurizer):
    with pytest.raises(ValueError, match="featurizer"):
        select(pool, fraction=0.5)
    with pytest.raises(ValueError):
        select(pool, featurizer=featurizer)
    with pytest.raises(ValueError):
        select(pool, fraction=0.5, number=3, featurizer=featurizer)
    with pytest.raises(ValueError):
        select(pool, fraction=0.0, featurizer=featurizer)
    with pytest.raises(ValueError):
        select(pool, fraction=1.5, featurizer=featurizer)


class ConstantFeaturizer(Featurizer):
    """One constant channel per atom, so that every structure scores the same and selection stays cheap."""

    def __call__(self, structure):
        return np.ones((len(structure), 1))


@pytest.mark.parametrize(
    "size, fraction, expected",
    [(100, 0.07, 7), (100, 0.55, 55), (50, 0.14, 7), (84, 0.3, 26), (10, 0.25, 3), (10, 1.0, 10)],
)
def test_select_fraction_rounding(size, fraction, expected):
    """A fraction is rounded up to whole structures, but a fraction that lands on one is not pushed past it.

    ``0.07 * 100`` is ``7.000000000000001`` in binary floating point, which must not ask for eight structures.
    """
    pool = [bulk("Cu")] * size
    assert len(select(pool, fraction=fraction, featurizer=ConstantFeaturizer(), rng=0)) == expected


def reference_sample(weights, number, rng):
    """Successive draws with renormalized probabilities, i.e. Eq. 22 and 23 read literally."""
    weights = np.asarray(weights, dtype=float).copy()
    drawn = []
    for _ in range(number):
        drawn.append(rng.choice(len(weights), p=weights / weights.sum()))
        weights[drawn[-1]] = 0.0
    return drawn


def test_sample_matches_successive_draws():
    """The exponential race must draw from the same distribution as renormalizing after every draw."""
    weights = np.array([5.0, 3.0, 2.0, 1.0, 1.0])
    runs = 4000
    race = np.zeros((len(weights), 2))
    reference = np.zeros((len(weights), 2))
    rng = np.random.default_rng(7)
    for seed in range(runs):
        drawn = sample_without_replacement(weights, 2, rng=seed)
        race[drawn[0], 0] += 1
        race[drawn, 1] += 1
        drawn = reference_sample(weights, 2, rng)
        reference[drawn[0], 0] += 1
        reference[drawn, 1] += 1

    np.testing.assert_allclose(
        race[:, 0] / runs, weights / weights.sum(), atol=0.02,
        err_msg="The first draw must follow the weights, as Eq. 22 prescribes!",
    )
    np.testing.assert_allclose(
        race / runs, reference / runs, atol=0.03,
        err_msg="First-draw and inclusion frequencies must match successive renormalized draws!",
    )


def test_select_returns_the_scores_it_drew_from(pool, featurizer):
    """The scores are what trace wants, so a selection can hand them over instead of being recomputed."""
    selected, scores = select(pool, number=5, featurizer=featurizer, rng=0, return_scores=True)
    np.testing.assert_array_equal(selected, select(pool, number=5, featurizer=featurizer, rng=0))
    np.testing.assert_allclose(scores, configuration_leverage(pool, featurizer))
    assert (scores[selected] > 0).all(), "A drawn structure must carry a positive score!"


def test_draws_nest_across_fractions(pool, featurizer):
    """Acquiring in rounds must select what asking for the final fraction once would, as the paper's runs do."""
    scores = configuration_leverage(pool, featurizer)
    rounds = [sample_without_replacement(scores, number, rng=3) for number in (4, 8, 12)]
    for smaller, larger in zip(rounds, rounds[1:]):
        np.testing.assert_array_equal(
            larger[: len(smaller)], smaller,
            err_msg="A larger draw at the same seed must extend the smaller one, not re-shuffle it!",
        )
    np.testing.assert_array_equal(
        select(pool, number=12, featurizer=featurizer, rng=3), rounds[-1],
        err_msg="select must draw what sample_without_replacement draws from the same scores!",
    )
