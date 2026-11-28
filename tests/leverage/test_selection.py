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

def test_select_fraction(pool):
    indices = select(pool, fraction=0.3, rng=0)
    assert len(indices) == 6, "fraction must be rounded up to full structures!"
    assert len(set(indices)) == len(indices), "Selection must be without replacement!"
    assert all(0 <= i < len(pool) for i in indices)
    np.testing.assert_array_equal(
        indices, select(pool, fraction=0.3, rng=0), err_msg="Selection must be reproducible!"
    )


def test_select_number(pool):
    assert len(select(pool, number=5, rng=0)) == 5
    assert sorted(select(pool, number=len(pool), rng=0)) == list(range(len(pool)))


def test_select_block_mode(pool):
    featurizer = RadialFeaturizer(("Al", "Cu"), n_radial=4)
    energy_scores = configuration_leverage(pool, featurizer)
    block_scores = configuration_leverage(pool, featurizer, force_weight=0.1)
    assert not np.allclose(energy_scores, block_scores), "Force rows must change the scores!"
    indices = select(pool, fraction=0.25, force_weight=0.1, rng=1)
    assert len(indices) == 5


def test_select_input_validation(pool):
    with pytest.raises(ValueError):
        select(pool)
    with pytest.raises(ValueError):
        select(pool, fraction=0.5, number=3)
    with pytest.raises(ValueError):
        select(pool, fraction=0.0)
    with pytest.raises(ValueError):
        select(pool, fraction=1.5)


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
