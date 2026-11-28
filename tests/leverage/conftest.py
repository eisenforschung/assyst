import numpy as np
import pytest
from ase.build import bulk


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def copper(rng):
    structure = bulk("Cu", cubic=True).repeat((2, 1, 1))
    structure.rattle(stdev=0.1, rng=rng)
    return structure


@pytest.fixture
def salt(rng):
    structure = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    structure.rattle(stdev=0.1, rng=rng)
    return structure


@pytest.fixture
def pool(rng):
    structures = []
    for element, lattice_constant in (("Cu", 3.6), ("Al", 4.05)):
        for _ in range(10):
            s = bulk(element, "fcc", a=lattice_constant * rng.uniform(0.95, 1.1), cubic=True)
            s.rattle(stdev=0.05, rng=rng)
            structures.append(s)
    return structures
