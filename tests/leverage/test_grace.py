"""End-to-end test of leverage-score training set reduction on data derived from a universal GRACE model.

Runs the full ASSYST pipeline (symmetric structures -> relaxation -> perturbation), labels the resulting pool with
the universal GRACE foundation model, and reduces it with :mod:`assyst.subset.leverage`.  The reference data is
therefore real MLIP output, not synthetic.

Requires `tensorpotential`.
"""

import numpy as np
import pytest
from ase.calculators.singlepoint import SinglePointCalculator

from assyst.calculators import Grace
from assyst.crystals import Formulas, sample
from assyst.filters import DistanceFilter, VolumeFilter
from assyst.perturbations import Rattle, Stretch, perturb
from assyst.relaxations import FullRelax, VolumeRelax, relax
from assyst.subset.leverage import (
    RadialFeaturizer,
    configuration_leverage,
    design_matrix,
    sample_without_replacement,
    select,
    summarize,
    trace,
)
from assyst.utils import step_of

try:
    import tensorpotential
except ImportError:
    tensorpotential = None

pytestmark = pytest.mark.skipif(tensorpotential is None, reason="tensorpotential not installed")

FEATURIZER = RadialFeaturizer(("Al",), n_radial=8, cutoff=6.0)
FRACTION = 0.3
"""Training fraction to reduce to; the paper reports plateau accuracy around 30-40%."""


def pipeline_step(structure):
    """Coarse ASSYST step of a structure, derived from the metadata ASSYST records on its own.

    The recorded step carries its parameters (``rattle(0.1)``), which are more detail than the grouping here wants:
    ``full_relax``, ``rattle``, ``stretch``.
    """
    return step_of(structure).split("(")[0]


@pytest.fixture(scope="module")
def pool():
    """An ASSYST pool of Al structures labeled with the universal GRACE model."""
    calculator = Grace("GRACE-FS-OAM").get_calculator()

    seeds = list(
        sample(
            Formulas.range("Al", 1, 4),
            spacegroups=[1, 12, 62, 123, 139, 166, 194, 221, 225, 229],
            max_atoms=3,
            tolerance={"Al": 1.1},
            rng=42,
        )
    )
    settings = {"max_steps": 50, "force_tolerance": 1e-2, "calculator": calculator}
    volume_minima = list(relax(seeds, VolumeRelax(**settings)))
    minima = list(relax(volume_minima, FullRelax(**settings)))

    filters = [DistanceFilter({"Al": 1.0}), VolumeFilter(6, 60)]
    rattled = list(
        perturb(
            minima,
            [Rattle(0.1, create_supercells=True, rng=1), Rattle(0.25, create_supercells=True, rng=2)],
            filters=filters,
        )
    )
    stretched = list(
        perturb(
            minima,
            [
                Stretch(hydro=0.15, shear=0.05, rng=3),
                Stretch(hydro=0.35, shear=0.08, rng=4),
                Stretch(hydro=0.55, shear=0.12, rng=5),
            ],
            filters=filters,
        )
    )

    labeled = []
    for structure in minima + rattled + stretched:
        structure = structure.copy()
        structure.calc = calculator
        energy, forces = structure.get_potential_energy(), structure.get_forces()
        structure.calc = SinglePointCalculator(structure, energy=energy, forces=forces)
        labeled.append(structure)
    return labeled


@pytest.fixture(scope="module")
def labels(pool):
    energies = np.array([s.get_potential_energy() for s in pool])
    return energies, np.array([len(s) for s in pool])


@pytest.fixture(scope="module")
def scores(pool):
    return configuration_leverage(pool, FEATURIZER)


@pytest.fixture(scope="module")
def split(pool):
    """Candidate pool and a held-out test set, as the paper uses: a quarter is never selected from or fitted to."""
    order = np.random.default_rng(0).permutation(len(pool))
    cut = len(pool) // 4
    return order[cut:], order[:cut]


def fit_errors(pool, labels, train, evaluate):
    """Absolute per-atom energy errors on `evaluate` of a ridge fit on `train`.

    `evaluate` is an argument and not the whole pool, because a fit measured on its own training rows flatters
    whichever selection put the extreme structures in them -- which is exactly what leverage selection does.
    """
    energies, n_atoms = labels
    matrix, _ = design_matrix(pool, FEATURIZER)
    a, y = matrix[train], energies[train]
    coefficients = np.linalg.solve(a.T @ a + 1e-8 * np.eye(a.shape[1]), a.T @ y)
    return np.abs((matrix[evaluate] @ coefficients - energies[evaluate]) / n_atoms[evaluate])


@pytest.fixture(scope="module")
def candidate_scores(pool, split):
    """Scores of the candidate pool alone, as a filter-then-label run would compute them."""
    candidates, _ = split
    return configuration_leverage([pool[i] for i in candidates], FEATURIZER)


def draw(candidates, scores, number, seed):
    """Indices into the pool of a leverage-guided draw from the candidate subset of it."""
    return candidates[sample_without_replacement(scores, number, rng=seed)]


def test_pool_is_labeled_and_diverse(pool, labels):
    """The GRACE-labeled pool spans a wide range of structures, as ASSYST intends."""
    energies, n_atoms = labels
    assert len(pool) > 50, "Pipeline must produce a pool worth reducing!"
    assert {pipeline_step(s) for s in pool} == {"full_relax", "rattle", "stretch"}
    minima = [s for s in pool if pipeline_step(s) == "full_relax"]
    assert {step_of(s) for s in minima} == {"full_relax"}, \
        "The pipeline must record the step each structure came from!"
    assert all(len(s.info["lineage"]) >= 2 for s in minima), \
        "A minimum is generated and then relaxed twice, a history its lineage must still hold!"
    for structure in pool:
        assert isinstance(structure.calc, SinglePointCalculator)
        assert structure.get_forces().shape == (len(structure), 3)

    per_atom = energies / n_atoms
    assert per_atom.min() < -3.5, "Relaxed Al must reach roughly the GRACE cohesive energy!"
    assert per_atom.max() - per_atom.min() > 1.0, "Perturbations must span a wide energy range!"


def test_scores_are_label_free(pool, scores, labels):
    """Leverage scores use only feature geometry, so shuffling the reference energies cannot change them."""
    energies, _ = labels
    shuffled = []
    for structure, energy in zip(pool, energies[::-1]):
        structure = structure.copy()
        structure.calc = SinglePointCalculator(structure, energy=energy, forces=np.zeros((len(structure), 3)))
        shuffled.append(structure)
    np.testing.assert_allclose(
        configuration_leverage(shuffled, FEATURIZER),
        scores,
        atol=1e-12,
        err_msg="Scores must not depend on reference labels!",
    )


def test_relaxed_minima_are_redundant(pool, scores):
    """Relaxed minima sit in the densely sampled part of feature space, perturbed structures do not."""
    steps = np.array([pipeline_step(s) for s in pool])
    assert scores[steps == "full_relax"].mean() < scores[steps == "stretch"].mean(), \
        "Relaxed minima must carry less unique information than stretched structures!"
    ranked = np.argsort(scores)[::-1]
    assert steps[ranked[0]] != "full_relax", "The single most informative structure must not be a relaxed minimum!"


def test_selection_is_valid_and_reproducible(pool):
    """A reduction returns the requested number of distinct pool members, reproducibly."""
    selected = select(pool, fraction=FRACTION, featurizer=FEATURIZER, rng=0)
    assert len(selected) == int(np.ceil(FRACTION * len(pool)))
    assert len(set(selected.tolist())) == len(selected), "Selection must be without replacement!"
    assert set(selected.tolist()) <= set(range(len(pool)))
    np.testing.assert_array_equal(
        selected, select(pool, fraction=FRACTION, featurizer=FEATURIZER, rng=0),
        err_msg="Selection must be reproducible for a fixed seed!",
    )
    assert not np.array_equal(selected, select(pool, fraction=FRACTION, featurizer=FEATURIZER, rng=1)), \
        "Different seeds must give different draws!"


def test_block_mode_differs_from_energy_mode(pool):
    """Adding force rows (block-CUR) weights structures differently than energy-CUR."""
    energy_scores = configuration_leverage(pool, FEATURIZER)
    block_scores = configuration_leverage(pool, FEATURIZER, force_weight=0.1)
    assert not np.allclose(energy_scores / energy_scores.sum(), block_scores / block_scores.sum()), \
        "Force rows must change the relative weighting of structures!"
    selected = select(pool, fraction=FRACTION, featurizer=FEATURIZER, force_weight=0.1, rng=0)
    assert len(selected) == int(np.ceil(FRACTION * len(pool)))


def test_leverage_captures_distinctive_structures(pool, scores):
    """The point of the method: rare, informative structures are picked far more often than by chance.

    Random selection captures the most informative structures only at the sampling rate; leverage sampling must do
    substantially better, since that is what buys the reduction in labeling effort.
    """
    number = int(np.ceil(FRACTION * len(pool)))
    distinctive = set(np.argsort(scores)[::-1][:5].tolist())

    leverage = [select(pool, number=number, featurizer=FEATURIZER, rng=seed) for seed in range(20)]
    captured = np.mean([len(distinctive & set(s.tolist())) for s in leverage])
    uniform_expectation = 5 * number / len(pool)
    assert captured > 2.0 * uniform_expectation, (
        f"Leverage sampling must strongly enrich the most informative structures "
        f"({captured:.2f} of 5 captured vs {uniform_expectation:.2f} expected by chance)!"
    )


def test_leverage_avoids_the_bad_draws_random_makes(pool, labels, split, candidate_scores):
    """Leverage selection protects against the tail of random draws, measured out of sample.

    A random subset occasionally misses the extreme structures entirely and then extrapolates badly; a
    leverage-guided one keeps them by construction.  The tail is therefore the claim this pool size can carry: over
    three hold-out splits the 90th percentile of the leverage error came out below random's in every case, by 20 to
    60%, for both the worst-case and the RMS error.

    The *median* is a different matter.  Which method wins it flips with the split at 84 structures (leverage won
    36% of pairwise comparisons on one split and 63% on the next), so this module does not assert it; the study on
    7053 structures in the pull request is where that claim is made.  An earlier revision of this test did assert
    it, but measured the fit on its own training rows, which flatters whichever selection deliberately puts the
    extreme structures into them.
    """
    candidates, test = split
    number = int(np.ceil(FRACTION * len(candidates)))
    leverage = np.array([
        fit_errors(pool, labels, draw(candidates, candidate_scores, number, seed), test)
        for seed in range(50)
    ])
    rng = np.random.default_rng(0)
    random = np.array([
        fit_errors(pool, labels, rng.choice(candidates, size=number, replace=False), test)
        for _ in range(200)
    ])
    for name, reduce in (("worst-case", lambda e: e.max(axis=1)), ("RMS", lambda e: np.sqrt((e**2).mean(axis=1)))):
        tail, random_tail = (np.quantile(reduce(errors), 0.9) for errors in (leverage, random))
        assert tail < random_tail, (
            f"Leverage selection must avoid the bad draws random selection makes, here on the {name} error "
            f"({tail:.3f} vs {random_tail:.3f} eV/atom at the 90th percentile)!"
        )


def test_reduced_set_retains_accuracy(pool, labels, split, candidate_scores):
    """Dropping most of the pool must cost little: on held-out data the reduced fit stays close to the full one."""
    candidates, test = split
    full = fit_errors(pool, labels, candidates, test)
    number = int(np.ceil(FRACTION * len(candidates)))
    reduced = np.array([
        np.sqrt((fit_errors(pool, labels, draw(candidates, candidate_scores, number, seed), test) ** 2).mean())
        for seed in range(20)
    ])
    full_rmse = np.sqrt((full**2).mean())
    assert np.median(reduced) < 2.0 * full_rmse, (
        f"A {FRACTION:.0%} leverage subset must nearly recover the full-pool fit "
        f"({np.median(reduced):.3f} vs {full_rmse:.3f} eV/atom RMSE)!"
    )


# --- provenance tracing ---

def test_trace_accounts_for_every_structure(pool, scores):
    """Every pool member is traced to its ASSYST step and marked either selected or discarded."""
    selected = select(pool, fraction=FRACTION, featurizer=FEATURIZER, rng=0)
    traced = trace(pool, selected, scores=scores, step=pipeline_step)

    assert len(traced) == len(pool)
    assert traced["selected"].sum() == len(selected)
    np.testing.assert_array_equal(
        np.flatnonzero(traced["selected"].to_numpy()), np.sort(selected),
        err_msg="Traced selection must be exactly the returned indices!",
    )
    ranks = traced["rank"].to_numpy()
    np.testing.assert_array_equal(
        ranks[selected], np.arange(len(selected)),
        err_msg="The structure drawn at position p must carry rank p!",
    )
    assert (traced.loc[~traced["selected"], "rank"] == -1).all(), "Discarded structures must have rank -1!"
    assert set(traced["step"]) == {"full_relax", "rattle", "stretch"}
    np.testing.assert_allclose(traced["score"], scores)
    np.testing.assert_array_equal(traced["number_of_atoms"], [len(s) for s in pool])


def test_summary_balances(pool, scores):
    """The per-step summary adds up and reports where the reduction takes its structures from."""
    selected = select(pool, fraction=FRACTION, featurizer=FEATURIZER, rng=0)
    summary = summarize(trace(pool, selected, scores=scores, step=pipeline_step))

    assert set(summary.index) == {"full_relax", "rattle", "stretch"}
    assert summary["pool"].sum() == len(pool)
    assert summary["selected"].sum() == len(selected)
    assert (summary["selected"] + summary["discarded"] == summary["pool"]).all()
    np.testing.assert_allclose(summary["selected_fraction"], summary["selected"] / summary["pool"])
    assert abs(summary["score_share"].sum() - 1.0) < 1e-12, "Score shares must partition the pool's leverage!"

    assert summary.loc["full_relax", "mean_score"] < summary.loc["stretch", "mean_score"], \
        "Relaxed minima must score below stretched structures!"
    assert (summary["discarded"] > 0).all(), \
        "A reduction to a third of the pool must discard structures from every step!"


def test_selection_spreads_over_all_steps(pool, scores):
    """The reduction keeps structures from every ASSYST step, rather than collapsing onto one."""
    selected = select(pool, fraction=FRACTION, featurizer=FEATURIZER, rng=0)
    summary = summarize(trace(pool, selected, scores=scores, step=pipeline_step))
    assert (summary["selected"] > 0).all(), "Every ASSYST step must contribute to the reduced set!"
