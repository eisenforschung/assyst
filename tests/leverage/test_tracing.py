import numpy as np
import pytest

from assyst.perturbations import Rattle, Stretch
from assyst.subset.leverage import RadialFeaturizer, select, summarize, trace
from assyst.utils import step_of, update_uuid

RELAXED = "full_relax"
"""Step of a structure that went through a plain ASSYST run without being perturbed."""


def _relaxed(structure):
    """Copy of a structure tagged as if the workflow had generated and relaxed it."""
    return update_uuid(structure.copy(), step=RELAXED)


@pytest.fixture
def tagged_pool(pool):
    """Half relaxed structures, half rattled ones, distinguished only by ASSYST's own metadata."""
    return [_relaxed(s) for s in pool[:10]] + [Rattle(0.05, rng=i)(_relaxed(s)) for i, s in enumerate(pool[10:])]


def test_step_of_reads_assyst_metadata(copper):
    """Steps come from the metadata ASSYST already records, not from anything the reduction adds."""
    assert step_of(copper) == "unknown", "Structures ASSYST did not make carry no step!"
    assert step_of(Rattle(0.05)(copper.copy())) == "rattle(0.05)"
    assert step_of(Stretch(hydro=0.1, shear=0.02)(copper.copy())) == "stretch(hydro=0.1, shear=0.02)"
    chained = Stretch(hydro=0.1, shear=0.02)(Rattle(0.05)(copper.copy()))
    assert step_of(chained) == "stretch(hydro=0.1, shear=0.02)", \
        "The step is the most recent one; the whole chain stays in `perturbation`!"
    assert chained.info["perturbation"] == "rattle(0.05)+stretch(hydro=0.1, shear=0.02)"


def test_step_of_separates_generation_from_relaxation(copper):
    """The unperturbed sets of a run differ in their step, which is what makes them traceable."""
    generated = update_uuid(copper.copy(), step="pyxtal")
    volume_relaxed = update_uuid(generated.copy(), step="volume_relax")
    fully_relaxed = update_uuid(volume_relaxed.copy(), step="full_relax")
    rattled = Rattle(0.05)(fully_relaxed.copy())

    steps = [step_of(s) for s in (generated, volume_relaxed, fully_relaxed, rattled)]
    assert steps == ["pyxtal", "volume_relax", "full_relax", "rattle(0.05)"]
    assert len(set(steps)) == 4, "Every step of the workflow must be distinguishable from the others!"


def test_trace_columns_and_accounting(tagged_pool):
    featurizer = RadialFeaturizer(("Al", "Cu"), n_radial=4)
    selected = select(tagged_pool, number=6, featurizer=featurizer, rng=0)
    traced = trace(tagged_pool, selected, featurizer=featurizer)

    assert list(traced.columns) == [
        "step", "selected", "rank", "score", "number_of_atoms", "volume_per_atom", "formula"
    ]
    assert len(traced) == len(tagged_pool)
    assert traced["selected"].sum() == 6
    np.testing.assert_array_equal(traced["rank"].to_numpy()[selected], np.arange(6))
    assert (traced.loc[~traced["selected"], "rank"] == -1).all()
    np.testing.assert_array_equal(np.flatnonzero(traced["selected"].to_numpy()), np.sort(selected))
    assert set(traced["step"]) == {RELAXED, "rattle(0.05)"}


def test_trace_accepts_explicit_scores(tagged_pool):
    scores = np.arange(len(tagged_pool), dtype=float) + 1
    traced = trace(tagged_pool, [0, 1], scores=scores)
    np.testing.assert_array_equal(traced["score"], scores)


def test_trace_custom_step_function(tagged_pool):
    traced = trace(tagged_pool, [0], scores=np.ones(len(tagged_pool)),
                   step=lambda s: s.get_chemical_formula())
    assert set(traced["step"]) == {s.get_chemical_formula() for s in tagged_pool}


def test_trace_score_validation(tagged_pool):
    with pytest.raises(ValueError):
        trace(tagged_pool, [0], scores=np.ones(3))


def test_summarize_balances(tagged_pool):
    featurizer = RadialFeaturizer(("Al", "Cu"), n_radial=4)
    selected = select(tagged_pool, number=8, featurizer=featurizer, rng=0)
    summary = summarize(trace(tagged_pool, selected, featurizer=featurizer))

    assert list(summary.columns) == [
        "pool", "selected", "discarded", "selected_fraction", "mean_score", "score_share"
    ]
    assert set(summary.index) == {RELAXED, "rattle(0.05)"}
    assert summary["pool"].sum() == len(tagged_pool)
    assert summary["selected"].sum() == len(selected)
    assert (summary["selected"] + summary["discarded"] == summary["pool"]).all()
    np.testing.assert_allclose(summary["selected_fraction"], summary["selected"] / summary["pool"])
    assert abs(summary["score_share"].sum() - 1.0) < 1e-12, "Score shares must sum to one!"


def test_summarize_counts_match_steps(tagged_pool):
    summary = summarize(trace(tagged_pool, [0, 1, 2], scores=np.ones(len(tagged_pool))))
    rattled = "rattle(0.05)"
    assert summary.loc[RELAXED, "pool"] == 10
    assert summary.loc[rattled, "pool"] == len(tagged_pool) - 10
    assert summary.loc[RELAXED, "selected"] == 3
    assert summary.loc[rattled, "selected"] == 0
    assert summary.loc[rattled, "discarded"] == len(tagged_pool) - 10


def test_trace_needs_scores_or_a_featurizer(tagged_pool):
    """Without scores there is nothing to tabulate, and the error must say where to get them."""
    with pytest.raises(ValueError, match="return_scores"):
        trace(tagged_pool, [0, 1])


def test_trace_takes_the_scores_of_a_selection(tagged_pool):
    featurizer = RadialFeaturizer(("Al", "Cu"), n_radial=4)
    selected, scores = select(tagged_pool, number=6, featurizer=featurizer, rng=0, return_scores=True)
    handed_over = trace(tagged_pool, selected, scores=scores)
    recomputed = trace(tagged_pool, selected, featurizer=featurizer)
    np.testing.assert_allclose(handed_over["score"], recomputed["score"])
    np.testing.assert_array_equal(handed_over["selected"], recomputed["selected"])
