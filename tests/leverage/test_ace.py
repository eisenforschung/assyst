import numpy as np
import pytest
from ase.build import bulk

try:
    import pyace
except ImportError:
    pyace = None

from assyst.subset.leverage import (
    PACEMAKER_FUNCTIONS,
    AceFeaturizer,
    configuration_leverage,
    design_matrix,
    select,
)

requires_pyace = pytest.mark.skipif(pyace is None, reason="pyace not installed")


@pytest.fixture
def ace():
    return AceFeaturizer(("Al",), n_radial=(6, 3, 2), l_max=(0, 2, 2), cutoff=6.0)


@pytest.fixture
def aluminium(rng):
    structure = bulk("Al", cubic=True).repeat((2, 1, 1))
    structure.rattle(stdev=0.1, rng=rng)
    return structure


@requires_pyace
def test_ace_validation():
    with pytest.raises(ValueError):
        AceFeaturizer(())
    with pytest.raises(ValueError):
        AceFeaturizer(("Al", "Al"))
    with pytest.raises(ValueError):
        AceFeaturizer(("Al",), n_radial=(4, 2), l_max=(0, 2, 2))
    with pytest.raises(ValueError):
        AceFeaturizer(("Al",), n_radial=(), l_max=())
    with pytest.raises(ValueError):
        AceFeaturizer(("Al",), n_radial=(0,), l_max=(0,))
    with pytest.raises(ValueError):
        AceFeaturizer(("Al",), n_radial=(4, 2), l_max=(0, -1))
    with pytest.raises(ValueError):
        AceFeaturizer(("Al",), n_radial=(4, 2), l_max=(1, 2))
    with pytest.raises(ValueError):
        AceFeaturizer(("Al",), cutoff=0.0)
    with pytest.raises(ValueError):
        AceFeaturizer(("Al",), n_functions_per_element=0)
    with pytest.raises(ValueError, match="together"):
        AceFeaturizer(("Al",), n_radial=(4, 2))
    with pytest.raises(ValueError, match="together"):
        AceFeaturizer(("Al",), l_max=(0, 2))
    with pytest.raises(FileNotFoundError):
        AceFeaturizer(("Al",), potential="does-not-exist.yaml")
    with pytest.raises(FileNotFoundError):
        AceFeaturizer.from_potential("does-not-exist.yaml")


@requires_pyace
def test_ace_defaults_match_pacemaker_template():
    """The default basis must be the one ``pacemaker -t`` writes, with no functions_per_element filter."""
    featurizer = AceFeaturizer(("Al",))
    assert featurizer.n_radial is None and featurizer.l_max is None, "Default must defer to the template blocks!"
    assert featurizer.cutoff == 7.0
    assert featurizer.radial_base == "SBessel"
    assert featurizer.radial_parameters == (5.25,)
    assert featurizer.n_functions_per_element is None, "The template's filter must be off by default!"
    # the untruncated template basis; a change here means the pyace defaults moved
    assert featurizer.n_features == 945
    assert AceFeaturizer(("Al", "Cu")).n_features == 4452


@requires_pyace
def test_ace_functions_per_element_truncates():
    assert AceFeaturizer(("Al",), n_functions_per_element=200).n_features == 200
    assert AceFeaturizer(("Al",)).n_features > 200, "Truncation must actually drop functions!"


@requires_pyace
def test_ace_from_potential(tmp_path, aluminium):
    """A featurizer built from a saved basis must reproduce the basis it was saved from."""
    from assyst.subset.leverage.ace import _ace_engine

    source = AceFeaturizer(("Al",), n_radial=(6, 3, 2), l_max=(0, 2, 2), cutoff=6.0)
    path = tmp_path / "potential.yaml"
    _ace_engine(source)[0].save(str(path))

    loaded = AceFeaturizer.from_potential(path)
    assert loaded.elements == ("Al",), "Elements must come from the potential!"
    assert loaded.potential == str(path)
    assert loaded.n_features == source.n_features
    assert np.allclose(loaded(aluminium), source(aluminium))
    assert np.allclose(loaded.gradient(aluminium), source.gradient(aluminium))


@requires_pyace
def test_ace_from_potential_rejects_element_mismatch(tmp_path):
    """Declaring elements the potential was not fitted for must not silently mislabel the feature blocks."""
    from assyst.subset.leverage.ace import _ace_engine

    source = AceFeaturizer(("Al",), n_radial=(4, 2), l_max=(0, 2), cutoff=6.0)
    path = tmp_path / "potential.yaml"
    _ace_engine(source)[0].save(str(path))

    mismatched = AceFeaturizer(("Al", "Cu"), potential=str(path))
    with pytest.raises(ValueError, match="fitted for elements"):
        _ = mismatched.n_features


@requires_pyace
def test_ace_from_potential_rejects_non_basis(tmp_path):
    path = tmp_path / "not-a-potential.yaml"
    path.write_text("hello: world\n")
    with pytest.raises(ValueError, match="C-tilde"):
        AceFeaturizer.from_potential(path)


@requires_pyace
def test_ace_shapes(ace, aluminium):
    assert ace.n_features > len(ace.n_radial), "The basis must hold more than one function per body order!"
    assert ace(aluminium).shape == (len(aluminium), ace.n_features)
    assert ace.gradient(aluminium).shape == (len(aluminium), 3, ace.n_features)


@requires_pyace
def test_ace_matches_pyace_design_row(ace, aluminium):
    """The summed per-atom features must be exactly pyace's own energy design row."""
    import pyace.linearacefit as plf
    from pyace.atomicenvironment import aseatoms_to_atomicenvironment

    from assyst.subset.leverage.ace import _ace_engine

    basis, _, calculator, n_features, shifts = _ace_engine(ace)
    plf.g_calc, plf.g_func_ind_shift, plf.g_nfunc = calculator, shifts, n_features
    environment = aseatoms_to_atomicenvironment(
        aluminium, cutoff=basis.cutoffmax, elements_mapper_dict=basis.elements_to_index_map
    )
    energy_row, _ = plf.compute_b_grad_ae(environment)
    np.testing.assert_allclose(
        ace(aluminium).sum(axis=0), energy_row, atol=1e-12,
        err_msg="Summed ACE features must reproduce pyace's energy design row!",
    )


@requires_pyace
def test_ace_gradient_finite_differences(ace, aluminium):
    gradient = ace.gradient(aluminium)
    step = 1e-5
    for atom in range(len(aluminium)):
        for direction in range(3):
            plus, minus = aluminium.copy(), aluminium.copy()
            plus.positions[atom, direction] += step
            minus.positions[atom, direction] -= step
            finite_difference = (ace(plus).sum(axis=0) - ace(minus).sum(axis=0)) / (2 * step)
            np.testing.assert_allclose(
                gradient[atom, direction], finite_difference, atol=1e-5,
                err_msg="Analytic ACE gradient must match finite differences!",
            )


@requires_pyace
def test_ace_species_blocks():
    """Each element gets its own block of basis functions."""
    featurizer = AceFeaturizer(("Al", "Cu"), n_radial=(4, 2), l_max=(0, 2))
    structure = bulk("AlCu", "rocksalt", a=5.0, cubic=True)
    features = featurizer(structure)
    aluminium = np.array([s == "Al" for s in structure.symbols])
    for mask in (aluminium, ~aluminium):
        used = np.flatnonzero((features[mask] != 0).any(axis=0))
        other = np.flatnonzero((features[~mask] != 0).any(axis=0))
        assert not set(used) & set(other), "Species blocks must not overlap!"


@requires_pyace
def test_ace_unknown_element(ace):
    with pytest.raises(ValueError, match="Cu"):
        ace(bulk("Cu"))


@requires_pyace
def test_ace_picklable(ace, aluminium):
    import pickle

    restored = pickle.loads(pickle.dumps(ace))
    assert restored == ace
    np.testing.assert_allclose(restored(aluminium), ace(aluminium))


@requires_pyace
def test_ace_drives_selection(ace, aluminium):
    """Block-CUR rows and scores on the ACE basis: the structure unlike the rest must carry the most leverage."""
    pool = [aluminium, aluminium.repeat((1, 2, 1)), bulk("Al", cubic=True)]
    matrix, owners = design_matrix(pool, ace, force_weight=0.1)
    assert matrix.shape[1] == ace.n_features
    assert len(owners) == len(pool) + 3 * sum(len(s) for s in pool), "One energy row and 3N force rows each!"

    homogeneous = [bulk("Al", "fcc", a=a, cubic=True) for a in (4.03, 4.05, 4.07)]
    outlier = bulk("Al", "bcc", a=3.3, cubic=True)
    scores = configuration_leverage(homogeneous + [outlier], ace)
    assert scores.argmax() == len(homogeneous), "The outlier must score above a pool of near-identical cells!"
    assert set(select(homogeneous + [outlier], number=4, featurizer=ace, rng=0).tolist()) == {0, 1, 2, 3}


@requires_pyace
def test_ace_smoothness_prior_matches_the_mixed_degree(ace):
    """The prior is the mixed degree of Eq. 7 of the paper, built from the indices of each basis function."""
    from assyst.subset.leverage.ace import _ace_engine

    basis = _ace_engine(ace)[0]
    functions = list(basis.basis_rank1[0]) + list(basis.basis[0])
    expected = np.array([1 + sum(n + 1.5 * l for n, l in zip(f.ns, f.ls)) for f in functions])

    prior = ace.smoothness_prior()
    assert prior.shape == (ace.n_features,)
    np.testing.assert_allclose(prior, expected, err_msg="Prior must be 1 + sum(n + 1.5 l) per function!")
    assert (prior > 0).all()
    np.testing.assert_allclose(ace.smoothness_prior(power=2), expected**2)
    np.testing.assert_allclose(
        ace.smoothness_prior(l_weight=0.0),
        [1 + sum(f.ns) for f in functions],
        err_msg="l_weight must weight the angular indices only!",
    )


@requires_pyace
def test_ace_prior_layout_matches_the_rank1_block(ace):
    """The prior assumes the feature columns are laid out as pyace lists its basis: rank 1, then the rest.

    Rank-1 functions sum a radial function over the neighbours, so at a fixed neighbour distance they grow linearly
    with the number of neighbours whatever their directions.  Higher ranks couple neighbours and do not.
    """
    from ase import Atoms

    from assyst.subset.leverage.ace import _ace_engine

    rank1 = len(_ace_engine(ace)[0].basis_rank1[0])
    directions = np.array([[1.0, 0.2, -0.3], [-0.6, 1.0, 0.1], [0.2, -0.9, 1.0], [-1.0, -0.1, -0.7]])
    directions /= np.linalg.norm(directions, axis=1)[:, None]

    central = []
    for neighbours in (1, 2, 3, 4):
        structure = Atoms("Al" * (1 + neighbours), cell=[30, 30, 30], pbc=True)
        structure.positions[0] = 15.0
        structure.positions[1:] = 15.0 + 2.5 * directions[:neighbours]
        central.append(ace(structure)[0])

    for neighbours, features in enumerate(central, start=1):
        np.testing.assert_allclose(
            features[:rank1], neighbours * central[0][:rank1], rtol=1e-10,
            err_msg="The leading columns must be the rank-1 block, which is linear in the neighbour count!",
        )
    assert not np.allclose(central[-1][rank1:], 4 * central[0][rank1:]), \
        "The columns after the rank-1 block must not be linear in the neighbour count!"


@requires_pyace
def test_ace_from_potential_picks_up_a_refit(tmp_path):
    """pacemaker rewrites ``output_potential.yaml`` on every fit, so its path alone does not name a basis."""
    from assyst.subset.leverage.ace import _ace_engine

    path = tmp_path / "output_potential.yaml"
    _ace_engine(AceFeaturizer(("Al",), n_radial=(4, 2), l_max=(0, 2), cutoff=6.0))[0].save(str(path))
    before = AceFeaturizer.from_potential(path).n_features

    refitted = AceFeaturizer(("Al",), n_radial=(6, 3, 2), l_max=(0, 2, 2), cutoff=6.0)
    _ace_engine(refitted)[0].save(str(path))
    after = AceFeaturizer.from_potential(path).n_features

    assert before != after, "A refit under the same name must not be served from the cache!"
    assert after == refitted.n_features, "The featurizer must hold the basis the file holds now!"


@requires_pyace
def test_ace_refuses_basis_settings_beside_a_potential(tmp_path):
    """A potential file is the basis, so fields that would contradict it must not be silently ignored."""
    from assyst.subset.leverage.ace import _ace_engine

    path = tmp_path / "output_potential.yaml"
    _ace_engine(AceFeaturizer(("Al",), n_radial=(4, 2), l_max=(0, 2), cutoff=6.0))[0].save(str(path))

    for settings in ({"cutoff": 3.0}, {"n_radial": (1,), "l_max": (0,)}, {"n_functions_per_element": 5}):
        with pytest.raises(ValueError, match="must not be given"):
            AceFeaturizer.from_potential(path, **settings)
        with pytest.raises(ValueError, match="must not be given"):
            AceFeaturizer(("Al",), potential=str(path), **settings)


@requires_pyace
def test_ace_from_potential_rejects_a_ctilde_file(tmp_path):
    """The C-tilde basis written for LAMMPS cannot give B-basis projections, and the error must say which it is."""
    from assyst.subset.leverage.ace import _ace_engine

    basis = _ace_engine(AceFeaturizer(("Al",), n_radial=(4, 2), l_max=(0, 2), cutoff=6.0))[0]
    path = tmp_path / "potential.yace"
    basis.to_ACECTildeBasisSet().save(str(path))
    with pytest.raises(ValueError, match="C-tilde"):
        AceFeaturizer.from_potential(path)


@requires_pyace
def test_ace_potential_errors_carry_their_cause(tmp_path):
    """A broken file is not a C-tilde file; both ways of pointing at one must report what actually failed."""
    path = tmp_path / "broken.yaml"
    path.write_text("elements: [Al\n  bad")
    for build in (
        lambda: AceFeaturizer.from_potential(path),
        lambda: AceFeaturizer(("Al",), potential=str(path)).n_features,
    ):
        with pytest.raises(ValueError, match="yaml"):
            build()


@requires_pyace
def test_ace_sorts_its_elements(tmp_path):
    """pyace lays the species blocks out in sorted order, so the featurizer must not claim another one."""
    from assyst.subset.leverage.ace import _ace_engine

    written, reversed_order = (AceFeaturizer(e, n_radial=(4, 2), l_max=(0, 2)) for e in (("Al", "Cu"), ("Cu", "Al")))
    assert written.elements == reversed_order.elements == ("Al", "Cu")
    assert written == reversed_order, "Only the order of the elements differs, so these must be one featurizer!"
    structure = bulk("AlCu", "rocksalt", a=5.0, cubic=True)
    np.testing.assert_allclose(written(structure), reversed_order(structure))

    path = tmp_path / "output_potential.yaml"
    _ace_engine(written)[0].save(str(path))
    assert AceFeaturizer(("Cu", "Al"), potential=str(path)).n_features == written.n_features, \
        "A potential must be accepted whatever order its elements are written in!"


@requires_pyace
def test_pacemaker_functions_match_the_installed_template():
    """The table is a copy of pacemaker's own ``input.yaml`` template, so it must still equal what pyace ships.

    Read from the installed package rather than trusted, so that a change upstream shows up here instead of
    silently making the documented default wrong.
    """
    import re
    from importlib.resources import files

    template = files("pyace") / "data" / "input_template.yaml"
    if not template.is_file():
        pytest.skip("pyace does not ship its input template any more")

    # one line per bond block, and nothing else in the template pairs the two keys
    blocks = re.findall(
        r"(\w+):\s*\{\s*nradmax_by_orders:\s*\[([\d,\s]+)\],\s*lmax_by_orders:\s*\[([\d,\s]+)\]",
        template.read_text(),
    )
    shipped = {
        name: {
            "nradmax_by_orders": tuple(int(n) for n in nradmax.split(",")),
            "lmax_by_orders": tuple(int(l) for l in lmax.split(",")),
        }
        for name, nradmax, lmax in blocks
    }
    assert shipped, "Could not read the template's functions section!"
    assert {name: PACEMAKER_FUNCTIONS[name] for name in shipped} == shipped, \
        f"PACEMAKER_FUNCTIONS no longer matches the template pyace ships: {shipped}"
