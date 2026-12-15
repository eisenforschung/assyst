---
name: assyst
description: >-
  Generate transferable training sets for machine-learning interatomic potentials
  (MLIPs) with assyst (Automated Small SYmmetric Structure Training): random symmetric
  crystals from pyxtal, then volume and full relaxations, then random rattles and
  strains, then filters. Read this BEFORE writing any assyst code, choosing
  perturbation amplitudes, relaxing seeds with a foundation model, or porting
  assyst 0.x code (see references/versions.md). Triggers: "assyst", "ASSYST",
  "training set generation", "random symmetric structures", "pyxtal seeds",
  "Formulas.range", "assyst.crystals.sample", "VolumeRelax", "FullRelax",
  "Rattle", "Stretch", "RandomChoice", "perturb", "DistanceFilter",
  "update_uuid", "lineage", "step_of", "relax_converged", "MLIP training data",
  "ACE / GRACE / MTP training set", "small cell training structures".
---

# assyst: automated small symmetric structure training sets

`assyst` is the reference implementation of the ASSYST protocol (Poul, Huber, Neugebauer,
*npj Comput. Mater.* **11**, 174 (2025), doi:10.1038/s41524-025-01669-4). It builds an MLIP
training set that spans the whole potential energy surface rather than one phase. It does
this in four steps, each a plain function from an iterable of `ase.Atoms` to another
iterable of `ase.Atoms`:

1. **sample**: random crystals in every space group, for each composition
   (`assyst.crystals`, uses pyxtal).
2. **relax**: a volume-only relaxation, then a full relaxation, to reach the local
   minima (`assyst.relaxations`, works with any ASE calculator).
3. **perturb**: random rattles and cell strains around each minimum
   (`assyst.perturbations`).
4. **filter**: drop unphysical structures (`assyst.filters`, which plug into the
   built-in `filter`).

assyst does **not** label structures. You compute the reference energies and forces
(DFT, a foundation model, …) yourself afterwards. It does not depend on any
particular MLIP, reference method or workflow manager.

- Source: <https://github.com/eisenforschung/assyst>. Docs: <https://assyst.readthedocs.io>.
- Install: `pip install assyst` or `conda install -c conda-forge assyst`. The optional
  extras are `assyst[grace]` (the GRACE foundation-model calculator config) and
  `assyst[plotneighborlist]` (matscipy, a faster neighbour list for filters and plots).
- Requires Python ≥ 3.11 and `pyxtal >=1.0.1,<1.2`.

## Version

This skill covers assyst ≥ 1.0. Check with
`python -c "import importlib.metadata as md; print(md.version('assyst'))"`. If you are on
0.x, or porting 0.x code, read `references/versions.md` first: the `relax()` signature
changed in 1.0.

## Core workflow

```python
import numpy as np
from ase.calculators.emt import EMT            # stand-in: use your relaxation calculator
from assyst.crystals import Formulas, sample
from assyst.relaxations import VolumeRelax, FullRelax, relax
from assyst.perturbations import Rattle, Stretch, RandomChoice, perturb
from assyst.filters import DistanceFilter, AspectFilter, VolumeFilter
from assyst.utils import step_of

rng = np.random.default_rng(2025)               # ONE generator for the whole run

# 1. sample: Cu1..Cu4, all 230 space groups (incompatible pairs are skipped)
formulas = Formulas.range("Cu", 1, 5)
radii = {"Cu": 1.0}                             # per-element radius; a pair is rejected if d < r_i + r_j
seeds = list(filter(AspectFilter(6),           # larger cells: see pitfall 8
                    sample(formulas, max_atoms=4, tolerance=radii, rng=rng)))

# 2. relax: volume first, then everything
calc = EMT()
volmin = list(relax(seeds, VolumeRelax(calculator=calc, max_steps=100, force_tolerance=1e-3)))
fullmin = list(relax(volmin, FullRelax(calculator=calc, max_steps=100, force_tolerance=1e-3)))

# 3. perturb: the recipe from the upstream SimpleUnary notebook ("published settings")
rattle = Rattle(0.25, create_supercells=True, rng=rng) + Stretch(hydro=0.05, shear=0.005, rng=rng)
stretch = RandomChoice(Stretch(hydro=0.80, shear=0.05, rng=rng),   # choice_a: mostly hydrostatic
                       Stretch(hydro=0.05, shear=0.20, rng=rng),   # choice_b: mostly shear
                       0.7, rng=rng)                               # 0.7 = P(choice_b)
perturbed = list(perturb(fullmin, 4 * [rattle] + 4 * [stretch],
                         filters=[DistanceFilter(radii)]))

# 4. combine and filter. Every stage goes into the training set, not only the perturbed ones.
training = [s.copy() for s in filter(VolumeFilter(300) & DistanceFilter(radii),
                                     seeds + volmin + fullmin + perturbed)]
# .copy() drops the relaxer's SinglePointCalculator. Now label `training` with your reference method.
```

Notes on the code above:

- Every random step takes `rng` (an integer seed or a `numpy.random.Generator`). With a
  constant seed the whole run is exactly reproducible.
- `sample` is a **generator** and `relax`/`perturb` are lazy, so `list(...)` them before
  reusing the results. `relax` and `perturb` copy their inputs and never mutate them.
- A `calculator` may be an ASE `Calculator`, or an `assyst.calculators.AseCalculatorConfig`
  such as `Grace(model=...)` or `Morse(...)`. A config is a small frozen dataclass that
  builds the calculator lazily, which keeps it **picklable**. Use a config whenever relaxations
  are sent to other processes or nodes, because ASE calculators usually do not pickle.
- If `calculator` is unset, `Relax` falls back to `structure.calc`.
- Relaxed structures carry a `SinglePointCalculator` with the **relaxer's** energies,
  forces and stress. If the relaxer is not your reference method, those numbers are not
  labels.

## Key parameters

| call | parameter | meaning / default |
|---|---|---|
| `Formulas.range(el, *range_args)` | like `range()` | `range("Cu", 3)` → Cu0, Cu1, Cu2 (the zero is kept). A list of elements gives the **outer product**. |
| `Formulas` algebra | `+` / `\|` / `*` | concatenate / zip (truncates to the shorter) / outer product. Operands must have disjoint elements. |
| `sample(...)` | `spacegroups` | default 1–230 (for `dim=3`) |
| | `min_atoms=1`, `max_atoms=10` | **formulas outside this window are dropped silently**, so raise `max_atoms` when you need bigger cells |
| | `tolerance` | `"metallic"` (default), `"atomic"`, `"molecular"`, `"vdW"`, a radii `dict`, or a `DistanceFilter` |
| | `shuffle=False` | `True` walks the (formula × group) grid in random order, so any prefix of the stream is spread across all formulas. Use it when you consume only the first N structures. |
| | `max_structures`, `rng`, `dim` | cap / seed or `Generator` / 0–3 for point, rod, layer and space groups |
| `Relax` subclasses | `max_steps=100`, `force_tolerance=1e-3` (eV/Å), `algorithm="LBFGS"\|"BFGS"\|"FIRE"`, `calculator` | `Relax` moves positions only. `CellRelax`: shape at fixed volume. `VolumeRelax`: isotropic scaling only. `SymmetryRelax`: everything, but keeps the space group. `FullRelax`: everything. |
| | `pressure=0.0` | **in eV/Å³** (the ASE convention, not GPa): `1 GPa = ase.units.GPa ≈ 0.00624 eV/Å³` |
| `relax(structures, settings, drop_unconverged=False)` | | unconverged results are kept with `info["relax_converged"] = False` and a `UserWarning`; `True` drops them |
| `Rattle(sigma, create_supercells=False, rng=None)` | `sigma` in Å | Gaussian standard deviation per Cartesian component |
| `ElementScaledRattle(sigma, reference, ...)` | `sigma` relative | multiplied by `reference[element]` (Å). Every element must be present in `reference`. |
| `Stretch(hydro, shear, minimum_strain=1e-3, rng=None)` | maxima | each diagonal and off-diagonal strain component is ±U(min(floor, max), max) |
| `RandomChoice(a, b, chance, rng)` | `chance` | probability of **b**, not of a |
| `perturb(structures, perturbations, filters=None, retries=10)` | | yields one structure per (input, perturbation) pair that passes the filters within `retries` |
| `DistanceFilter(radii)` | `dict[str, float]` or a scalar | rejects if any pair has d < r_i + r_j (radii **summed**, so use roughly half a bond length). `.to_tol_matrix()` turns it into a pyxtal tolerance. |
| `AspectFilter(6)`, `VolumeFilter(max)` / `VolumeFilter(min, max)` | | longest/shortest lattice vector; Å³ per atom |
| `EnergyFilter(min_energy, max_energy)`, `ForceFilter(max_force)` | eV/atom; eV/Å | need a `SinglePointCalculator` on each structure, otherwise `ValueError` |
| filter algebra | `&`, `\|` | for `FilterBase` subclasses. Any `callable(Atoms) -> bool` also works. |

Metadata in `atoms.info`: `uuid`, `seed` (the uuid of the original crystal), `lineage` (the
uuids of all parents), `step`, `perturbation`, `relax_converged`,
`symmetry`/`requested spacegroup`, `spacegroup` (the actual one, which can be higher) and
`repeat`. A crystal from `sample()` carries the space-group keys; a crystal from a single
`pyxtal(group, species, num_ions)` call carries only `uuid`/`seed`/`step`.

## Pitfalls

1. **Perturbation amplitudes set what the training set covers.** Small rattles and strains
   give near-duplicate structures, and the fitted potential extrapolates badly outside
   them. Start from the recipe above and do not shrink the amplitudes "to be safe".
2. **When `minimum_strain` exceeds a maximum, the floor is ignored.** `Stretch(hydro=0.05,
   shear=0.005, minimum_strain=0.01)` draws every shear component as exactly ±0.005.
   assyst only emits a `UserWarning`, so read your warnings.
3. **Single-atom cells get no rattled children.** `rattle()` raises `ValueError` on a
   1-atom cell and `perturb()` skips structures that raise `ValueError`, also inside a
   `Rattle + Stretch` series. Use `Rattle(..., create_supercells=True)` (2×2×2 repeat).
4. **Foundation-model relaxations can collapse.** A universal MLIP (GRACE, MACE, …) can
   relax a seed into a spurious deep minimum with fused atoms, and every perturbation
   built from it inherits the defect. Filter with `DistanceFilter(radii)` after each
   relaxation, and after labelling add a lower bound on the energy per atom. Count what
   each filter drops.
5. **The default pyxtal tolerance can produce fused seeds for large atoms.**
   `tolerance="metallic"` is too loose for some elements. Pass `tolerance=` the same radii
   dict (or `DistanceFilter`) that you filter with later. For the low-level `pyxtal()`
   wrapper use `tm=DistanceFilter(radii).to_tol_matrix()`.
6. **The radii dict must cover every element.** A missing element gets NaN, every
   comparison with it is False, and no pair involving it is ever rejected:
   `DistanceFilter({"Cu": 1.0})` accepts any Ag cell.
7. **Atom counts refer to pyxtal's conventional cell, so many (formula, group) pairs do
   not build.** fcc (225) needs a multiple of 4 atoms and bcc (229) a multiple of 2;
   `sample()` skips incompatible pairs silently, and the stream runs dry well below
   `len(formulas) * 230`. For more structures, run further passes with the same
   `Generator`.
8. **pyxtal can raise `RuntimeError` ("long time to generate structure"), and `sample()`
   does not catch it.** The error ends the stream, and everything not yet consumed is
   lost. It occurs with tight tolerances and larger cells. For large grids, call `sample`
   per pair and skip failures:
   ```python
   seeds = []
   for f in formulas:
       for g in range(1, 231):
           try:
               seeds += sample([f], spacegroups=[g], max_atoms=n_max, tolerance=radii, rng=rng)
           except RuntimeError:
               pass                                   # count these and report them
   ```
9. **A structure needs a uuid before lineage means anything.** `sample()`/`pyxtal()`
   structures carry a `uuid`; seeds from elsewhere (`ase.build.bulk`, a database) do not.
   Call `assyst.utils.update_uuid(atoms, step="my_source")` on them. Use `step_of()` to
   identify a structure's stage.
10. **`RandomChoice(a, b, chance)` picks `b` with probability `chance`.** In the recipe
    above, 0.7 therefore favours the second argument. `perturb()` redraws structures that
    fail its filters, so the choice that fails more often ends up under-represented.
11. **`EnergyFilter`/`ForceFilter(missing="ignore")` pass every structure**, labelled or
    not. Keep the default `missing="error"` and apply these filters to labelled structures
    only.
12. **The `DistanceFilter` radii set the shortest contact in the training set.** A
    potential fitted from scratch never sees anything closer. If short-range behaviour
    matters, add compressed or dimer structures, or a repulsive baseline.

## Verifying the output

Run these checks before labelling. Each is cheap.

```python
import collections
from assyst.utils import step_of
print(collections.Counter(step_of(s) for s in training))   # how many structures per stage
print(sum(not s.info.get("relax_converged", True) for s in fullmin), "unconverged of", len(fullmin))
print(len(seeds), "seeds;", len({s.info["seed"] for s in perturbed}), "seeds have perturbed children")
# expect ~8 per minimum; far fewer means a silent drop (1-atom rattles, filters)
print(len(perturbed) / len(fullmin), "perturbed per minimum")
```

- **Coverage plots** (`assyst.plot`): `volume_histogram`, `distance_histogram(rmax=6,
  reduce="min")`, `size_histogram`, `concentration_histogram`, `lattice_angle_histogram`.
  After labelling, also `energy_volume` and `energy_distance`. They take `list[Atoms]` and
  recompute neighbour lists on every call, so subsample very large sets first.
- **Minimum distance**: no structure should sit below your `DistanceFilter` floor. Look at
  the min-distance histogram for a cluster far below the bulk (fused cells).
- **After labelling**: histogram the energy per atom (a far-left tail means holes) and the
  force components. Report every dropped structure by reason.

See `references/api.md` for signatures and `references/versions.md` for porting 0.x code.
