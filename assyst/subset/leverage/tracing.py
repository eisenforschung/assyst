"""Which structure of which ASSYST step a selection keeps, and which it discards."""

from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from ase import Atoms

from ...utils import step_of as _workflow_step_of
from .scores import configuration_leverage


def step_of(structure: Atoms) -> str:
    """The ASSYST step a structure came from, as recorded in its metadata.

    Reads the ``step`` key the workflow records, so generated, volume relaxed and fully relaxed structures report
    ``pyxtal``, ``volume_relax`` and ``full_relax`` respectively, and perturbed ones their perturbation.  Structures
    that ASSYST did not make report ``"unknown"``.

    The key holds the most recent step only; the structures a configuration came from are in its ``lineage``.

    Args:
        structure (:class:`ase.Atoms`): structure to inspect

    Returns:
        :class:`str`: the name of the step

    See Also:
        :func:`assyst.utils.step_of`: the reader this delegates to
    """
    return _workflow_step_of(structure)


def trace(
    structures: Sequence[Atoms],
    selected: Iterable[int],
    scores: np.ndarray | None = None,
    step: Callable[[Atoms], str] = step_of,
    **kwargs,
) -> pd.DataFrame:
    """Tabulate which structures a selection keeps and which it discards.

    Args:
        structures (:class:`collections.abc.Sequence` of :class:`ase.Atoms`): the pool that was selected from
        selected (:class:`collections.abc.Iterable` of :class:`int`): indices returned by :func:`.select`
        scores (:class:`numpy.ndarray` or None): per-structure leverage scores; computed with
            :func:`.configuration_leverage` if not given
        step (callable): maps a structure to the name of the step that produced it; :func:`.step_of` by default.
            Pass your own to coarsen the names, e.g. to fold every perturbation into one group
        **kwargs: passed to :func:`.configuration_leverage` when `scores` is not given

    Returns:
        :class:`pandas.DataFrame`: one row per structure, with columns ``step``, ``selected``, ``rank`` (position in
        the draw order, ``-1`` if discarded), ``score``, ``number_of_atoms``, ``volume_per_atom`` and ``formula``
    """
    if scores is None:
        scores = configuration_leverage(structures, **kwargs)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(structures),):
        raise ValueError(f"scores must hold one value per structure, not {scores.shape}!")
    rank = np.full(len(structures), -1)
    for position, index in enumerate(selected):
        rank[index] = position
    return pd.DataFrame(
        {
            "step": [step(s) for s in structures],
            "selected": rank >= 0,
            "rank": rank,
            "score": scores,
            "number_of_atoms": [len(s) for s in structures],
            "volume_per_atom": [s.cell.volume / len(s) for s in structures],
            "formula": [s.get_chemical_formula() for s in structures],
        }
    )


def summarize(trace_frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a :func:`.trace` per ASSYST step.

    Args:
        trace_frame (:class:`pandas.DataFrame`): as returned by :func:`.trace`

    Returns:
        :class:`pandas.DataFrame`: one row per step, indexed by step name, with the number of structures in the pool, how
        many were ``selected`` and ``discarded``, the ``selected_fraction`` of that step, the step's share of the
        total leverage of the pool (``score_share``) and its ``mean_score``
    """
    grouped = trace_frame.groupby("step")
    total = trace_frame["score"].sum()
    summary = pd.DataFrame(
        {
            "pool": grouped.size(),
            "selected": grouped["selected"].sum(),
            "mean_score": grouped["score"].mean(),
            "score_share": grouped["score"].sum() / total if total > 0 else 0.0,
        }
    )
    summary["discarded"] = summary["pool"] - summary["selected"]
    summary["selected_fraction"] = summary["selected"] / summary["pool"]
    return summary[["pool", "selected", "discarded", "selected_fraction", "mean_score", "score_share"]]


__all__ = [
    "step_of",
    "trace",
    "summarize",
]
