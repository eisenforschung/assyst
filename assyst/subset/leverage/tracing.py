"""Which structure of which ASSYST step a selection keeps, and which it discards."""

from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from ase import Atoms

from ...utils import step_of
from .scores import configuration_leverage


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
        scores (:class:`numpy.ndarray` or None): per-structure leverage scores, as
            ``select(..., return_scores=True)`` returns them.  Without them they are computed with
            :func:`.configuration_leverage`, which then needs at least a `featurizer` keyword, and which must be
            given the same weights and regularization the selection was made with
        step (callable): maps a structure to the name of the step that produced it; by default
            :func:`assyst.utils.step_of`, which reads the step ASSYST records itself, so generated, volume relaxed
            and fully relaxed structures report ``pyxtal``, ``volume_relax`` and ``full_relax``, perturbed ones their
            perturbation and structures ASSYST did not make ``unknown``.  Pass your own to coarsen the names, e.g. to
            fold every perturbation into one group
        **kwargs: passed to :func:`.configuration_leverage` when `scores` is not given

    Returns:
        :class:`pandas.DataFrame`: one row per structure, with columns ``step``, ``selected``, ``rank`` (position in
        the draw order, ``-1`` if discarded), ``score``, ``number_of_atoms``, ``volume_per_atom`` and ``formula``
    """
    if scores is None:
        if "featurizer" not in kwargs:
            raise ValueError(
                "trace needs the scores of the selection, or a featurizer to compute them with; pass "
                "`scores=` from `select(..., return_scores=True)`, which is also cheaper, or `featurizer=`!"
            )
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
    "trace",
    "summarize",
]
