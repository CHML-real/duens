"""Generator x ontology answer matrix and error-correlation estimates."""
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["CorrelationEstimate", "EnsembleMatrix", "effective_n", "estimate_correlation"]


def effective_n(n: int, rho_bar: float) -> float:
    """Effective number of independent members: n / (1 + (n - 1) * rho_bar).

    Exact for the variance of a mean of n equicorrelated unit-variance errors."""
    if n < 1:
        raise ValueError("n must be at least 1")
    denom = 1.0 + (n - 1) * rho_bar
    return float(n / denom) if denom > 0 else float("inf")


@dataclass
class EnsembleMatrix:
    """answers[i, j] = answer of member j to item i (integer-coded).

    Each member has a generator id and an ontology id, so the design can be
    crossed (several generators x several ontologies)."""

    answers: NDArray[np.int64]
    generator: tuple[Hashable, ...]
    ontology: tuple[Hashable, ...]
    n_classes: int = field(default=0)

    def __post_init__(self) -> None:
        self.answers = np.asarray(self.answers, dtype=np.int64)
        if self.answers.ndim != 2:
            raise ValueError("answers must be (n_items, n_members)")
        m = self.answers.shape[1]
        if len(self.generator) != m or len(self.ontology) != m:
            raise ValueError("one generator id and one ontology id per member")
        if self.answers.min() < 0:
            raise ValueError("answers must be non-negative integer codes")
        self.n_classes = max(self.n_classes, int(self.answers.max()) + 1)

    @classmethod
    def from_columns(cls, columns: Sequence[ArrayLike], generator: Sequence[Hashable],
                     ontology: Sequence[Hashable], n_classes: int = 0) -> EnsembleMatrix:
        return cls(np.column_stack([np.asarray(c) for c in columns]), tuple(generator), tuple(ontology),
                   n_classes)

    @property
    def n_items(self) -> int:
        return int(self.answers.shape[0])

    @property
    def n_members(self) -> int:
        return int(self.answers.shape[1])

    def votes(self, weights: ArrayLike | None = None) -> NDArray[np.float64]:
        """(n_items, n_classes) weighted vote counts."""
        w = np.ones(self.n_members) if weights is None else np.asarray(weights, dtype=float)
        out = np.zeros((self.n_items, self.n_classes))
        rows = np.repeat(np.arange(self.n_items), self.n_members)
        np.add.at(out, (rows, self.answers.ravel()), np.tile(w, self.n_items))
        return out

    def agreement(self) -> NDArray[np.float64]:
        """(m, m) pairwise agreement rates (needs no labels)."""
        a = self.answers
        return np.array([[float(np.mean(a[:, i] == a[:, j])) for j in range(self.n_members)]
                         for i in range(self.n_members)])

    def ontology_groups(self) -> dict[Hashable, list[int]]:
        g: dict[Hashable, list[int]] = {}
        for j, o in enumerate(self.ontology):
            g.setdefault(o, []).append(j)
        return g


@dataclass(frozen=True)
class CorrelationEstimate:
    matrix: NDArray[np.float64]      # (m, m) phi correlation of error indicators
    rho_bar: float                   # mean off-diagonal correlation
    n_eff: float
    error_rate: NDArray[np.float64]  # per member


def estimate_correlation(ens: EnsembleMatrix, truth: ArrayLike) -> CorrelationEstimate:
    """Error correlation on labelled items. Members with constant error indicators
    (always right or always wrong) get correlation 0 with everyone."""
    y = np.asarray(truth)
    if y.shape != (ens.n_items,):
        raise ValueError("one true answer per item")
    err = (ens.answers != y[:, None]).astype(float)
    m = ens.n_members
    sd = err.std(axis=0)
    c = np.eye(m)
    for i in range(m):
        for j in range(i + 1, m):
            if sd[i] > 0 and sd[j] > 0:
                cov = np.mean((err[:, i] - err[:, i].mean()) * (err[:, j] - err[:, j].mean()))
                c[i, j] = c[j, i] = float(cov / (sd[i] * sd[j]))
            else:
                c[i, j] = c[j, i] = 0.0
    off = c[~np.eye(m, dtype=bool)]
    rho = float(off.mean()) if off.size else 0.0
    return CorrelationEstimate(c, rho, effective_n(m, rho), err.mean(axis=0))
