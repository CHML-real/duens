"""Generator x ontology answer matrix and error-correlation estimates."""
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["CorrelationEstimate", "EnsembleMatrix", "effective_n", "estimate_correlation"]


Member = tuple[Hashable, Hashable]


def _codes(values: ArrayLike, name: str, *, minimum: int = 0) -> NDArray[np.int64]:
    arr = np.asarray(values)
    if arr.dtype.kind not in "biuf" or np.any(arr < minimum):
        raise ValueError(f"{name} must contain integer codes >= {minimum}")
    if arr.dtype.kind == "f" and (
        not np.all(np.isfinite(arr)) or np.any(arr >= 2**63) or np.any(arr != np.trunc(arr))
    ):
        raise ValueError(f"{name} must contain representable integer codes")
    if arr.dtype.kind == "u" and np.any(arr > np.iinfo(np.int64).max):
        raise ValueError(f"{name} must contain representable integer codes")
    return arr.astype(np.int64, copy=False)


def effective_n(n: int, rho_bar: float) -> float:
    """Effective number of independent members: n / (1 + (n - 1) * rho_bar).

    Exact for the variance of a mean of n equicorrelated unit-variance errors."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("n must be a positive integer")
    lower = -1.0 / (n - 1) if n > 1 else -1.0
    if not np.isfinite(rho_bar) or not lower - 1e-12 <= rho_bar <= 1.0 + 1e-12:
        raise ValueError("rho_bar is outside the feasible correlation range")
    rho_bar = min(1.0, max(lower, rho_bar))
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
        self.answers = _codes(self.answers, "answers")
        if self.answers.ndim != 2 or not all(self.answers.shape):
            raise ValueError("answers must be (n_items, n_members) with both dimensions positive")
        self.generator = tuple(self.generator)
        self.ontology = tuple(self.ontology)
        if len(self.generator) != self.n_members or len(self.ontology) != self.n_members:
            raise ValueError("one generator id and one ontology id per member")
        try:
            unique_members = len(set(self.members))
        except TypeError as exc:
            raise ValueError("generator and ontology ids must be hashable") from exc
        if unique_members != self.n_members:
            raise ValueError("generator/ontology member pairs must be unique")
        if isinstance(self.n_classes, bool) or not isinstance(self.n_classes, Integral) or self.n_classes < 0:
            raise ValueError("n_classes must be a non-negative integer")
        self.n_classes = max(int(self.n_classes), int(self.answers.max()) + 1)

    @property
    def members(self) -> tuple[Member, ...]:
        return tuple(zip(self.generator, self.ontology, strict=True))

    @classmethod
    def from_columns(cls, columns: Sequence[ArrayLike], generator: Sequence[Hashable],
                     ontology: Sequence[Hashable], n_classes: int = 0) -> EnsembleMatrix:
        vectors = [_codes(column, "answers") for column in columns]
        if not vectors or any(vector.ndim != 1 for vector in vectors):
            raise ValueError("columns must contain at least one vector of answer codes")
        return cls(np.column_stack(vectors), tuple(generator), tuple(ontology), n_classes)

    @property
    def n_items(self) -> int:
        return int(self.answers.shape[0])

    @property
    def n_members(self) -> int:
        return int(self.answers.shape[1])

    def votes(self, weights: ArrayLike | None = None) -> NDArray[np.float64]:
        """(n_items, n_classes) weighted vote counts."""
        if weights is not None and np.iscomplexobj(weights):
            raise ValueError("weights must be real")
        w = np.ones(self.n_members) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (self.n_members,) or not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("weights must contain one finite non-negative value per member")
        with np.errstate(over="ignore"):
            total_weight = w.sum()
        if not np.isfinite(total_weight) or total_weight <= 0:
            raise ValueError("total vote weight must be positive and finite")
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
    members: tuple[Member, ...] = ()
    estimable: NDArray[np.bool_] | None = None


def estimate_correlation(ens: EnsembleMatrix, truth: ArrayLike) -> CorrelationEstimate:
    """Estimate phi on labelled items; report effective size only for varying columns.

    Undefined off-diagonal entries stay zero for matrix operations; estimable identifies
    which columns support a correlation estimate. Truth codes may be absent from the votes.
    """
    y = _codes(truth, "truth")
    if y.shape != (ens.n_items,):
        raise ValueError("one true answer per item")
    if ens.n_items < 2:
        raise ValueError("at least two labelled items are required for correlation estimation")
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
    estimable = sd > 0
    count = int(estimable.sum())
    pairs = estimable[:, None] & estimable[None, :] & ~np.eye(m, dtype=bool)
    rho = float(np.clip(c[pairs].mean(), -1, 1)) if count > 1 else 0.0
    if not count:
        rho = float("nan")
    n_eff = effective_n(count, rho) if count else float("nan")
    return CorrelationEstimate(c, rho, n_eff, err.mean(axis=0), ens.members, estimable)
