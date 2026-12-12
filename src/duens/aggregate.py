"""Aggregation rules and minority preservation."""
from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .matrix import CorrelationEstimate, EnsembleMatrix, _codes

__all__ = ["AggregationResult", "Aggregator", "MinorityHypothesis", "MinorityRegistry", "correlation_weights"]


def correlation_weights(corr: ArrayLike, ridge: float = 1e-3) -> NDArray[np.float64]:
    """Solve for minimum-variance weights, then clip at zero and renormalise."""
    if np.iscomplexobj(corr):
        raise ValueError("corr must be real")
    c = np.asarray(corr, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or not c.shape[0]:
        raise ValueError("corr must be a non-empty square matrix")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and non-negative")
    if (
        not np.all(np.isfinite(c))
        or not np.allclose(c, c.T, rtol=0, atol=1e-10)
        or not np.allclose(np.diag(c), 1.0, rtol=0, atol=1e-10)
        or np.linalg.eigvalsh(c)[0] < -1e-10
    ):
        raise ValueError("corr must be a finite, symmetric correlation matrix with unit diagonal")
    m = c.shape[0]
    try:
        w = np.linalg.solve(c + ridge * np.eye(m), np.ones(m))
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular correlation matrix; use a positive ridge") from exc
    w = np.clip(w, 0.0, None)
    total = w.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("could not compute finite, positive correlation weights")
    return w / total


@dataclass(frozen=True, eq=False)
class AggregationResult:
    """Vote counts, all leading classes, and a deterministic compatibility winner."""

    ensemble: EnsembleMatrix = field(repr=False)
    votes: NDArray[np.float64]
    leaders: NDArray[np.bool_]
    winners: NDArray[np.int64]
    support: NDArray[np.float64]


class Aggregator:
    """Legacy rules return (winner, support); result methods expose ties and vote counts."""

    def tally(self, ens: EnsembleMatrix, weights: ArrayLike | None = None) -> AggregationResult:
        votes = ens.votes(weights)
        best = votes.max(axis=1)
        leaders = (votes > 0) & np.isclose(votes, best[:, None], rtol=1e-12, atol=0.0)
        winners = leaders.argmax(axis=1)
        support = votes[np.arange(len(votes)), winners] / votes.sum(axis=1)
        for array in (votes, leaders, winners, support):
            array.flags.writeable = False
        return AggregationResult(ens, votes, leaders, winners, support)

    def majority(self, ens: EnsembleMatrix) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        result = self.tally(ens)
        return result.winners.copy(), result.support.copy()

    def weighted(self, ens: EnsembleMatrix,
                 weights: ArrayLike) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        result = self.tally(ens, weights)
        return result.winners.copy(), result.support.copy()

    def correlation_adjusted_result(
        self, ens: EnsembleMatrix, corr: ArrayLike | CorrelationEstimate, ridge: float = 1e-3,
    ) -> AggregationResult:
        """Align labelled calibration by member ID. A bare matrix uses ensemble column order."""
        if not isinstance(corr, CorrelationEstimate):
            matrix = np.asarray(corr)
            if matrix.shape != (ens.n_members, ens.n_members):
                raise ValueError("correlation matrix dimensions must match the ensemble")
            return self.tally(ens, correlation_weights(matrix, ridge))

        positions = {member: i for i, member in enumerate(corr.members)}
        if len(corr.members) != ens.n_members or positions.keys() != set(ens.members):
            raise ValueError("calibration and voting must contain the same generator/ontology member pairs")
        order = [positions[member] for member in ens.members]
        expected_shape = (ens.n_members, ens.n_members)
        if corr.matrix.shape != expected_shape or corr.error_rate.shape != (ens.n_members,):
            raise ValueError("calibration dimensions must match its member IDs")
        if np.any(~np.isfinite(corr.error_rate) | (corr.error_rate < 0) | (corr.error_rate > 1)):
            raise ValueError("calibration error rates must be finite probabilities")
        eligible = np.flatnonzero(corr.error_rate[order] < 1.0)
        if not eligible.size:
            raise ValueError("no member answered any calibration item correctly")
        weights = np.zeros(ens.n_members)
        aligned = np.asarray(order)[eligible]
        weights[eligible] = correlation_weights(corr.matrix[np.ix_(aligned, aligned)], ridge)
        return self.tally(ens, weights)

    def correlation_adjusted(self, ens: EnsembleMatrix, corr: ArrayLike | CorrelationEstimate,
                             ridge: float = 1e-3) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        result = self.correlation_adjusted_result(ens, corr, ridge)
        return result.winners.copy(), result.support.copy()

    def ontology_stratified_result(self, ens: EnsembleMatrix) -> AggregationResult:
        """Each ontology gets one vote in total, split evenly among its members."""
        weights = np.zeros(ens.n_members)
        for members in ens.ontology_groups().values():
            weights[members] = 1.0 / len(members)
        return self.tally(ens, weights)

    def ontology_stratified(self, ens: EnsembleMatrix) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        result = self.ontology_stratified_result(ens)
        return result.winners.copy(), result.support.copy()


class LedgerLike(Protocol):
    def propose(self, query: Hashable, answer: Hashable, source: str, rnd: int = 0,
                **evidence: Any) -> Any: ...


@dataclass(frozen=True)
class MinorityHypothesis:
    item: int
    answer: int
    support: float
    members: tuple[int, ...]
    tied_top: bool = False
    batch: Hashable | None = None


@dataclass
class MinorityRegistry:
    """Retain observed alternatives at or above min_support, including zero-weight answers by default."""

    min_support: float = 0.0
    hypotheses: list[MinorityHypothesis] = field(default_factory=list)

    def collect(
        self, ens: EnsembleMatrix, winners: ArrayLike | AggregationResult,
        weights: ArrayLike | None = None, *, batch: Hashable | None = None,
    ) -> list[MinorityHypothesis]:
        """Replace the collection for this batch. Pass a tally to reuse its votes and retain tied leaders."""
        if not 0 <= self.min_support <= 1:
            raise ValueError("min_support must be between zero and one")
        hash(batch)
        if isinstance(winners, AggregationResult):
            if winners.ensemble is not ens or weights is not None:
                raise ValueError("use the tally's ensemble and vote weights")
            votes = winners.votes
            leaders = winners.leaders
            tied = leaders.sum(axis=1) > 1
            win = np.where(tied, -1, winners.winners)
        else:
            win = _winner_codes(winners, ens.n_items, ens.n_classes)
            votes = ens.votes(weights)
            leaders = None
        totals = votes.sum(axis=1)
        found: list[MinorityHypothesis] = []
        for i, row in enumerate(ens.answers):
            for code in np.unique(row):
                if code == win[i]:
                    continue
                share = float(votes[i, code] / totals[i])
                if share < self.min_support and not np.isclose(share, self.min_support, rtol=1e-12, atol=0):
                    continue
                members = tuple(int(j) for j in np.flatnonzero(row == code))
                tied_top = bool(leaders is not None and win[i] == -1 and leaders[i, code])
                found.append(MinorityHypothesis(i, int(code), share, members, tied_top, batch))
        self.hypotheses[:] = [hypothesis for hypothesis in self.hypotheses if hypothesis.batch != batch]
        self.hypotheses.extend(found)
        return found

    def to_ledger(self, ledger: LedgerLike, rnd: int = 0, query_prefix: str = "item",
                  source: str = "duens.minority") -> list[Any]:
        """Register collected hypotheses as conjectures, with batch-scoped query IDs."""
        entries = []
        for h in self.hypotheses:
            query: Hashable = f"{query_prefix}{h.item}"
            if h.batch is not None:
                query = (query_prefix, h.batch, h.item)
            evidence: dict[str, Any] = {"support": h.support, "members": list(h.members)}
            if h.tied_top:
                evidence["tied_top"] = True
            entries.append(ledger.propose(query, h.answer, source, rnd, **evidence))
        return entries

    def coverage(self, truth: ArrayLike, winners: ArrayLike | AggregationResult, *,
                 batch: Hashable | None = None) -> dict[str, float]:
        """Measure unique wins, retained alternatives and absences for one batch.

        With a tally, correct tied leaders are reported separately as tied_top.
        """
        y = _codes(truth, "truth")
        if y.ndim != 1 or not y.size:
            raise ValueError("truth must be a non-empty vector of answer codes")
        tied_truth = np.zeros(len(y), dtype=bool)
        if isinstance(winners, AggregationResult):
            win = _winner_codes(winners.winners, len(y), winners.ensemble.n_classes)
            tied = winners.leaders.sum(axis=1) > 1
            rows = np.flatnonzero(tied & (y < winners.ensemble.n_classes))
            tied_truth[rows] = winners.leaders[rows, y[rows]]
            win = np.where(tied, -1, win)
        else:
            win = _winner_codes(winners, len(y))
        unique_truth = win == y
        minority = {(h.item, h.answer) for h in self.hypotheses if h.batch == batch}
        retained = np.array([(i, int(code)) in minority for i, code in enumerate(y)])
        minority_truth = retained & ~unique_truth & ~tied_truth
        result = {
            "winner": float(unique_truth.mean()),
            "minority_only": float(minority_truth.mean()),
            "absent": float((~unique_truth & ~minority_truth & ~tied_truth).mean()),
        }
        if isinstance(winners, AggregationResult):
            result["tied_top"] = float(tied_truth.mean())
        return result


def _winner_codes(winners: ArrayLike, n_items: int, n_classes: int | None = None) -> NDArray[np.int64]:
    codes = _codes(winners, "winners", minimum=-1)
    if codes.shape != (n_items,) or (n_classes is not None and np.any(codes >= n_classes)):
        raise ValueError("winners must contain one valid code per item (-1 for no unique winner)")
    return codes
