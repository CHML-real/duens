"""Aggregation rules and minority preservation."""
from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .matrix import EnsembleMatrix

__all__ = ["Aggregator", "MinorityHypothesis", "MinorityRegistry", "correlation_weights"]


def correlation_weights(corr: ArrayLike, ridge: float = 1e-3) -> NDArray[np.float64]:
    """Minimum-variance weights w = C^-1 1 / (1' C^-1 1), clipped at 0 and renormalised.

    Members whose errors move together share weight instead of each getting a full vote."""
    c = np.asarray(corr, dtype=float)
    m = c.shape[0]
    w = np.linalg.solve(c + ridge * np.eye(m), np.ones(m))
    w = np.clip(w, 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.full(m, 1.0 / m)


class Aggregator:
    """All rules return (winner, support) where support is the winner's vote share."""

    @staticmethod
    def _pick(v: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        win = v.argmax(axis=1)                      # ties -> lowest class code
        tot = v.sum(axis=1)
        sup = np.divide(v[np.arange(len(v)), win], tot, out=np.zeros(len(v)), where=tot > 0)
        return win, sup

    def majority(self, ens: EnsembleMatrix) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        return self._pick(ens.votes())

    def weighted(self, ens: EnsembleMatrix,
                 weights: ArrayLike) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        return self._pick(ens.votes(weights))

    def correlation_adjusted(self, ens: EnsembleMatrix, corr: ArrayLike,
                             ridge: float = 1e-3) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        return self.weighted(ens, correlation_weights(corr, ridge))

    def ontology_stratified(self, ens: EnsembleMatrix) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Each ontology gets one vote in total, split evenly among its members,
        so many members sharing one ontology cannot outvote the others."""
        w = np.zeros(ens.n_members)
        for members in ens.ontology_groups().values():
            w[members] = 1.0 / len(members)
        return self.weighted(ens, w)


class LedgerLike(Protocol):
    def propose(self, query: Hashable, answer: Hashable, source: str, rnd: int = 0,
                **evidence: Any) -> Any: ...


@dataclass(frozen=True)
class MinorityHypothesis:
    item: int
    answer: int
    support: float          # vote share
    members: tuple[int, ...]


@dataclass
class MinorityRegistry:
    """Answers that lost the aggregate but had at least `min_support` vote share.

    They are kept as conjectures for independent verification instead of being
    discarded (agreement among correlated members is not truth)."""

    min_support: float = 0.0
    hypotheses: list[MinorityHypothesis] = field(default_factory=list)

    def collect(self, ens: EnsembleMatrix, winners: ArrayLike,
                weights: ArrayLike | None = None) -> list[MinorityHypothesis]:
        win = np.asarray(winners)
        v = ens.votes(weights)
        tot = v.sum(axis=1)
        found: list[MinorityHypothesis] = []
        for i in range(ens.n_items):
            for k in np.flatnonzero(v[i] > 0):
                if k == win[i]:
                    continue
                share = float(v[i, k] / tot[i]) if tot[i] > 0 else 0.0
                if share > self.min_support or (self.min_support == 0.0 and share > 0):
                    members = tuple(int(j) for j in np.flatnonzero(ens.answers[i] == k))
                    found.append(MinorityHypothesis(i, int(k), share, members))
        self.hypotheses.extend(found)
        return found

    def to_ledger(self, ledger: LedgerLike, rnd: int = 0, query_prefix: str = "item",
                  source: str = "duens.minority") -> list[Any]:
        """Register every collected hypothesis as a conjecture (e.g. in a kledger.Ledger)."""
        return [ledger.propose(f"{query_prefix}{h.item}", h.answer, source, rnd,
                               support=h.support, members=list(h.members)) for h in self.hypotheses]

    def coverage(self, truth: ArrayLike, winners: ArrayLike) -> dict[str, float]:
        """Share of items whose truth is (a) the winner, (b) only a minority hypothesis, (c) absent."""
        y, win = np.asarray(truth), np.asarray(winners)
        minority = {(h.item, h.answer) for h in self.hypotheses}
        n = len(y)
        a = float(np.mean(win == y))
        b = float(np.mean([(i, int(y[i])) in minority and win[i] != y[i] for i in range(n)]))
        return {"winner": a, "minority_only": b, "absent": 1.0 - a - b}
