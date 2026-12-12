import numpy as np
import pytest

from duens import (
    Aggregator,
    EnsembleMatrix,
    MinorityRegistry,
    RoleConflict,
    check_separation,
    correlation_weights,
    effective_n,
    estimate_correlation,
)

K = 10


def _clustered(n, rng, p_cluster_err=0.45, p_ind_err=0.35):
    """4 members share one ontology and fail together; 3 independent members."""
    y = rng.integers(0, K, n)
    cols = []
    shared_fail = rng.random(n) < p_cluster_err
    shared_wrong = (y + rng.integers(1, K, n)) % K
    for _ in range(4):
        cols.append(np.where(shared_fail, shared_wrong, y))
    for _ in range(3):
        fail = rng.random(n) < p_ind_err
        cols.append(np.where(fail, (y + rng.integers(1, K, n)) % K, y))
    ens = EnsembleMatrix.from_columns(cols, generator=["a1", "a2", "a3", "a4", "b1", "b2", "b3"],
                                      ontology=["A", "A", "A", "A", "B1", "B2", "B3"], n_classes=K)
    return ens, y


def test_effective_n_formula():
    assert effective_n(5, 0.0) == pytest.approx(5.0)
    assert effective_n(5, 1.0) == pytest.approx(1.0)
    assert effective_n(5, 0.9) == pytest.approx(5 / 4.6)
    assert effective_n(1, 0.7) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        effective_n(0, 0.1)


def test_correlation_estimate_recovers_structure():
    rng = np.random.default_rng(0)
    ens, y = _clustered(5000, rng)
    est = estimate_correlation(ens, y)
    assert est.matrix[0, 1] > 0.99            # cluster members fail together
    assert abs(est.matrix[4, 5]) < 0.05       # independent members
    assert 1.0 < est.n_eff < 7.0
    assert np.allclose(np.diag(est.matrix), 1.0)
    with pytest.raises(ValueError):
        estimate_correlation(ens, y[:10])


def test_identical_members_count_once():
    rng = np.random.default_rng(1)
    y = rng.integers(0, K, 500)
    col = np.where(rng.random(500) < 0.3, (y + 1) % K, y)
    ens = EnsembleMatrix.from_columns([col] * 4, generator=list("abcd"), ontology=list("wxyz"), n_classes=K)
    est = estimate_correlation(ens, y)
    assert est.rho_bar == pytest.approx(1.0)
    assert est.n_eff == pytest.approx(1.0)


def test_stratified_and_correlation_adjusted_beat_majority():
    rng = np.random.default_rng(2)
    cal_ens, cal_y = _clustered(3000, rng)
    ens, y = _clustered(5000, rng)
    agg = Aggregator()
    maj, _ = agg.majority(ens)
    strat, _ = agg.ontology_stratified(ens)
    corr = estimate_correlation(cal_ens, cal_y).matrix
    cadj, _ = agg.correlation_adjusted(ens, corr)
    acc = {k: float(np.mean(v == y)) for k, v in {"maj": maj, "strat": strat, "cadj": cadj}.items()}
    assert acc["strat"] > acc["maj"] + 0.03
    assert acc["cadj"] > acc["maj"] + 0.03


def test_correlation_weights_share_weight_within_clusters():
    c = np.eye(4)
    c[0, 1] = c[1, 0] = 0.999
    w = correlation_weights(c)
    assert w.sum() == pytest.approx(1.0) and np.all(w >= 0)
    assert w[0] + w[1] == pytest.approx(w[2], rel=0.05)


def test_votes_and_agreement():
    ens = EnsembleMatrix(np.array([[0, 0, 1], [2, 2, 2]]), ("g1", "g2", "g3"), ("o", "o", "p"), n_classes=3)
    assert ens.votes().tolist() == [[2, 1, 0], [0, 0, 3]]
    assert ens.agreement()[0, 1] == 1.0 and ens.agreement()[0, 2] == 0.5
    w, s = Aggregator().majority(ens)
    assert w.tolist() == [0, 2] and s.tolist() == pytest.approx([2 / 3, 1.0])
    with pytest.raises(ValueError):
        EnsembleMatrix(np.zeros((2, 3)), ("a",), ("o",))
    with pytest.raises(ValueError):
        EnsembleMatrix(np.array([[-1]]), ("a",), ("o",))


def test_minority_registry_keeps_truth_that_lost_the_vote():
    rng = np.random.default_rng(3)
    ens, y = _clustered(3000, rng)
    maj, _ = Aggregator().majority(ens)
    reg = MinorityRegistry()
    found = reg.collect(ens, maj)
    cov = reg.coverage(y, maj)
    assert cov["minority_only"] > 0.1
    assert cov["winner"] + cov["minority_only"] + cov["absent"] == pytest.approx(1.0)
    assert all(h.answer != maj[h.item] for h in found)
    strict = MinorityRegistry(min_support=0.3).collect(ens, maj)
    assert len(strict) < len(found)


def test_minority_registry_writes_conjectures_to_kledger():
    kledger = pytest.importorskip("kledger")
    ens = EnsembleMatrix(np.array([[0, 0, 1]]), ("g1", "g2", "g3"), ("o", "o", "p"), n_classes=2)
    reg = MinorityRegistry()
    reg.collect(ens, [0])
    led = kledger.Ledger()
    entries = reg.to_ledger(led, rnd=4)
    assert len(entries) == 1 and entries[0].answer == 1
    assert led.conjectures() == entries and not led.verified()


class _Gen:
    family = "qwen"

    def generate(self, items):
        return items


class _Critic:
    def score(self, items, answers):
        return [0.5] * len(items)


class _Eval:
    def __init__(self, family=None):
        self.family = family

    def verify(self, items, answers):
        return [True] * len(items)


class _Both(_Gen, _Eval):
    pass


def test_role_separation():
    g, c, e = _Gen(), _Critic(), _Eval("llama")
    check_separation([g], [c], [e], strict_family=True)
    with pytest.raises(RoleConflict):
        check_separation([g], [c], [g])                      # no verify()
    both = _Both()
    with pytest.raises(RoleConflict):
        check_separation([both], [], [both])                  # same object twice
    with pytest.raises(RoleConflict):
        check_separation([g], [], [_Eval("qwen")], strict_family=True)
