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
    corr = estimate_correlation(cal_ens, cal_y)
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
    backend_id = "generator"

    def generate(self, items):
        return items


class _Critic:
    backend_id = "critic"

    def score(self, items, answers):
        return [0.5] * len(items)


class _Eval:
    backend_id = "evaluator"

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



def _ensemble(answers, members):
    generators, ontologies = zip(*members, strict=True)
    return EnsembleMatrix(np.array(answers), generators, ontologies)


def test_calibration_is_aligned_by_member_and_rejects_other_members():
    members = list(zip("abcd", "xyzw", strict=True))
    calibration = _ensemble([[0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]], members)
    estimate = estimate_correlation(calibration, [0, 0, 0, 0])
    first = _ensemble([[0, 0, 1, 1]], members)
    reordered = _ensemble([[1, 1, 0, 0]], members[2:] + members[:2])
    agg = Aggregator()
    assert agg.correlation_adjusted(first, estimate)[0].tolist() == [1]
    assert agg.correlation_adjusted(reordered, estimate)[0].tolist() == [1]
    assert agg.correlation_adjusted(reordered, estimate)[1] == pytest.approx(
        agg.correlation_adjusted(first, estimate)[1]
    )
    other = _ensemble([[1, 1, 0, 0]], members[:3] + [("e", "w")])
    with pytest.raises(ValueError, match="same generator/ontology"):
        agg.correlation_adjusted(other, estimate)
    with pytest.raises(ValueError, match="dimensions"):
        agg.correlation_adjusted(other, np.eye(3))


def test_always_wrong_members_have_zero_weight_and_their_answers_survive():
    members = [("a", "x"), ("b", "y"), ("c", "z")]
    calibration = _ensemble([[1, 1, 0], [1, 1, 1], [1, 1, 0], [1, 1, 1]], members)
    corr = estimate_correlation(calibration, [0, 0, 0, 0])
    assert corr.estimable.tolist() == [False, False, True]
    assert corr.n_eff == 1
    ens = _ensemble([[1, 1, 0]], members)
    result = Aggregator().correlation_adjusted_result(ens, corr)
    assert result.winners.tolist() == [0]
    alternative, = MinorityRegistry().collect(ens, result)
    assert (alternative.answer, alternative.support, alternative.members) == (1, 0, (0, 1))
    assert alternative.tied_top is False
    assert MinorityRegistry(1e-15).collect(ens, result) == []
    failed = estimate_correlation(_ensemble([[1, 1, 1]] * 2, members), [0, 0])
    assert np.isnan(failed.rho_bar) and np.isnan(failed.n_eff)
    with pytest.raises(ValueError, match="no member"):
        Aggregator().correlation_adjusted(ens, failed)


def test_alternatives_use_actual_weighted_share_and_inclusive_threshold():
    ens = _ensemble([[0, 0, 0, 0, 1, 1]], list(zip("abcdef", "AAAABC", strict=True)))
    result = Aggregator().ontology_stratified_result(ens)
    assert result.winners.tolist() == [1]
    assert MinorityRegistry(0.5).collect(ens, result) == []
    alternative, = MinorityRegistry(1 / 3).collect(ens, result)
    assert alternative.answer == 0 and alternative.support == pytest.approx(1 / 3)
    simple = _ensemble([[0, 0, 0, 0, 1]], list(zip("abcde", "AAAAA", strict=True)))
    assert len(MinorityRegistry(0.2).collect(simple, Aggregator().tally(simple))) == 1


@pytest.mark.parametrize("n_cluster", [9, 10])
def test_stratified_tie_is_independent_of_member_count(n_cluster):
    ens = _ensemble(
        [[0] * n_cluster + [1]],
        [(j, "A") for j in range(n_cluster)] + [(0, "B")],
    )
    agg = Aggregator()
    result = agg.ontology_stratified_result(ens)
    assert result.leaders.tolist() == [[True, True]]
    assert agg.ontology_stratified(ens)[0].tolist() == [0]
    reg = MinorityRegistry()
    assert [(h.answer, h.tied_top) for h in reg.collect(ens, result)] == [(0, True), (1, True)]
    assert reg.coverage([1], result) == {"winner": 0.0, "minority_only": 0.0, "absent": 0.0, "tied_top": 1.0}


def test_registry_scopes_coverage_and_ledger_queries_to_batch():
    members = [("a", "x"), ("b", "y"), ("c", "z")]
    old = _ensemble([[0, 0, 1]], members)
    new = _ensemble([[0, 0, 0]], members)
    reg = MinorityRegistry()
    reg.collect(old, [0])
    reg.collect(new, [0])
    assert reg.coverage([1], [0])["absent"] == 1
    reg.collect(old, [0], batch="old")
    reg.collect(new, [0], batch="new")
    assert reg.coverage([1], [0], batch="new")["minority_only"] == 0
    assert reg.coverage([1], [0], batch="old")["minority_only"] == 1
    reg.collect(old, [0], batch="old")
    assert len(reg.hypotheses) == 1
    kledger = pytest.importorskip("kledger")
    entry, = reg.to_ledger(kledger.Ledger())
    assert entry.query == ("item", "old", 0)


@pytest.mark.parametrize("answers", [[[1.9, -0.4]], [[np.nan, 1]], [[1 + 1j, 0]], [[2**63, 0]]])
def test_invalid_answer_codes_are_rejected(answers):
    with pytest.raises(ValueError):
        _ensemble(answers, [("a", "x"), ("b", "y")])


@pytest.mark.parametrize("weights", [[0, 0], [-1, 1], [np.nan, 1], [1], [[0, 1]], [1e308, 1e308]])
def test_invalid_weights_do_not_create_a_winner(weights):
    ens = _ensemble([[1, 2]], [("a", "x"), ("b", "y")])
    with pytest.raises(ValueError):
        Aggregator().weighted(ens, weights)


def test_invalid_members_calibration_and_coverage_are_rejected():
    members = [("a", "x"), ("b", "y")]
    with pytest.raises(ValueError, match="unique"):
        _ensemble([[1, 2]], [members[0]] * 2)
    with pytest.raises(ValueError, match="at least two"):
        estimate_correlation(_ensemble([[0, 0]], members), [0])
    with pytest.raises(ValueError, match="truth"):
        estimate_correlation(_ensemble([[0, 1], [1, 0]], members), [0.5, 0])
    with pytest.raises(ValueError, match="correlation matrix"):
        correlation_weights([[1, 1.5], [1.5, 1]])
    with pytest.raises(ValueError, match="winner"):
        MinorityRegistry().coverage([0, 1], [0])


def test_strict_role_checks_reject_undeclared_or_shared_backend():
    gen = _Gen()
    evaluator = _Eval("llama")
    evaluator.backend_id = gen.backend_id
    with pytest.raises(RoleConflict, match="backend"):
        check_separation([gen], [], [evaluator], strict_family=True)
    evaluator.backend_id = None
    with pytest.raises(RoleConflict, match="declare a backend_id"):
        check_separation([gen], [], [evaluator], strict_family=True)
    with pytest.raises(RoleConflict, match="declare a non-empty family"):
        check_separation([gen], [], [_Eval()], strict_family=True)
