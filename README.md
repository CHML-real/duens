# duens

[![PyPI](https://img.shields.io/pypi/v/duens)](https://pypi.org/project/duens/) [![Python](https://img.shields.io/pypi/pyversions/duens)](https://pypi.org/project/duens/) [![CI](https://github.com/CHML-real/duens/actions/workflows/ci.yml/badge.svg)](https://github.com/CHML-real/duens/actions/workflows/ci.yml) [![License: CHML Restricted](https://img.shields.io/badge/license-CHML%20Restricted-red.svg)](LICENSE)

Dual ensembles for generative systems. Combine generators and ontologies, estimate the
correlation of member errors on labelled calibration items, and keep alternative answers
as hypotheses for independent verification.

| Object | Purpose |
| --- | --- |
| `EnsembleMatrix` | Integer-coded answers and one unique (generator ID, ontology ID) pair per member |
| `estimate_correlation` | Phi correlation of error indicators, per-member error rates, and effective size for members with varying calibration errors |
| `Aggregator` | Majority, weighted, correlation-adjusted and ontology-stratified voting |
| `AggregationResult` | Vote counts, all tied leaders and a deterministic winner for callers that need a single class |
| `MinorityRegistry` | Retain observed alternatives with their actual vote shares and optionally write them to `kledger` as conjectures |
| `check_separation` | Check role objects and declared backend and model-family identities |

Only NumPy is required at runtime.

## Install

```bash
pip install duens
pip install 'duens[ledger]'   # optional kledger integration
```

## Quick start

```python
from duens import Aggregator, EnsembleMatrix, MinorityRegistry, estimate_correlation

generators = ["g1", "g2", "g1", "g2"]
ontologies = ["o1", "o1", "o2", "o2"]
calibration = EnsembleMatrix.from_columns(
    [[0, 1, 0, 1], [0, 1, 0, 1], [0, 0, 0, 0], [1, 1, 0, 0]],
    generator=generators, ontology=ontologies,
)
ens = EnsembleMatrix.from_columns(
    [[1, 0], [1, 1], [0, 0], [0, 1]],
    generator=generators, ontology=ontologies,
)

corr = estimate_correlation(calibration, [0, 0, 1, 1])
result = Aggregator().correlation_adjusted_result(ens, corr)
registry = MinorityRegistry()
alternatives = registry.collect(ens, result, batch="example")
print(result.winners, result.support, alternatives)
```

Use `Aggregator().ontology_stratified_result(ens)` for one vote per ontology or
`Aggregator().tally(ens, weights)` for weighted votes. Pass that same result to
`collect()` to preserve vote shares and retain all tied leaders. Winner support
is a share of vote weight. The compatibility methods `majority()`, `weighted()`,
`ontology_stratified()` and `correlation_adjusted()` return one winner per item,
choosing the lowest code on a tie.

Pass the full correlation estimate to align members by ID, even when voting columns
are reordered. A bare correlation matrix is accepted in voting column order. Members
that answered every calibration item incorrectly receive zero weight when using the
full estimate. If every member failed, aggregation reports an error. Effective size
is computed over members with varying errors, and is NaN when none vary.

Each `collect()` call replaces the hypotheses for its batch. Use distinct batch
IDs and pass the same ID to `coverage()` for independent datasets. The omitted
batch ID is a single default batch. With an aggregation result, coverage reports
correct tied leaders separately from unique winners and minority-only answers.

For strict role checks, declare a canonical `backend_id` on each role object and
a `family` on generators and evaluators. Reuse a backend ID for wrappers for the
same backend. These checks rely on caller-provided identities.

## Related packages

| Package | Role |
| --- | --- |
| [epistemic-space](https://pypi.org/project/epistemic-space/) | shared types: predictive simplex, partition lattice, prompt lattice, five-axis outcome, cost ledger |
| [kledger](https://pypi.org/project/kledger/) | two-store knowledge ledger with an append-only event log |
| [epistemic-gate](https://pypi.org/project/epistemic-gate/) | validity gate, efficiency frontier and ontology gate on a MAPIE backend |
| **duens** (this package) | dual ensembles, error-correlation estimates and minority hypotheses |
| [leapsim](https://pypi.org/project/leapsim/) | simulation testbed built on the four packages above |
| [leapsim-bench](https://github.com/CHML-real/leapsim-bench) | benchmark runs; results also on [Hugging Face](https://huggingface.co/datasets/CHML-real/leapsim-bench) |

## Contributors

- 이채문 (Chaemun Lee) — [CHML-real](https://github.com/CHML-real), author
- Claude (Anthropic) — co-author

## License

CHML Restricted License (Korea Exclusion) v1.0 — see [LICENSE](LICENSE).
Use by nationals and legal entities of the Republic of Korea is not permitted, except for the author, Chaemun Lee (이채문).
Versions released before 2026-12-17 remain under the MIT License.
