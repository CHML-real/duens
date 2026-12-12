# duens

Dual ensembles for generative systems: several generators crossed with several ontologies, aggregated with
their error correlations in view. Agreement among correlated members is not evidence of truth, so duens
measures the correlation, discounts it, and keeps losing answers as hypotheses instead of discarding them.

| Object | Purpose |
| --- | --- |
| `EnsembleMatrix` | answers of each member (generator id × ontology id) to each item; votes, pairwise agreement |
| `estimate_correlation` | phi correlation of members' error indicators on labelled items, mean ρ̄, effective size |
| `effective_n` | n / (1 + (n − 1) ρ̄): five members with ρ̄ = 0.9 count as about 1.1 |
| `Aggregator` | majority, weighted, correlation-adjusted (minimum-variance weights), ontology-stratified |
| `MinorityRegistry` | answers that lost the vote, kept with their support; can be written to a `kledger.Ledger` as conjectures |
| `check_separation` | refuses an object that is both generator and evaluator (optionally the same model family) |

Only numpy is required.

## Install

```bash
pip install duens
pip install "duens[ledger]"   # write minority hypotheses into kledger
```

## Quick start

```python
from duens import EnsembleMatrix, Aggregator, MinorityRegistry, estimate_correlation

ens = EnsembleMatrix.from_columns(columns, generator=gen_ids, ontology=onto_ids)
corr = estimate_correlation(calibration_ens, calibration_truth)
print(corr.rho_bar, corr.n_eff)

winners, support = Aggregator().ontology_stratified(ens)
minorities = MinorityRegistry(min_support=0.2).collect(ens, winners)
```

## Contributors

- 이채문 (Chaemun Lee) — [CHML-real](https://github.com/CHML-real), author
- Claude (Anthropic) — co-author

## License

MIT
