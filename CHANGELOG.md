# Changelog

## [Unreleased]

### Documentation

- README: PyPI, Python, CI and license badges, a related-packages table and PyPI install commands.

## [0.1.1] - 2026-12-12

- Correlation estimates carry member identities and flag constant calibration errors.
- Aggregation results preserve tied leaders and carry vote counts into batch-scoped hypothesis tracking.
- Reject invalid vote inputs, duplicate member pairs, and missing or shared identities in strict role checks.
- Document installation from GitHub while there is no public package distribution.

## [0.1.0] - 2026-12-12

### Added
- `EnsembleMatrix` with votes, agreement and ontology groups.
- `estimate_correlation`, `effective_n`.
- `Aggregator`: majority, weighted, correlation-adjusted, ontology-stratified; `correlation_weights`.
- `MinorityRegistry` with coverage report and export to a ledger.
- Role protocols (`Generator`, `Critic`, `Evaluator`) and `check_separation`.
