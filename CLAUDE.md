# duens — working rules

- Package code, docstrings, tests, README, CHANGELOG and commit messages are in English.
  Explanations to the maintainer (채문) are in Korean, short.
- `docs/dev/` is the knowledge base (Korean): design.md, decisions.md.
  Record every design change in decisions.md (date — decision — reason).
- Hard rules:
  - numpy is the only required dependency; kledger is optional.
  - Never treat agreement as truth: correlation is estimated on labelled data before it is used.
  - Losing answers are preserved as hypotheses, never silently dropped.
  - Generators, critics and evaluators are separate objects.
- Commits are authored by Chaemun Lee; Claude is added only as `Co-authored-by`.
- Release order: commit → push → tag → GitHub Release → TestPyPI → PyPI.
  Bump the version in both pyproject.toml and src/duens/__init__.py.
