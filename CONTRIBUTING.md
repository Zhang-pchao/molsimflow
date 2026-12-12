# Contributing

The repository keeps two long-lived branches:

- `devel` is the integration branch for code, tests, and documentation;
- `main` contains changes that have passed the repository checks.

Start short-lived feature branches from current `devel`. Integrate tested
changes back into `devel` and fast-forward `main` for a qualified release.
Retire merged features once consumers can reproduce their builds by tag or
commit. Preserve published tags and avoid rewriting shared history.
For a release, update the package and README versions, the tagged installation
and documentation links, and the changelog. Verify the built distributions
against [release readiness](docs/release_readiness.md).

Package boundaries isolate domains. Branches track review and release state.
Preserve dirty worktrees and unrelated files; never use cleanup or forced ref
updates as an integration strategy.

Keep commits focused, and merge a qualified `devel` release into `main` after
running the checks on Python 3.9 and 3.12:

```bash
python scripts/audit_public_repo.py
python scripts/generate_module_catalog.py --check
python -m compileall -q src scripts tests
PYTHONPATH=src python -m pytest -q
```

Source code, comments, command help, tests, documentation, and commit messages
should be in English. Do not commit private paths, cluster credentials, real
trajectories, generated results, or files from `legacy_sources/`.

New non-trivial numerical or parsing behavior should include one small
synthetic test. Prefer descriptive module and function names, explicit user
inputs, standard-library features, and existing package helpers over new
frameworks or parallel implementations.

Before adding an analysis, inspect `docs/module_catalog.md`, its owning tests and
`docs/postprocess_architecture.md`. Record why an existing owner does or does not
fit its units, identities, PBC, temporal support and schema. Keep material adapters
explicit. After adding or moving public definitions, regenerate the catalog with
`python scripts/generate_module_catalog.py` and review the changed rows.
