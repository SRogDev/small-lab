# Decision records

Significant decisions about Small Lab — architecture, methodology,
tooling, research direction — are recorded here as short decision
records, one file per decision, so future work can see *why* something
is the way it is.

A record should state: the decision, the context that forced it, the
options considered, the consequences, and the date. Keep each record
short; a decision nobody can read will not be followed.

## Decisions so far

- **001 (2026-11-29): first training practice — continue.**
  `docs/decisions/001-tiny-shakespeare-practice.md`. The full training
  cycle works on free Kaggle GPU; next version trains longer (5000
  steps) to test whether the big model crosses val loss 2.0.

Pending decisions (owner approval required):

- **License** — decided: **MIT**, 2026-11-11. `LICENSE` file added;
  recorded in `pyproject.toml` and the README.
