# 001 — First real training practice: continue

Date: 2026-11-29. Experiment: `experiments/tiny-shakespeare-from-scratch/`.

## Decision

**Continue.** The lab can run a complete training cycle end to end on
free Kaggle GPU: data download, tokenization, training from random
initialization, evaluation, sampling — in about 4 minutes wall-clock,
with the loss decreasing smoothly and the larger model winning, as
theory predicts.

## Context

This was the lab's first real training run, ordered by the owner as
practice with the newly verified Kaggle GPU. A nanoGPT-style tiny
transformer (two sizes, 0.82M and 2.70M parameters) trained from scratch
on Tiny Shakespeare, 2000 steps each.

## What the run showed

- small: val loss 4.2486 → 2.3059, test 2.4381.
- big: val loss 4.2620 → 2.1786, test 2.3490.
- H1 (big below 2.0) falsified on the threshold; the steady decrease
  held and the curve was still descending at step 2000.
- H2 (bigger beats smaller) confirmed.
- Samples are word-like fragments, not coherent text — expected at this
  budget.

## Options considered

- Stop: no — the cycle works and the open question (does the big model
  cross 2.0 with more steps?) is directly testable.
- Revise the model: no — one variable at a time; the model is fine,
  the budget was the limit.
- Continue with more steps: yes — next version trains 5000 steps, same
  two sizes, everything else fixed.

## Consequences

- The Kaggle GPU route (private kernel, GPU on, internet on, clone the
  repo at the recorded commit) is the lab's standard way to run
  training until a local GPU exists.
- Future experiments copy this experiment's structure (question first,
  falsifiable hypotheses, filled `experiment.yaml`, results in
  `results/`), not its config.
