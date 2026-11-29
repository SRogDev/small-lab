# 001 — Tiny transformer from scratch on Tiny Shakespeare

First real training practice in Small Lab: a nanoGPT-style tiny transformer
trained from random initialization on Tiny Shakespeare, end to end, on a
few minutes of Kaggle GPU.

## Research question

Can a tiny transformer trained from random initialization learn the
structure of a small text corpus — measurably, end to end — on a few
minutes of free GPU?

## Hypotheses

1. Training and validation loss decrease steadily from the untrained
   baseline (~ln 65 = 4.17) and the bigger model ends below a validation
   loss of **2.0** after 2000 steps. Falsified if final validation loss
   stays at or above 2.0, or the loss curve does not decrease.
2. The bigger model (~2.7M parameters) reaches a **lower** validation loss
   than the smaller model (~0.8M) under the same step budget and data.
   Falsified if its final validation loss is equal to or higher.

Baseline: the untrained model itself — its initial train/val loss is
printed before step 1 (expected near ln 65 = 4.17).

## Design

Character-level tokenizer (vocab 65). Two sizes, same data, same budget
(2000 steps, batch 32, block 128, AdamW lr 1e-3 with warmup + cosine
decay, seed 0):

| model | layers | heads | dim | parameters |
|-------|--------|-------|-----|------------|
| small | 4 | 4 | 128 | 816,000 |
| big | 6 | 6 | 192 | 2,702,016 |

Data: Tiny Shakespeare, public domain, from Karpathy's char-rnn
(`train.py` downloads it and prints source + license). Splits are
contiguous: train 90%, validation 5%, test 5% (test evaluated once at
the end, never tuned on).

## How to run

CPU smoke run (tiny, for the code path — not the real run):

```bash
uv run python experiments/tiny-shakespeare-from-scratch/train.py --steps 30 --device cpu
```

Real run (Kaggle GPU): a private kernel, GPU on, internet on, whose single
cell clones this repo at the recorded commit and runs
`train.py --steps 2000` on the Kaggle T4. The exact kernel cell is kept in
`results/kernel-cell.txt` after the run. Full configuration lives in
`experiment.yaml`.

## Results

_Pending — filled in after the Kaggle run, with measured numbers only._

## Decision

_Pending — continue / revise / stop, recorded after the run._
