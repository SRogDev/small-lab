# Results — 001 tiny-shakespeare-from-scratch

Run on Kaggle GPU, 2026-11-29. Kernel: private,
`rogeroria/tiny-shakespeare-from-scratch`
(https://www.kaggle.com/code/rogeroria/tiny-shakespeare-from-scratch),
kernelId 148351248, status `complete`, about 4 minutes wall-clock.
The kernel cloned this repo at commit
`2734a072e8642fb780b60ae14dadaa00b6252fab` and ran
`train.py --steps 2000 --device cuda`.

Environment: torch 2.11.0+cu130, CUDA, Tesla T4 16 GB.
Data: 1,115,394 characters, vocab 65; tokens train 1,003,854 /
val 55,770 / test 55,770. Seed 0, batch 32, block 128.
Untrained baseline: ln(65) = 4.1744.

## Loss curves

### small — 816,000 parameters, 31 s

| step | train loss | val loss |
|-----:|-----------:|---------:|
| 0 (init) | 4.2485 | 4.2486 |
| 250 | 2.8180 | 2.8203 |
| 500 | 2.6438 | 2.6983 |
| 750 | 2.4975 | 2.5791 |
| 1000 | 2.3855 | 2.4859 |
| 1250 | 2.3141 | 2.4154 |
| 1500 | 2.2595 | 2.3608 |
| 1750 | 2.2123 | 2.3305 |
| 2000 | 2.1883 | 2.3059 |

Final test loss: **2.4381**.

### big — 2,702,016 parameters, 93 s

| step | train loss | val loss |
|-----:|-----------:|---------:|
| 0 (init) | 4.2635 | 4.2620 |
| 250 | 2.7717 | 2.7927 |
| 500 | 2.5221 | 2.6035 |
| 750 | 2.3704 | 2.4686 |
| 1000 | 2.2584 | 2.3592 |
| 1250 | 2.1474 | 2.2926 |
| 1500 | 2.0859 | 2.2282 |
| 1750 | 2.0287 | 2.1936 |
| 2000 | 2.0053 | 2.1786 |

Final test loss: **2.3490**.

## Samples (temperature 0.8, 300 chars)

Neither model writes coherent Shakespeare — expected at 2000 steps.
Both learned character statistics: word-like chunks, punctuation,
capitalization, line breaks.

small, after `ROMEO:`:

```text
ROMEO:Ada,y hmnwrae,Agtstin o syu,Lrknhmn
hhdeig i isetesn ntefrns wt ter i i rsae
ftt hm rcoetettngbrn lok i hsmnt etres
ohs rcmtrnson nt ntak  i futans.
swc,ad,gs awldecknstdadmn,Nwr:Sgl,Wrld
```

big, after `To be, or not to be,`:

```text
To be, or not to be,Ada!
ol o ecmnslndtns esie nwsete;sbc rie,crm,mns
semtais ad aosanae,aihdta hsfrnnttpo,AseIs
h hdslptddn i eprit:Thr,-eps,Fac
eg frtretyo- i oee'  ntaedy
```

## Hypothesis verdicts

- **H1 (bigger model ends below val loss 2.0): FALSIFIED on the
  threshold.** Big final val loss is 2.1786, above 2.0. The "decreases
  steadily" part held: the loss fell at every eval point and was still
  descending at step 2000, not plateaued. The 2000-step budget was the
  limiting factor, not the model.
- **H2 (bigger beats smaller at the same budget): CONFIRMED.** Big val
  2.1786 < small val 2.3059; test 2.3490 < 2.4381.

## What this demonstrates

The full training cycle works end to end from this repo on free Kaggle
GPU in about 4 minutes: data download, tokenization, training from
random initialization, evaluation, and sampling — with the loss
decreasing smoothly and the larger model winning, exactly as theory
predicts. A falsified threshold is a finding, not a failure: the next
version changes one variable (steps) and tests whether the big model
crosses 2.0.

Machine-readable numbers: `results.json` in this directory.
