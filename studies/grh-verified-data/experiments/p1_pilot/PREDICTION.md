# P1 pilot: predictions

Written 2026-12-06, before the 32 runs in `run_all.py`. Do not edit after the first run.

## Disclosure

Three timing probes ran before this file was written. They are not part of the 32 runs.

- Random half of all pairs, seed 0: held-out accuracy 99.9% at step 750.
- Interval rows (a from 1 to 48, every b): held-out accuracy 98.9% at step 1000 and 99.96% at step 1500.
- Random third of all pairs: held-out accuracy 48% at step 5000. This size is too slow for the pilot, so every set uses half of all pairs.

The predictions below were written with those three results known.

## Setup

- Task: c = a * b mod 97, a and b from 1 to 96. 9,216 pairs.
- Every training set has 4,608 pairs (50%). The held-out set is the other 4,608.
- Model: one layer, d_model 64, 4 heads, MLP width 256. This is smaller than the plan (128 and 512) so that 32 runs fit on 2 processor cores.
- AdamW, learning rate 0.001, weight decay 1.0, full batch, at most 3,000 steps.
- Steps-to-generalize: the first evaluation step (every 50 steps) at which held-out accuracy is 99% or more and stays there for 3 evaluations. A run that does not reach it is recorded as "not reached" and ranked last.
- One training run per set. 32 sets: 5 random, 5 interval rows (offsets 0 to 40), 5 random rows, 2 subgroup rows (the quadratic residues and the other coset), 15 mixed (subgroup rows with 2% to 40% of pairs swapped for random pairs).

## The theorem's bound at this size

For an interval of 48 residues modulo 97, the bound from the Generalized Riemann Hypothesis (about sqrt(N) * log p) is 0.66 after division by N. The measured M for the interval sets is 0.16 to 0.23. A random half has M of about 0.03. So at p = 97 the theorem's bound is too weak to say that an interval looks random, and the pilot uses the directly computed M.

## Predictions

- **H1.** Across the 32 sets, steps-to-generalize rises with M(S). Spearman rank correlation is 0.6 or more.
- **H2.** Interval rows and random sets differ by less than 25% in median steps-to-generalize. Expected to FAIL: the probes suggest interval rows need 1.3 to 2 times as many steps. This is consistent with H1, because M is about 7 times larger for the interval sets.
- **H2b.** Interval rows and random rows (48 random values of a, every b) differ by less than 25% in median steps-to-generalize. Expected to hold: their M values are close (0.16 to 0.24), and both show 48 values of a in the first position.
- **H3.** Subgroup rows do not reach 99% within 3,000 steps, or need at least 2 times the median steps of the random sets.
- **H4.** Among the mixed sets, steps-to-generalize falls as the swapped fraction rises (as M falls from 0.96 to 0.20).

## Known confound

M is not the only thing that differs between families. Random sets show every residue in the first position; the three row families show only 48. The comparison "subgroup rows against interval rows and random rows" holds that count fixed at 48 and changes only M (1.0 against about 0.2). That comparison is the cleanest test in the pilot.

## What a failure means

If H1 fails, M does not predict learning speed at this scale and the theory track stops here.
