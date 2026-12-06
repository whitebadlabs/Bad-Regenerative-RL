# P1 pilot: result

Run 2026-12-06 on 2 processor cores. 32 training runs, one per training set, plus 2 post-hoc follow-up runs. Predictions are in `PREDICTION.md` (committed before the runs). Raw logs are in `results/` and `results_followup/`. Numbers below come from `analyze.py` (`summary.json`).

## Short answer

The character-sum metric M(S) separated the training sets into two groups, but it did not predict learning speed inside either group.

- All 18 sets with M below 0.25 trained to 100% and 17 of them reached 99% held-out accuracy (family medians 500 to 650 steps).
- All 14 sets with M of 0.6 or more failed. None reached 99% held-out accuracy in 3,000 steps, and none even fitted its own training data (highest final training accuracy: 98.0%; median for the mixed sets: 65%).
- Inside the low group, M ranged from 0.03 to 0.24 and the rank correlation with steps-to-generalize was 0.04 (n = 18). A set with M eight times larger did not learn more slowly.

![M against steps to generalize](scatter.svg)

## Predictions against results

| Prediction | Result | Verdict |
| --- | --- | --- |
| H1: rank correlation of M with steps-to-generalize is 0.6 or more over the 32 sets | 0.77 (p < 0.001) | Holds by the number. It is produced by the two groups, not by a graded trend: the correlation is 0.04 inside the low group, and every run in the high group is tied at "not reached" |
| H2: interval rows and random sets differ by less than 25% in median steps (expected to fail) | 550 against 650 steps, a 15% difference | Holds. My expectation that it would fail was wrong |
| H2b: interval rows and random rows differ by less than 25% | 550 against 500 steps with all runs counted (10%); 550 against 400 if the one random-rows run that stopped at 96% is left out (38%) | Holds under the rule written in `PREDICTION.md` (a run that does not reach the target is ranked last). Sensitive to that one run |
| H3: subgroup rows do not reach 99%, or are at least 2 times slower | Neither coset reached 99%. Final held-out accuracy 17% and 23% | Holds, but see "What the failure is" |
| H4: among mixed sets, steps fall as the swapped fraction rises | Swapped 2%, 5%, 10%, 20%: no run reached the target. Swapped 40%: all 3 runs reached it (800, 1,150, 2,350 steps) | Partly. A step between 20% and 40%, not a gradual fall |

## Family summary

| Family | Sets | M (median) | Reached 99% | Median steps (all runs) | Median final training accuracy |
| --- | --- | --- | --- | --- | --- |
| Random | 5 | 0.031 | 5 of 5 | 650 | 100% |
| Interval rows | 5 | 0.171 | 5 of 5 | 550 | 100% |
| Random rows | 5 | 0.208 | 4 of 5 | 500 | 100% |
| Mixed (subgroup rows with 2% to 40% swapped) | 15 | 0.800 | 3 of 15 | not reached | 65% |
| Subgroup rows | 2 | 1.000 | 0 of 2 | not reached | 46% |

## What the failure is

The plan expected high-M sets to fit their training data and then fail on held-out pairs. That is not what happened. The high-M runs did not fit their training data.

- Subgroup rows, coset 0: training accuracy stayed between 33.2% and 33.7% from step 1,500 to step 3,000, while training loss fell from 1.26 to 1.12. An accuracy of one third and a loss near the natural logarithm of 3 (1.099) are what a model produces when it narrows each answer to 3 candidates and cannot choose between them. This reading is a hypothesis; it was not tested.
- Post-hoc follow-up, same set, 7,000 steps: training accuracy 63.5% and held-out accuracy 26.4% with weight decay 1.0; 89.1% and 38.9% with weight decay 0.1. Still not fitted, still improving slowly.

So the pilot shows that subgroup-derived training sets are much harder to optimize on. It does not show whether a model that eventually fits them generalizes.

## The cleanest comparison

Interval rows, random rows and subgroup rows each show exactly 48 values of a in the first position and every value of b. Only the choice of the 48 values differs. Interval and random rows (M about 0.2): 9 of 10 runs reached 99%. Subgroup rows (M = 1.0): 0 of 2. The arithmetic structure of the row set matters, and M detects the extreme case.

## What this says about the theorem

- At p = 97 the bound from the Generalized Riemann Hypothesis for an interval of 48 residues is 0.66 after normalization. The measured M for the interval sets is 0.16 to 0.23. The theorem's bound is too weak to matter at this size.
- The interval sets learned as fast as random sets. That agrees with the claim "an interval behaves like a random set", but the pilot reaches it by direct measurement, not through the theorem.
- The result gives no evidence that the theorem is useful for small models. It does not test large p, where the bound becomes meaningful and direct computation of M becomes expensive.

## Deviations from the plan

- Model: d_model 64 and MLP width 256, not 128 and 512, to fit the compute.
- One size (50% of pairs), not five. A random third of the pairs reached only 48% held-out accuracy in 5,000 steps in a probe.
- One training run per set, not 3 seeds. Run-to-run spread is large: the 5 random sets took 550 to 1,100 steps.
- p = 97, not 113, because 96 has subgroups of index 2, 3 and 4.
- Three timing probes ran before the predictions were written (disclosed in `PREDICTION.md`).
- Acceptance test "fewer than 15 embedding frequencies above 1%": the 5 random-set models had 13, 17, 5, 8 and 16. Two of 5 fail it. Training stops soon after the model generalizes, so the embedding has had little time to become sparse.

## What was not measured

- Whether subgroup-derived sets are fitted and generalize with much longer training, a different optimizer, or a larger model.
- Any size other than 50%, any prime other than 97, more than one seed per set.
- Experiments I1 (quantization tolerance) and Q1 (accuracy guarantee). They come after Gate A.
- Anything about language models. The scope is one small network on one arithmetic task.

## Gate A

The written criterion (rank correlation of 0.6 or more over at least 30 sets) is met: 0.77 over 32 sets. The criterion was meant to test a graded relation, and the data do not show one. The decision is the user's.

## Three sentences (to be written by the user)

Expected:

Happened:

Why:
