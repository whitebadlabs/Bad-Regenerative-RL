# Study: character sums and verified data (pilot)

Side study, unrelated to the video work in the rest of this repository. It lives here because this repository was chosen as the place to run it.

Scope: a one-layer transformer trained on multiplication modulo a prime. Nothing here applies to production language models.

- `src/charsum_testbed/`: data families, the character-sum metric M(S), the model, training, and the Fourier analysis of the embedding.
- `tests/`: unit tests. Run `python3 -m unittest discover -s tests`.
- `experiments/p1_pilot/`: `PREDICTION.md` (written before the runs), `run_all.py`, raw results, `RESULT.md`.
- `LEAN_STAGE0_PRECHECK.md`: facts read from the shortened Lean proof of the Generalized Riemann Hypothesis, without a build.

Requirements: Python 3, `torch`, `numpy`. Processor only.

Reproduce the pilot: `python3 experiments/p1_pilot/run_all.py` (about 1 hour on 2 cores), then `python3 experiments/p1_pilot/analyze.py`.
