"""Pilot of experiment P1: does the character-sum metric M(S) predict how fast
a one-layer transformer generalizes on multiplication modulo p?

Usage: python3 experiments/p1_pilot/run_all.py [--shard I --of N] [--list]
Each run writes experiments/p1_pilot/results/<id>.json. Finished runs are skipped.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from charsum_testbed import charsum, data, fourier, train  # noqa: E402

P = 97
HALF = (P - 1) ** 2 // 2          # 4608 pairs: every set has this size
ROWS = (P - 1) // 2               # 48 rows of a
MAX_STEPS = 3000
CONFIG = dict(d_model=64, n_heads=4, d_mlp=256, lr=1e-3, weight_decay=1.0,
              eval_every=50, target=0.99, patience_evals=3)


def specs():
    out = []
    for s in range(5):
        out.append(("random", dict(size=HALF), s))
    for off in (0, 10, 20, 30, 40):
        out.append(("interval_rows", dict(n=ROWS, offset=off), 0))
    for s in range(5):
        out.append(("random_rows", dict(n=ROWS), s))
    for coset in (0, 1):
        out.append(("subgroup_rows", dict(index=2, coset=coset), 0))
    for frac in (0.02, 0.05, 0.10, 0.20, 0.40):
        for s in range(3):
            out.append(("mixed", dict(index=2, swap_frac=frac), s))
    named = []
    for i, (fam, kw, seed) in enumerate(out):
        tag = "_".join(f"{k}{v}" for k, v in kw.items() if k not in ("size", "n", "index"))
        named.append(dict(id=f"{i:02d}_{fam}{'_' + tag if tag else ''}_s{seed}",
                          family=fam, kwargs=kw, set_seed=seed, train_seed=1000 + i))
    return named


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    for i, sp in enumerate(specs()):
        pairs = data.build(P, sp["family"], seed=sp["set_seed"], **sp["kwargs"])
        m = charsum.charsum_metric(P, pairs)
        if args.list:
            print(f'{sp["id"]:45s} size={m["size"]} M={m["M"]:.4f}')
            continue
        if i % args.of != args.shard:
            continue
        path = os.path.join(out_dir, sp["id"] + ".json")
        if os.path.exists(path):
            continue
        res, model = train.train_run(P, pairs, sp["train_seed"], max_steps=MAX_STEPS,
                                     threads=1, **CONFIG)
        spec = fourier.embedding_spectrum(P, model.embed.detach().numpy()[:P])
        rec = dict(spec=sp, p=P, config=dict(CONFIG, max_steps=MAX_STEPS), charsum=m,
                   result=res, embedding_spectrum=spec)
        with open(path + ".tmp", "w") as f:
            json.dump(rec, f)
        os.replace(path + ".tmp", path)
        print(sp["id"], "M=%.3f" % m["M"], "steps_to_generalize=", res["steps_to_generalize"],
              "final_test_acc=%.4f" % res["final_test_acc"], "sec=", res["seconds"], flush=True)


if __name__ == "__main__":
    main()
