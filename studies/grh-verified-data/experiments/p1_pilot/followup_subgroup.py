"""Post-hoc follow-up (NOT pre-registered): the subgroup-rows runs did not fit
their training data within 3,000 steps. Does a longer run, or a smaller weight
decay, change that?

Usage: python3 experiments/p1_pilot/followup_subgroup.py <weight_decay> <max_steps>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from charsum_testbed import charsum, data, fourier, train  # noqa: E402

P = 97
wd, max_steps = float(sys.argv[1]), int(sys.argv[2])
pairs = data.subgroup_rows(P, 2, coset=0)
res, model = train.train_run(P, pairs, 1015, max_steps=max_steps, threads=1, d_model=64, n_heads=4,
                             d_mlp=256, lr=1e-3, weight_decay=wd, eval_every=50, target=0.99,
                             patience_evals=3)
rec = dict(set="subgroup_rows index 2 coset 0", train_seed=1015, weight_decay=wd, max_steps=max_steps,
           charsum=charsum.charsum_metric(P, pairs), result=res,
           embedding_spectrum=fourier.embedding_spectrum(P, model.embed.detach().numpy()[:P]))
path = os.path.join(HERE, "results_followup", f"subgroup_coset0_wd{wd}_steps{max_steps}.json")
json.dump(rec, open(path, "w"))
print("wd", wd, "steps_run", res["steps_run"], "final_train_acc", round(res["final_train_acc"], 4),
      "final_test_acc", round(res["final_test_acc"], 4), "best_test_acc", round(res["best_test_acc"], 4),
      "final_train_loss", round(res["log"][-1]["train_loss"], 4), flush=True)
