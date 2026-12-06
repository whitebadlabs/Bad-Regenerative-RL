"""Full-batch training with AdamW. Logs train and held-out accuracy."""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from .data import heldout
from .model import OneLayerTransformer, make_batch


def train_run(p, train_pairs, seed, max_steps=20000, eval_every=50, lr=1e-3,
              weight_decay=1.0, target=0.99, patience_evals=3, threads=1,
              d_model=64, n_heads=4, d_mlp=256):
    """Train until held-out accuracy >= target for `patience_evals` evaluations
    in a row, or until max_steps. Returns a result dictionary and the model."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = OneLayerTransformer(p, d_model=d_model, n_heads=n_heads, d_mlp=d_mlp)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    xtr, ytr = make_batch(p, train_pairs)
    xte, yte = make_batch(p, heldout(p, train_pairs))
    log, first_hit, streak, t0 = [], None, 0, time.time()
    step = 0
    for step in range(1, max_steps + 1):
        loss = F.cross_entropy(model(xtr), ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % eval_every == 0 or step == max_steps:
            with torch.no_grad():
                tr_acc = (model(xtr).argmax(-1) == ytr).float().mean().item()
                te_logits = model(xte)
                te_acc = (te_logits.argmax(-1) == yte).float().mean().item()
                te_loss = F.cross_entropy(te_logits, yte).item()
            log.append({"step": step, "train_loss": loss.item(), "train_acc": tr_acc,
                        "test_loss": te_loss, "test_acc": te_acc})
            if te_acc >= target:
                streak += 1
                if first_hit is None:
                    first_hit = step
                if streak >= patience_evals:
                    break
            else:
                streak, first_hit = 0, None
    return {
        "steps_run": step,
        "steps_to_generalize": first_hit,
        "reached_target": first_hit is not None and streak >= patience_evals,
        "final_train_acc": log[-1]["train_acc"],
        "final_test_acc": log[-1]["test_acc"],
        "best_test_acc": max(r["test_acc"] for r in log),
        "seconds": round(time.time() - t0, 1),
        "log": log,
    }, model
