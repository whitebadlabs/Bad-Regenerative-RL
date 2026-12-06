"""Summarize the P1 pilot: table, rank correlation, family medians, scatter plot.

Usage: python3 experiments/p1_pilot/analyze.py
Writes summary.json and scatter.svg next to this file and prints a table.
"""
import glob
import json
import os
import statistics as st

from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    rows = []
    for path in sorted(glob.glob(os.path.join(HERE, "results", "*.json"))):
        r = json.load(open(path))
        res, cap = r["result"], r["config"]["max_steps"]
        reached = bool(res["reached_target"])
        rows.append(dict(
            id=r["spec"]["id"], family=r["spec"]["family"], kwargs=r["spec"]["kwargs"],
            M=r["charsum"]["M"], reached=reached,
            steps=res["steps_to_generalize"] if reached else None,
            rank_steps=res["steps_to_generalize"] if reached else cap + 1,
            final_test_acc=res["final_test_acc"], best_test_acc=res["best_test_acc"],
            final_train_acc=res["final_train_acc"], steps_run=res["steps_run"],
            n_freq_above_1pct=r["embedding_spectrum"]["n_above_1pct"],
            top5_share=r["embedding_spectrum"]["top5_share"], cap=cap))
    return rows


def med(xs):
    return st.median(xs) if xs else None


def scatter_svg(rows, path):
    w, h, l, b, t, rgt = 680, 380, 60, 50, 20, 150
    cap = rows[0]["cap"]
    marks = {"random": ("circle", "#378ADD"), "interval_rows": ("rect", "#1D9E75"),
             "random_rows": ("diamond", "#BA7517"), "subgroup_rows": ("cross", "#E24B4A"),
             "mixed": ("triangle", "#7F77DD")}
    def x(m): return l + (w - l - rgt) * m
    def y(s): return h - b - (h - b - t) * min(s, cap + 150) / (cap + 150)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="sans-serif" font-size="12">',
           f'<rect width="{w}" height="{h}" fill="white"/>',
           f'<line x1="{l}" y1="{h-b}" x2="{w-rgt}" y2="{h-b}" stroke="#444"/>',
           f'<line x1="{l}" y1="{t}" x2="{l}" y2="{h-b}" stroke="#444"/>',
           f'<line x1="{l}" y1="{y(cap+1)}" x2="{w-rgt}" y2="{y(cap+1)}" stroke="#999" stroke-dasharray="4 4"/>',
           f'<text x="{l+6}" y="{y(cap+1)-6}" fill="#666">not reached within {cap} steps</text>',
           f'<text x="{(l+w-rgt)/2}" y="{h-12}" text-anchor="middle">character-sum metric M(S)</text>',
           f'<text x="16" y="{(h-b+t)/2}" text-anchor="middle" transform="rotate(-90 16 {(h-b+t)/2})">steps to 99% held-out accuracy</text>']
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<text x="{x(v)}" y="{h-b+16}" text-anchor="middle">{v}</text>')
    for s in (0, 1000, 2000, 3000):
        out.append(f'<text x="{l-6}" y="{y(s)+4}" text-anchor="end">{s}</text>')
    def mark(kind, cx, cy, col):
        if kind == "circle": return f'<circle cx="{cx}" cy="{cy}" r="5" fill="{col}" fill-opacity="0.75"/>'
        if kind == "rect": return f'<rect x="{cx-5}" y="{cy-5}" width="10" height="10" fill="{col}" fill-opacity="0.75"/>'
        if kind == "diamond": return f'<path d="M{cx} {cy-6}L{cx+6} {cy}L{cx} {cy+6}L{cx-6} {cy}Z" fill="{col}" fill-opacity="0.75"/>'
        if kind == "triangle": return f'<path d="M{cx} {cy-6}L{cx+6} {cy+5}L{cx-6} {cy+5}Z" fill="{col}" fill-opacity="0.75"/>'
        return f'<path d="M{cx-5} {cy-5}L{cx+5} {cy+5}M{cx-5} {cy+5}L{cx+5} {cy-5}" stroke="{col}" stroke-width="2.5"/>'
    for r in rows:
        k, c = marks[r["family"]]
        out.append(mark(k, round(x(r["M"]), 1), round(y(r["rank_steps"]), 1), c))
    for i, (fam, (k, c)) in enumerate(marks.items()):
        out.append(mark(k, w - rgt + 20, 40 + 22 * i, c))
        out.append(f'<text x="{w-rgt+32}" y="{44+22*i}">{fam.replace("_", " ")}</text>')
    out.append("</svg>")
    open(path, "w").write("\n".join(out))


def main():
    rows = load()
    rows.sort(key=lambda r: (r["M"], r["id"]))
    print("| id | family | M(S) | steps to 99% | final held-out acc | freq > 1% |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in rows:
        steps = r["steps"] if r["reached"] else "not reached"
        print(f'| {r["id"]} | {r["family"]} | {r["M"]:.3f} | {steps} | {r["final_test_acc"]:.4f} | {r["n_freq_above_1pct"]} |')
    rho, pval = spearmanr([r["M"] for r in rows], [r["rank_steps"] for r in rows])
    fam = {}
    for r in rows:
        fam.setdefault(r["family"], []).append(r)
    fam_summary = {}
    for name, rs in fam.items():
        reached = [r["steps"] for r in rs if r["reached"]]
        fam_summary[name] = dict(n=len(rs), n_reached=len(reached), median_steps_reached=med(reached),
                                 median_steps_all_runs=med([r["rank_steps"] for r in rs]),
                                 median_final_train_acc=med([r["final_train_acc"] for r in rs]),
                                 min_steps=min(reached) if reached else None,
                                 max_steps=max(reached) if reached else None,
                                 median_M=med([r["M"] for r in rs]),
                                 median_final_test_acc=med([r["final_test_acc"] for r in rs]))
    mixed = {}
    for r in fam.get("mixed", []):
        mixed.setdefault(r["kwargs"]["swap_frac"], []).append(r)
    mixed_summary = {str(k): dict(M=v[0]["M"], steps=[r["steps"] for r in v],
                                  final_test_acc=[round(r["final_test_acc"], 4) for r in v])
                     for k, v in sorted(mixed.items())}
    rows_only = [r for r in rows if r["family"] in ("interval_rows", "random_rows", "subgroup_rows")]
    rho_rows, p_rows = spearmanr([r["M"] for r in rows_only], [r["rank_steps"] for r in rows_only])
    low = [r for r in rows if r["M"] < 0.3]
    rho_low, p_low = spearmanr([r["M"] for r in low], [r["rank_steps"] for r in low])
    high = [r for r in rows if r["M"] >= 0.3]
    summary = dict(n_sets=len(rows), spearman_all=dict(rho=rho, p=pval),
                   spearman_M_below_0p3=dict(rho=rho_low, p=p_low, n=len(low),
                                             n_reached=sum(r["reached"] for r in low)),
                   M_at_or_above_0p3=dict(n=len(high), n_reached=sum(r["reached"] for r in high),
                                          max_final_train_acc=max(r["final_train_acc"] for r in high),
                                          n_train_acc_below_0p99=sum(r["final_train_acc"] < 0.99 for r in high)),
                   random_spectrum_freq_above_1pct=[r["n_freq_above_1pct"] for r in rows if r["family"] == "random"],
                   spearman_row_families=dict(rho=rho_rows, p=p_rows, n=len(rows_only)),
                   families=fam_summary, mixed=mixed_summary)
    json.dump(summary, open(os.path.join(HERE, "summary.json"), "w"), indent=2)
    scatter_svg(rows, os.path.join(HERE, "scatter.svg"))
    print()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
