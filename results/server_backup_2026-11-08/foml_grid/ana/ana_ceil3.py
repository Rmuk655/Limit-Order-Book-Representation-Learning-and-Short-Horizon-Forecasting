"""Part 3: unanimous-wrong tokens (noise candidates) and test-distribution reweighting of holdout LAS."""
import sys, os, pickle, collections, glob, hashlib
sys.path.insert(0, os.getcwd())
from common import setup, split_data, score
def P(*a): print(*a, flush=True)
def r4(x): return round(x, 4)
train, test, ae, ptags = setup(); fit, dev = split_data(train, "split101")
NDEV = sum(len(s["words"]) for s in dev)
def load(f):
    x = pickle.load(open(f, "rb"))
    return [([int(h) for h in a[0]], [str(r) for r in a[1]]) for a in x]
names = {"FINAL": "out/pred_split101_nn_zc_0.pkl", "graph2": "out/pred_split101_graph2_11.pkl", "graph1": "ana/lap/pred_split101_graph_11.pkl",
         "hyb": "ana/lap/pred_split101_hyb_11.pkl", "beam": "ana/lap/pred_split101_beam_11.pkl", "static": "ana/lap/pred_split101_static_11.pkl",
         "dyn": "out/pred_split101_dyn_11.pkl", "dynnm": "out/pred_split101_dynnm_11.pkl"}
for f in sorted(glob.glob("out/pred_split101_stackfnmz_*.pkl")):
    b = os.path.basename(f)[:-4].split("_")[-1]
    if b.isdigit(): names["seed" + b] = f
pr = {k: load(v) for k, v in names.items()}
P("systems", len(pr))
fitset = set(tuple(s["words"]) for s in fit)
un = []; ung = collections.Counter(); unr = collections.Counter(); unh = 0
for si, s in enumerate(dev):
    for t in range(len(s["words"])):
        outs = set((p[si][0][t], p[si][1][t]) for p in pr.values())
        if len(outs) == 1:
            o = outs.pop()
            if o != (s["heads"][t], s["rels"][t]):
                un.append((si, t)); unr[s["rels"][t]] += 1; unh += o[0] != s["heads"][t]
                ung[(s["rels"][t], o[1])] += 1
P("UNANIMOUS_WRONG tokens", len(un), "pts", round(100 * len(un) / NDEV, 2), "head_wrong", unh, "label_only", len(un) - unh)
P("UNANIMOUS_WRONG top gold rels", unr.most_common(12))
P("UNANIMOUS_WRONG top (gold,pred) rel pairs", ung.most_common(12))
F = pr["FINAL"]
bins = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 60), (61, 9999)]
def b_(n): return next(i for i, (lo, hi) in enumerate(bins) if lo <= n <= hi)
tok = collections.Counter(); ok = collections.Counter()
for (H, R), s in zip(F, dev):
    if tuple(s["words"]) in fitset: continue
    b = b_(len(s["words"]))
    for h, r, gh, gr in zip(H, R, s["heads"], s["rels"]): tok[b] += 1; ok[b] += h == gh and r == gr
ntt = sum(len(s["words"]) for s in test); tt = collections.Counter()
for s in test: tt[b_(len(s["words"]))] += len(s["words"])
nd = sum(tok.values())
P("BINS [bin, dev_noncopy_share, test_share, dev_noncopy_LAS]", [(bins[i], r4(tok[i] / nd), r4(tt[i] / ntt), r4(ok[i] / max(tok[i], 1))) for i in range(len(bins))])
P("REWEIGHT dev_noncopy_LAS", r4(sum(ok.values()) / nd), "reweighted_to_test_lengths", r4(sum(tt[i] / ntt * ok[i] / max(tok[i], 1) for i in range(len(bins)))))
