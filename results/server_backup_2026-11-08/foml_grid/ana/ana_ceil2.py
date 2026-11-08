"""Ceiling decomposition part 2 (read-only). Run from ~/foml_grid: DATA_DIR=$PWD/data python3 ana/ana_ceil2.py"""
import sys, os, pickle, collections, glob, random, hashlib, time
sys.path.insert(0, os.getcwd())
from common import setup, split_data, score
t0 = time.time()
def P(*a): print(*a, flush=True)
def r4(x): return round(x, 4)
train, test, ae, ptags = setup(); fit, dev = split_data(train, "split101")
NDEV = sum(len(s["words"]) for s in dev)
def lab(s, t):
    h = s["heads"][t]; return ("R" if h == 0 else h - (t + 1), s["rels"][t])
def norm(x, ref):
    if not isinstance(x, (list, tuple)) or len(x) != len(ref): return None
    out = []
    for e, s in zip(x, ref):
        if not isinstance(e, (list, tuple)) or len(e) < 2: return None
        H, R = [int(h) for h in e[0]], [str(r) for r in e[1]]
        if len(H) != len(s["words"]) or len(R) != len(s["words"]): return None
        out.append((H, R))
    return out
files = [("srv:" + os.path.basename(f)[14:-4], f) for f in sorted(glob.glob("out/pred_split101_*.pkl"))]
files += [("lap:" + os.path.basename(f)[14:-4], f) for f in sorted(glob.glob("ana/lap/pred_split101_*.pkl"))]
preds, seen, sc = {}, {}, {}
for name, f in files:
    try: y = norm(pickle.load(open(f, "rb")), dev)
    except Exception as e: P("loadfail", name, repr(e)[:60]); continue
    if y is None: P("badformat", name); continue
    h = hashlib.md5(repr(y).encode()).hexdigest()
    if h in seen: continue
    seen[h] = name; preds[name] = y; sc[name] = score(dev, y)
for n in ("lap:graph_11", "lap:nn_0", "lap:stackrel_0", "lap:stackrelpn_0"): P("SCORE", n, [r4(v) for v in sc[n]] if n in sc else "missing/dup")
P("POOL size", len(preds))
FN = "srv:nn_zc_0"; F = preds[FN]; FV = set(w for s in fit for w in s["words"])

# copies / near-dups dev vs fit
fitset = set(tuple(s["words"]) for s in fit)
def mkeys(w): return [(len(w), p, tuple(w[:p]), tuple(w[p + 1:])) for p in range(len(w))]
fitmk = set()
for s in fit:
    if len(s["words"]) >= 4: fitmk.update(mkeys(s["words"]))
copy_s = set(si for si, s in enumerate(dev) if tuple(s["words"]) in fitset)
nd_s = set(si for si, s in enumerate(dev) if si not in copy_s and len(s["words"]) >= 4 and any(k in fitmk for k in mkeys(s["words"])))
P("DEV copy_sents", len(copy_s), "neardup1_sents", len(nd_s), "neardup1_tokens", sum(len(dev[si]["words"]) for si in nd_s))

def nonproj(par, n):
    def dom(h, k):
        c = 0
        while k != 0 and c <= n + 1:
            if k == h: return True
            k = par[k]; c += 1
        return h == 0
    res = set()
    for d in range(1, n + 1):
        h = par[d]; lo, hi = min(h, d), max(h, d)
        for k in range(lo + 1, hi):
            if not dom(h, k): res.add(d); break
    return res
kids = []
for s in dev:
    k_ = collections.defaultdict(set)
    for t, (h, r) in enumerate(zip(s["heads"], s["rels"])): k_[h - 1].add(r)
    kids.append(k_)
def cls(si, t):
    s = dev[si]; r = s["rels"][t]
    if r == "punct": return "punct"
    if r == "root": return "root"
    if r in ("conj", "cc", "cc:preconj"): return "coord"
    if r == "nmod:poss": return "modifier"
    if (r.startswith("obl") or r.startswith("nmod")) and "case" in kids[si][t]: return "PP"
    if r in ("ccomp", "xcomp", "advcl", "acl", "acl:relcl", "csubj", "csubj:pass", "parataxis"): return "clausal"
    return "other"
TAGS = pickle.load(open("out/tags_split101.pkl", "rb"))["target_tags"]
T = []
for si, s in enumerate(dev):
    n = len(s["words"]); npj = nonproj([0] + s["heads"], n); tc = [TAGS[si][t] == s["ptag"][t] for t in range(n)]
    for t in range(n):
        gh = s["heads"][t]
        T.append(dict(si=si, t=t, n=n, oov=s["words"][t] not in FV, np=(t + 1) in npj, copy=si in copy_s, nd=si in nd_s,
                      tag=tc[t], htag=(gh == 0 or tc[gh - 1]), cls=cls(si, t)))
def right(pr, x): H, R = pr[x["si"]]; s = dev[x["si"]]; return H[x["t"]] == s["heads"][x["t"]] and R[x["t"]] == s["rels"][x["t"]]
def hright(pr, x): return pr[x["si"]][0][x["t"]] == dev[x["si"]]["heads"][x["t"]]
FR = [right(F, x) for x in T]; FH = [hright(F, x) for x in T]; NE = FR.count(False)
seeds = [n for n in preds if n.startswith("srv:stackfnmz_") and n[14:].isdigit()]
DIV = sorted(set([FN] + seeds + [n for n in preds if any(n.endswith(x) for x in ("graph2_11", ":graph_11", ":hyb_11", ":beam_11", ":static_11", "srv:dyn_11", "srv:dynnm_11"))]))
P("DIV", len(DIV), [n for n in DIV if n not in seeds])
def cnt_right(pool): return [sum(1 for n in pool if right(preds[n], x)) for x in T]
cD = cnt_right(DIV); cA = cnt_right(list(preds))
hd = [not FR[i] and cD[i] == 0 for i in range(NDEV)]; ha = [not FR[i] and cA[i] == 0 for i in range(NDEV)]
P("HARD DIV", sum(hd), r4(sum(hd) / NDEV), "tok_oracle_DIV", r4(sum(1 for i in range(NDEV) if FR[i] or cD[i]) / NDEV), "| HARD ALL", sum(ha))
sagree = []
for x in T: sagree.append(len(set((preds[n][x["si"]][0][x["t"]], preds[n][x["si"]][1][x["t"]]) for n in seeds)) == 1)

# exclusive buckets
def bucket(i):
    x = T[i]
    if x["np"]: return "1 structural: gold arc non-projective"
    if x["copy"]: return "2 exact-copy sentence (annotation inconsistency)"
    if x["oov"]: return "3 OOV token"
    if FH[i]: return "4 label-only (head right)"
    if x["cls"] == "PP": return "5 PP attachment (head)"
    if x["cls"] == "coord": return "6 coordination (head)"
    if x["cls"] == "punct": return "7 punctuation (head)"
    if x["cls"] in ("clausal", "root"): return "8 clausal/root (head)"
    return "9 other head errors"
B = collections.defaultdict(list)
for i in range(NDEV):
    if not FR[i]: B[bucket(i)].append(i)
for b in sorted(B):
    G = B[b]
    P("BUCKET", b, "| errors", len(G), "pts", round(100 * len(G) / NDEV, 2), "hardDIV", r4(sum(hd[i] for i in G) / len(G)), "hardALL", r4(sum(ha[i] for i in G) / len(G)),
      "seeds_agree", r4(sum(sagree[i] for i in G) / len(G)), "tag_or_htag_wrong", r4(sum(1 for i in G if not (T[i]["tag"] and T[i]["htag"])) / len(G)))
P("TOTAL errors", NE, "pts", round(100 * NE / NDEV, 2))

# FINAL implied proxy-tag accuracy (deprel + head direction)
def dirc(h, t): return "R" if h == 0 else ("<" if h > t + 1 else ">")
imp = sum(1 for x in T if F[x["si"]][1][x["t"]] == dev[x["si"]]["rels"][x["t"]] and dirc(F[x["si"]][0][x["t"]], x["t"]) == dirc(dev[x["si"]]["heads"][x["t"]], x["t"]))
P("FINAL implied_tag_acc", r4(imp / NDEV), "tagger_acc", r4(sum(x["tag"] for x in T) / NDEV))
for tf in ("out/tags_t_split101.pkl", "ana/lap/tags9_split101.pkl", "out/tags_split101.pkl"):
    if not os.path.exists(tf): P("TAGS missing", tf); continue
    tt = pickle.load(open(tf, "rb"))["target_tags"]
    P("TAGS", tf, "dev_acc", r4(sum(a == b for s, ts in zip(dev, tt) for a, b in zip(ts, s["ptag"])) / NDEV))
# sentence-level
ex = sum(1 for (H, R), s in zip(F, dev) if H == s["heads"] and R == s["rels"]); exu = sum(1 for (H, R), s in zip(F, dev) if H == s["heads"])
pos = 0; per = []
for s in dev:
    n = len(s["words"]); per.append(sum(1 for t in range(n) if not FR[pos + t])); pos += n
P("SENT exact_LAS", ex, "exact_UAS", exu, "of", len(dev), "| errors_in_sents_with>=5err", r4(sum(e for e in per if e >= 5) / NE), "sents_with_err", sum(1 for e in per if e), "mean_err_per_bad_sent", r4(NE / max(1, sum(1 for e in per if e))))
nc = [i for i in range(NDEV) if not T[i]["copy"]]; ncn = [i for i in nc if not T[i]["nd"]]
P("FINAL LAS noncopy", r4(sum(FR[i] for i in nc) / len(nc)), len(nc), "| noncopy&non-neardup", r4(sum(FR[i] for i in ncn) / len(ncn)), len(ncn),
  "| neardup sents LAS", r4(sum(FR[i] for i in range(NDEV) if T[i]["nd"]) / max(1, sum(1 for x in T if x["nd"]))))

# learning-curve control: fold vs dev difficulty at equal training size
folds = [fit[i::5] for i in range(5)]
def lexstats(train_s, eval_s):
    V = set(w for s in train_s for w in s["words"]); C = collections.defaultdict(collections.Counter)
    for s in train_s:
        for t in range(len(s["words"])): C[s["words"][t]][lab(s, t)] += 1
    M = {w: c.most_common(1)[0][0] for w, c in C.items()}; S = set(tuple(s["words"]) for s in train_s)
    nt = sum(len(s["words"]) for s in eval_s)
    oov = sum(1 for s in eval_s for w in s["words"] if w not in V) / nt
    acc = sum(1 for s in eval_s for t in range(len(s["words"])) if M.get(s["words"][t]) == lab(s, t)) / nt
    cp = sum(len(s["words"]) for s in eval_s if tuple(s["words"]) in S) / nt
    return r4(oov), r4(acc), r4(cp), r4(nt / len(eval_s))
for k in range(5): P("LC fold", k, "[oov,lookup_acc,copytok_share,meanlen]", lexstats([s for j in range(5) if j != k for s in folds[j]], folds[k]))
rng = random.Random(11)
for rep in range(3): P("LC dev 80%fit", lexstats(rng.sample(fit, int(0.8 * len(fit))), dev))
P("LC dev 100%fit", lexstats(fit, dev))
# test-side vs dev-side
trset = set(tuple(s["words"]) for s in train); TV = set(w for s in train for w in s["words"])
ntt = sum(len(s["words"]) for s in test)
P("TEST sents", len(test), "tokens", ntt, "meanlen", r4(ntt / len(test)), "tok_in_len>40", r4(sum(len(s["words"]) for s in test if len(s["words"]) > 40) / ntt),
  "OOV_vs_train", r4(sum(1 for s in test for w in s["words"] if w not in TV) / ntt),
  "copy_sents", sum(1 for s in test if tuple(s["words"]) in trset), "copy_tok_share", r4(sum(len(s["words"]) for s in test if tuple(s["words"]) in trset) / ntt))
trmk = set()
for s in train:
    if len(s["words"]) >= 4: trmk.update(mkeys(s["words"]))
tnd = [s for s in test if tuple(s["words"]) not in trset and len(s["words"]) >= 4 and any(k in trmk for k in mkeys(s["words"]))]
P("TEST neardup1_sents", len(tnd), "tok_share", r4(sum(len(s["words"]) for s in tnd) / ntt))
P("DEV meanlen", r4(NDEV / len(dev)), "tok_in_len>40", r4(sum(len(s["words"]) for s in dev if len(s["words"]) > 40) / NDEV), "copy_tok_share", r4(sum(1 for x in T if x["copy"]) / NDEV))
P("DONE", round(time.time() - t0, 1))
