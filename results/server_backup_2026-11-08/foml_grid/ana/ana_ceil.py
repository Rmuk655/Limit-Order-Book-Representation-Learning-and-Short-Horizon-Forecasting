"""Ceiling decomposition analysis (read-only). Run from ~/foml_grid: DATA_DIR=$PWD/data python3 ana/ana_ceil.py"""
import sys, os, pickle, collections, math, glob, random, time, hashlib
from itertools import combinations, islice
sys.path.insert(0, os.getcwd())
from common import setup, split_data, score

t0 = time.time()
def P(*a): print(*a, flush=True)
def r4(x): return round(x, 4)

train, test, ae, ptags = setup()
fit, dev = split_data(train, "split101")
NDEV = sum(len(s["words"]) for s in dev)
P("SETUP train", len(train), "fit", len(fit), "dev", len(dev), "devtok", NDEV)

def lab(s, t):
    h = s["heads"][t]
    return ("R" if h == 0 else h - (t + 1), s["rels"][t])

def lenbin(n): return "1-3" if n <= 3 else "4-6" if n <= 6 else "7-10" if n <= 10 else "11-20" if n <= 20 else "21+"

# ---------------- A. duplicates inside train ----------------
grp = collections.defaultdict(list)
for i, s in enumerate(train): grp[tuple(s["words"])].append(i)
dg = [g for g in grp.values() if len(g) > 1]
P("A dupgroups", len(dg), "sents_in_groups", sum(map(len, dg)), "extra_copies", sum(len(g) - 1 for g in dg),
  "tokens_in_groups", sum(len(train[g[0]]["words"]) * len(g) for g in dg),
  "mean_len_dup", r4(sum(len(train[g[0]]["words"]) for g in dg) / len(dg)),
  "mean_len_train", r4(sum(len(s["words"]) for s in train) / len(train)))
st = collections.defaultdict(lambda: [0, 0., 0., 0., 0, 0, 0, 0])
for g in dg:
    S = [train[i] for i in g]; n = len(S[0]["words"]); b = lenbin(n)
    st[b][6] += 1; st[b][7] += all(s["heads"] == S[0]["heads"] and s["rels"] == S[0]["rels"] for s in S)
    m = len(S); pairs = m * (m - 1) // 2
    for t in range(n):
        labs = [(s["heads"][t], s["rels"][t]) for s in S]
        c = collections.Counter(labs); ch = collections.Counter(l[0] for l in labs); cr = collections.Counter(l[1] for l in labs)
        st[b][0] += 1
        st[b][1] += sum(v * (v - 1) // 2 for v in c.values()) / pairs
        st[b][2] += sum(v * (v - 1) // 2 for v in ch.values()) / pairs
        st[b][3] += sum(v * (v - 1) // 2 for v in cr.values()) / pairs
        st[b][4] += m; st[b][5] += c.most_common(1)[0][1]
tot = [0, 0., 0., 0., 0, 0, 0, 0]
for b in ["1-3", "4-6", "7-10", "11-20", "21+", "ALL"]:
    v = tot if b == "ALL" else st[b]
    if b != "ALL":
        for j in range(8): tot[j] += v[j]
    if v[0] == 0: continue
    P("A dup", b, "groups", v[6], "group_tokens", v[0], "pair_LASagree", r4(v[1] / v[0]), "pair_headagree", r4(v[2] / v[0]),
      "pair_relagree", r4(v[3] / v[0]), "maj_share", r4(v[5] / v[4]), "groups_all_identical", r4(v[7] / v[6]))

fitmap = collections.defaultdict(list)
for s in fit: fitmap[tuple(s["words"])].append(s)
copy_tok = set(); tok = agr = 0
for si, s in enumerate(dev):
    cs = fitmap.get(tuple(s["words"]))
    if not cs: continue
    for t in range(len(s["words"])):
        c = collections.Counter((x["heads"][t], x["rels"][t]) for x in cs).most_common(1)[0][0]
        tok += 1; agr += c == (s["heads"][t], s["rels"][t]); copy_tok.add((si, t))
P("A dev_exact_copy_in_fit sents", len({k[0] for k in copy_tok}), "tokens", tok, "copyLAS", r4(agr / max(tok, 1)))

uniq = {}
for i, s in enumerate(train): uniq.setdefault(tuple(s["words"]), i)
U = sorted(uniq.values())
mk = collections.defaultdict(list)
for i in U:
    w = train[i]["words"]; n = len(w)
    if n < 5: continue
    for p in range(n): mk[(n, p, hash(tuple(w[:p])), hash(tuple(w[p + 1:])))].append(i)
nd = collections.Counter(); sents = set()
for key, g in mk.items():
    if len(g) < 2: continue
    p = key[1]
    for a, b in islice(combinations(g, 2), 50):
        A, B = train[a], train[b]; nd["pairs"] += 1; sents.update((a, b))
        L = len(A["words"]); bb = "5-10" if L <= 10 else "11-20" if L <= 20 else "21+"
        for t in range(L):
            ag = A["heads"][t] == B["heads"][t] and A["rels"][t] == B["rels"][t]
            if t == p: nd["tp"] += 1; nd["ap"] += ag
            else: nd["to"] += 1; nd["ao"] += ag; nd["to" + bb] += 1; nd["ao" + bb] += ag
            nd["ah"] += A["heads"][t] == B["heads"][t]
P("A neardup(n>=5,1 token differs) pairs", nd["pairs"], "sents", len(sents), "agree_other_tokens", r4(nd["ao"] / nd["to"]),
  "agree_changed_token", r4(nd["ap"] / nd["tp"]), "head_agree_all", r4(nd["ah"] / (nd["to"] + nd["tp"])),
  "by_len", {bb: (nd["to" + bb], r4(nd["ao" + bb] / max(nd["to" + bb], 1))) for bb in ("5-10", "11-20", "21+")})

# ---------------- B. local-context ceilings ----------------
D = [train[i] for i in U]
def ctx(s, t, k):
    w = ["<s2>", "<s1>"] + s["words"] + ["</s1>", "</s2>"]; j = t + 2
    return tuple(w[j - k:j + k + 1])
for k in (0, 1, 2, 3):
    for lname, lf in (("full", lab), ("rel", lambda s, t: s["rels"][t]), ("head", lambda s, t: lab(s, t)[0])):
        if k == 3 and lname != "full": continue
        C = collections.defaultdict(collections.Counter)
        for s in D:
            for t in range(len(s["words"])): C[ctx(s, t, k)][lf(s, t)] += 1
        ntok = sum(sum(c.values()) for c in C.values()); out = []
        for thr in (2, 5, 20):
            tk = mj = 0; ent = 0.
            for c in C.values():
                n = sum(c.values())
                if n < thr: continue
                tk += n; mj += max(c.values()); ent += n * -sum(v / n * math.log2(v / n) for v in c.values())
            out.append((thr, r4(tk / ntok), r4(mj / max(tk, 1)), r4(ent / max(tk, 1))))
        P("B insample window", 2 * k + 1, lname, "[thr,coverage,maj_share,entropy_bits]", out)
FV = set(w for s in fit for w in s["words"])
tabs = {}
for k in (0, 1, 2):
    C = collections.defaultdict(collections.Counter)
    for s in fit:
        for t in range(len(s["words"])): C[ctx(s, t, k)][lab(s, t)] += 1
    tabs[k] = {key: c.most_common(1)[0][0] for key, c in C.items()}
    cov = acc = 0
    for s in dev:
        for t in range(len(s["words"])):
            key = ctx(s, t, k)
            if key in tabs[k]: cov += 1; acc += tabs[k][key] == lab(s, t)
    P("B lookup fit->dev window", 2 * k + 1, "coverage", r4(cov / NDEV), "acc_on_covered", r4(acc / max(cov, 1)))
iv = acc = 0
for s in dev:
    for t in range(len(s["words"])):
        if s["words"][t] not in FV: continue
        iv += 1
        for k in (2, 1, 0):
            key = ctx(s, t, k)
            if key in tabs[k]: acc += tabs[k][key] == lab(s, t); break
P("B backoff 5g>3g>word on IV tokens", iv, "acc", r4(acc / iv))

# ---------------- C. prediction pool ----------------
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
    try: x = pickle.load(open(f, "rb"))
    except Exception as e: P("C loadfail", name, repr(e)[:80]); continue
    y = norm(x, dev)
    if y is None:
        P("C badformat", name, type(x).__name__, len(x) if hasattr(x, "__len__") else "", (type(x[0]).__name__, len(x[0]) if hasattr(x[0], "__len__") else "", type(x[0][0]).__name__ if hasattr(x[0], "__len__") and len(x[0]) else "") if isinstance(x, (list, tuple)) and len(x) else "")
        continue
    h = hashlib.md5(repr(y).encode()).hexdigest()
    if h in seen: P("C duplicate", name, "=", seen[h]); continue
    seen[h] = name; preds[name] = y; sc[name] = score(dev, y)
for name in sorted(sc, key=lambda n: -sc[n][1]): P("C score", name, r4(sc[name][0]), r4(sc[name][1]))
FN = "srv:nn_zc_0" if "srv:nn_zc_0" in preds else max(sc, key=lambda n: sc[n][1])
F = preds[FN]; P("C FINAL", FN, sc[FN])

# per-token helpers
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
    if r.startswith("obl") or r.startswith("nmod"): return "obl/nmod-bare"
    if r in ("ccomp", "xcomp", "advcl", "acl", "acl:relcl", "csubj", "csubj:pass", "parataxis"): return "clausal"
    if r in ("nsubj", "nsubj:pass", "obj", "iobj", "expl"): return "core-arg"
    if r in ("det", "det:predet", "case", "mark", "aux", "aux:pass", "cop"): return "function"
    if r in ("amod", "advmod", "nummod", "appos"): return "modifier"
    if r in ("flat", "flat:foreign", "fixed", "compound", "compound:prt", "goeswith"): return "mwe/compound"
    if r in ("dep", "reparandum", "orphan", "list", "vocative", "dislocated", "discourse"): return "odd"
    return "other"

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
def lifted(heads):
    par = [0] + list(heads); n = len(heads); L = set()
    for _ in range(4 * n):
        npj = nonproj(par, n)
        if not npj: break
        d = min(npj, key=lambda d: abs(par[d] - d)); par[d] = par[par[d]]; L.add(d)
    return L

TAGS = pickle.load(open("out/tags_split101.pkl", "rb"))["target_tags"]
assert len(TAGS) == len(dev) and all(len(a) == len(s["words"]) for a, s in zip(TAGS, dev)), "tag misalign"
LV = set(w.lower() for s in fit for w in s["words"])
tokinfo = []
for si, s in enumerate(dev):
    n = len(s["words"]); par = [0] + s["heads"]; npj = nonproj(par, n); lf = lifted(s["heads"])
    tg = TAGS[si]; tc = [tg[t] == s["ptag"][t] for t in range(n)]
    for t in range(n):
        gh = s["heads"][t]
        tokinfo.append(dict(si=si, t=t, n=n, oov=s["words"][t] not in FV, oovl=s["words"][t].lower() not in LV,
                            np=(t + 1) in npj, lift=(t + 1) in lf, tag=tc[t], htag=(gh == 0 or tc[gh - 1]),
                            dist=abs(gh - (t + 1)) if gh else 0, cls=cls(si, t), rel=s["rels"][t], copy=(si, t) in copy_tok))
def right(pr, ti): H, R = pr[ti["si"]]; s = dev[ti["si"]]; return H[ti["t"]] == s["heads"][ti["t"]] and R[ti["t"]] == s["rels"][ti["t"]]
def hright(pr, ti): return pr[ti["si"]][0][ti["t"]] == dev[ti["si"]]["heads"][ti["t"]]
FR = [right(F, ti) for ti in tokinfo]; FH = [hright(F, ti) for ti in tokinfo]
NE = FR.count(False)
P("D FINAL errors", NE, "of", NDEV, "label_only_errors", sum(1 for a, b in zip(FR, FH) if b and not a), "head_errors", FH.count(False))
def grp_stat(name, pred):
    idx = [i for i, ti in enumerate(tokinfo) if pred(ti)]
    if not idx: P("D", name, "none"); return
    e = sum(1 for i in idx if not FR[i])
    P("D", name, "tokens", len(idx), "share", r4(len(idx) / NDEV), "FINAL_LAS", r4(1 - e / len(idx)), "UAS", r4(sum(FH[i] for i in idx) / len(idx)),
      "errors", e, "share_of_errors", r4(e / NE))
grp_stat("OOV(exact)", lambda ti: ti["oov"]); grp_stat("IV(exact)", lambda ti: not ti["oov"]); grp_stat("OOV(lower)", lambda ti: ti["oovl"])
grp_stat("tag_correct", lambda ti: ti["tag"]); grp_stat("tag_wrong", lambda ti: not ti["tag"])
grp_stat("tag&headtag_correct", lambda ti: ti["tag"] and ti["htag"]); grp_stat("tag_or_headtag_wrong", lambda ti: not (ti["tag"] and ti["htag"]))
grp_stat("IV&tag&headtag_correct", lambda ti: (not ti["oov"]) and ti["tag"] and ti["htag"])
grp_stat("nonproj_arc", lambda ti: ti["np"]); grp_stat("lifted(projectivization)", lambda ti: ti["lift"])
for lo, hi in ((1, 10), (11, 20), (21, 30), (31, 40), (41, 60), (61, 999)): grp_stat("sentlen%d-%d" % (lo, hi), lambda ti, lo=lo, hi=hi: lo <= ti["n"] <= hi)
grp_stat("dist>7", lambda ti: ti["dist"] > 7)
fitrel = collections.Counter(r for s in fit for r in s["rels"])
grp_stat("rare_rel(fit<200)", lambda ti: fitrel[ti["rel"]] < 200)
grp_stat("exact_copy_sents", lambda ti: ti["copy"])
P("D gold_nonproj_sents", len({ti["si"] for ti in tokinfo if ti["np"]}),
  "FINAL_nonproj_arcs", sum(len(nonproj([0] + H, len(H))) for H, R in F))
P("D gold_root_count!=1", sum(1 for s in dev if s["heads"].count(0) != 1), "FINAL_root!=1", sum(1 for H, R in F if H.count(0) != 1))
tagacc = sum(ti["tag"] for ti in tokinfo) / NDEV; P("D tag_acc_dev", r4(tagacc))
for c in sorted(set(ti["cls"] for ti in tokinfo)): grp_stat("class_" + c, lambda ti, c=c: ti["cls"] == c)

# ---------------- E. hard core vs fixable ----------------
seeds = [n for n in preds if n.startswith("srv:stackfnmz_") and n[14:].isdigit()]
def pools():
    ALL = list(preds)
    DIV = [FN] + seeds + [n for n in preds if any(n.endswith(x) for x in ("graph2_11", ":graph_11", ":hyb_11", ":beam_11", ":static_11", "srv:dyn_11", "srv:dynnm_11"))]
    STRONG = [n for n in preds if sc[n][1] >= 0.79]
    return [("ALL", ALL), ("DIV", sorted(set(DIV))), ("STRONG>=.79", STRONG), ("SEEDS12", seeds), ("FINAL+graph2", [FN] + [n for n in preds if n.endswith("graph2_11")])]
for pname, pool in pools():
    R_ = [[right(preds[n], ti) for ti in tokinfo] for n in pool]
    H_ = [[hright(preds[n], ti) for ti in tokinfo] for n in pool]
    cnt = [sum(R_[j][i] for j in range(len(pool))) for i in range(NDEV)]
    hany = [any(H_[j][i] for j in range(len(pool))) for i in range(NDEV)]
    hard = [i for i in range(NDEV) if not FR[i] and cnt[i] == 0]
    fixable = [i for i in range(NDEV) if not FR[i] and cnt[i] > 0]
    half = [i for i in range(NDEV) if not FR[i] and cnt[i] * 2 >= len(pool)]
    sent_or = 0; pos = 0
    for si, s in enumerate(dev):
        n = len(s["words"]); best = max(sum(R_[j][pos + t] for t in range(n)) for j in range(len(pool))); sent_or += max(best, sum(FR[pos + t] for t in range(n))); pos += n
    P("E pool", pname, "size", len(pool), "tok_oracle_LAS", r4(sum(1 for i in range(NDEV) if FR[i] or cnt[i] > 0) / NDEV),
      "tok_oracle_UAS", r4(sum(1 for i in range(NDEV) if FH[i] or hany[i]) / NDEV), "sent_oracle_LAS", r4(sent_or / NDEV),
      "hard", len(hard), r4(len(hard) / NDEV), "fixable", len(fixable), r4(len(fixable) / NDEV), "fixable_by_>=half", len(half),
      "hard_no_head_anywhere", sum(1 for i in hard if not hany[i]))
    if pname in ("DIV", "ALL"):
        for gname, G in (("hard", hard), ("fixable", fixable)):
            cc = collections.Counter(tokinfo[i]["cls"] for i in G); ca = collections.Counter(tokinfo[i]["cls"] for i in range(NDEV) if not FR[i])
            P("E", pname, gname, "by_class(count,share_of_FINAL_errors_in_class)", sorted(((c, v, r4(v / ca[c])) for c, v in cc.items()), key=lambda z: -z[1]))
            P("E", pname, gname, "top_rels", collections.Counter(tokinfo[i]["rel"] for i in G).most_common(14))
            P("E", pname, gname, "attrs", "headwrong", sum(1 for i in G if not FH[i]), "oov", sum(tokinfo[i]["oov"] for i in G),
              "tagwrong", sum(1 for i in G if not tokinfo[i]["tag"]), "tag_or_headtag_wrong", sum(1 for i in G if not (tokinfo[i]["tag"] and tokinfo[i]["htag"])),
              "nonproj", sum(tokinfo[i]["np"] for i in G), "dist>7", sum(1 for i in G if tokinfo[i]["dist"] > 7), "sentlen>40", sum(1 for i in G if tokinfo[i]["n"] > 40))
# seed agreement split
if seeds:
    agree = []
    for ti in tokinfo:
        outs = set((preds[n][ti["si"]][0][ti["t"]], preds[n][ti["si"]][1][ti["t"]]) for n in seeds); agree.append(len(outs) == 1)
    a = [i for i in range(NDEV) if agree[i]]; d = [i for i in range(NDEV) if not agree[i]]
    P("E seeds_all_agree tokens", len(a), r4(len(a) / NDEV), "FINAL_LAS_there", r4(sum(FR[i] for i in a) / len(a)), "errors_there", sum(1 for i in a if not FR[i]),
      "| disagree tokens", len(d), "FINAL_LAS_there", r4(sum(FR[i] for i in d) / max(len(d), 1)), "errors_there", sum(1 for i in d if not FR[i]))
g2 = [n for n in preds if n.endswith("graph2_11")]
if g2:
    G2 = [right(preds[g2[0]], ti) for ti in tokinfo]
    P("E FINAL_vs_graph2 both_right", sum(1 for a, b in zip(FR, G2) if a and b), "FINAL_only", sum(1 for a, b in zip(FR, G2) if a and not b),
      "graph2_only", sum(1 for a, b in zip(FR, G2) if b and not a), "both_wrong", sum(1 for a, b in zip(FR, G2) if not a and not b))

# ---------------- F. learning-curve proxies ----------------
folds = [fit[i::5] for i in range(5)]
for pre, devname in (("s1", "dyn_11"), ("s1nm", "dynnm_11"), ("s1z", "dynz_11"), ("s1zt", "dynzt_11")):
    vals = []
    for k in range(5):
        f = "out/%s_split101_fold%d.pkl" % (pre, k)
        if not os.path.exists(f): continue
        y = norm(pickle.load(open(f, "rb")), folds[k])
        if y is None:
            x = pickle.load(open(f, "rb")); P("F badformat", f, type(x).__name__, len(x), type(x[0]).__name__, len(x[0]) if hasattr(x[0], "__len__") else ""); continue
        vals.append(score(folds[k], y))
    if vals:
        P("F", pre, "folds(80%fit)", [(r4(u), r4(l)) for u, l in vals], "meanLAS", r4(sum(l for u, l in vals) / len(vals)),
          "| dev(100%fit)", devname, [(r4(sc[n][0]), r4(sc[n][1])) for n in sc if n.endswith(":" + devname)])
rng = random.Random(7)
for frac in (0.125, 0.25, 0.5, 1.0):
    res = []
    for rep in range(3 if frac < 1 else 1):
        sub = fit if frac == 1 else rng.sample(fit, int(frac * len(fit)))
        V = set(w for s in sub for w in s["words"])
        C = collections.defaultdict(collections.Counter)
        for s in sub:
            for t in range(len(s["words"])): C[s["words"][t]][lab(s, t)] += 1
        oov = sum(1 for s in dev for w in s["words"] if w not in V) / NDEV
        acc = sum(1 for s in dev for t in range(len(s["words"])) if s["words"][t] in C and C[s["words"][t]].most_common(1)[0][0] == lab(s, t)) / NDEV
        res.append((oov, acc))
    P("F datafrac", frac, "sents", int(frac * len(fit)), "dev_OOV", r4(sum(r[0] for r in res) / len(res)), "word_lookup_acc_all_tokens", r4(sum(r[1] for r in res) / len(res)))
P("DONE", round(time.time() - t0, 1), "s")
