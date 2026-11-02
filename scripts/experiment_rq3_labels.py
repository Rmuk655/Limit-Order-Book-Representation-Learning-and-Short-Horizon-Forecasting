#!/usr/bin/env python3
"""DeepLOB RQ3: 10-row target composition q={0,5,10} x threshold={0,1} ticks.

Reference row e has mid-price m[e]. Its 10-row target interval is
q=10: e-9..e; q=5: e-4..e+5; q=0: e+1..e+10.
The target is sign(mean(mid over interval) - m[e]); moves within the threshold
band are flat. DeepLOB always receives the past 100 LOB rows ending at e.
This deliberately changes target temporal composition, not model information.
q=0 is future-only, q=5 is mixed, q=10 is historical-only (a diagnostic,
not a causal forecast target). Targets are custom mid-price labels, not the
released FI-2010 label columns.

Split: FI-2010 days 1-7 train, day 8 validation, days 9-10 test. Normalization
is feature-wise and fitted on training-day LOB rows only. Windows/targets never
cross a stock-day segment. Best checkpoint is selected by validation macro-F1.
"""
from __future__ import annotations
import argparse, copy, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from lobrl.models import DeepLOB


class Windows(Dataset):
    def __init__(self, x, refs, labels, history):
        self.x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        self.refs = np.asarray(refs, dtype=np.int64)
        self.y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
        self.history = history
    def __len__(self): return len(self.refs)
    def __getitem__(self, i):
        e = int(self.refs[i])
        return self.x[e-self.history+1:e+1].unsqueeze(0), self.y[i]


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def labels_for(mid, segment, q, threshold, history=100, k=10):
    """Labels at reference e; intervals are [e-q+1, e+k-q], inclusive."""
    if q not in (0, 5, 10): raise ValueError("q must be 0, 5 or 10")
    n = len(mid)
    change = np.r_[True, segment[1:] != segment[:-1]]
    starts = np.flatnonzero(change)
    prefix = np.r_[0.0, np.cumsum(mid, dtype=np.float64)]
    all_refs, all_y = [], []
    for j, lo in enumerate(starts):
        hi = starts[j+1] if j+1 < len(starts) else n
        # Past-only model history must fit; q label interval stays in this segment.
        refs = np.arange(lo + history - 1, hi - (k-q), dtype=np.int64)
        if not len(refs): continue
        a = refs - q + 1
        b = refs + k - q
        means = (prefix[b+1] - prefix[a]) / k
        delta = means - mid[refs]
        y = np.ones(len(refs), dtype=np.int64)  # 1 = flat
        y[delta > threshold] = 0                # 0 = up
        y[delta < -threshold] = 2               # 2 = down
        all_refs.append(refs); all_y.append(y)
    if not all_refs: raise ValueError(f"No eligible references for q={q}")
    return np.concatenate(all_refs), np.concatenate(all_y)


def dist(y, prefix):
    c = np.bincount(np.asarray(y, dtype=np.int64), minlength=3); n = max(int(c.sum()), 1)
    return {f"{prefix}_n": int(c.sum()), f"{prefix}_down_pct": 100*c[2]/n,
            f"{prefix}_flat_pct": 100*c[1]/n, f"{prefix}_up_pct": 100*c[0]/n}


def score(y, p):
    return {"accuracy": float(accuracy_score(y,p)),
            "macro_precision": float(precision_score(y,p,labels=[0,1,2],average="macro",zero_division=0)),
            "macro_recall": float(recall_score(y,p,labels=[0,1,2],average="macro",zero_division=0)),
            "macro_f1": float(f1_score(y,p,labels=[0,1,2],average="macro",zero_division=0)),
            "mcc": float(matthews_corrcoef(y,p))}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]
    for x,y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu().numpy()); ys.append(y.numpy())
    yt=np.concatenate(ys); yp=np.concatenate(ps)
    return score(yt,yp), yt, yp


def choose_train_rows(refs, y, limit, seed):
    if limit <= 0 or len(refs) <= limit: return np.arange(len(refs))
    classes=np.unique(y)
    if limit < len(classes): raise ValueError("max-train-samples must be >= number of target classes")
    rng=np.random.default_rng(seed); alloc={c:max(1,int(limit*np.sum(y==c)/len(y))) for c in classes}
    while sum(alloc.values()) > limit:
        c=max(alloc,key=alloc.get)
        if alloc[c] <= 1: break
        alloc[c] -= 1
    while sum(alloc.values()) < limit:
        cs=[c for c in classes if alloc[c] < np.sum(y==c)]
        if not cs: break
        c=max(cs,key=lambda z: np.sum(y==z)-alloc[z]); alloc[c]+=1
    keep=[]
    for c in classes:
        ix=np.flatnonzero(y==c); keep.extend(rng.choice(ix, size=min(alloc[c],len(ix)),replace=False))
    return np.sort(np.asarray(keep,dtype=np.int64))


def load_parts(path):
    z=np.load(path)
    raw=np.asarray(z["lob"],dtype=np.float64); stock=z["stock"].astype(int); day=z["day"].astype(int)
    if raw.ndim!=2 or raw.shape[1]!=40: raise ValueError(f"Expected lob (N,40), got {raw.shape}")
    tr=np.isin(day,np.arange(1,8)); mu=raw[tr].mean(0); sd=raw[tr].std(0); sd[sd<1e-8]=1.0
    x=((raw-mu)/sd).astype(np.float32); mid=(raw[:,0]+raw[:,2])/2
    out={}
    for name,days in {"train":range(1,8),"val":(8,),"day9":(9,),"day10":(10,)}.items():
        mask=np.isin(day,list(days)); out[name]=(x[mask],mid[mask],stock[mask]*100+day[mask])
    return out


def run(a):
    seed_all(a.seed); torch.set_num_threads(a.cpu_threads)
    device=torch.device("cuda" if torch.cuda.is_available() and not a.force_cpu else "cpu")
    print(f"device={device}; q={a.q}; threshold={a.threshold_ticks} tick(s); seed={a.seed}",flush=True)
    parts=load_parts(a.data_file); threshold=a.threshold_ticks*a.tick_size
    built={}
    for name,part in parts.items():
        refs,y=labels_for(part[1],part[2],a.q,threshold,a.history)
        built[name]=(refs,y)
    train_refs,train_y=built["train"]
    keep=choose_train_rows(train_refs,train_y,a.max_train_samples,a.seed)
    tr_refs,tr_y=train_refs[keep],train_y[keep]
    loaders={}
    for name in ("val","day9","day10"):
        refs,y=built[name]
        if a.max_eval_samples>0 and len(refs)>a.max_eval_samples:
            ix=np.linspace(0,len(refs)-1,a.max_eval_samples,dtype=np.int64); refs,y=refs[ix],y[ix]
        ds=Windows(parts[name][0],refs,y,a.history)
        loaders[name]=DataLoader(ds,batch_size=a.batch_size*2,shuffle=False,num_workers=0)
    train_ds=Windows(parts["train"][0],tr_refs,tr_y,a.history)
    train_loader=DataLoader(train_ds,batch_size=a.batch_size,shuffle=True,num_workers=0)
    counts=np.bincount(tr_y,minlength=3); weights=len(tr_y)/(3*np.maximum(counts,1))
    model=DeepLOB(levels=a.levels,n_classes=3).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=a.learning_rate)
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device))
    out=a.out_dir/f"q{a.q}_threshold_{a.threshold_ticks}tick"; out.mkdir(parents=True,exist_ok=True)
    ckpt=out/"best_deeplob.pt"; best=-1.; best_epoch=0; best_state=None; stale=0; hist=[]; start=time.time()
    print(f"refs train={len(tr_y):,}/{len(train_y):,}, val={len(built['val'][1]):,}, test={len(built['day9'][1])+len(built['day10'][1]):,}",flush=True)
    for epoch in range(1,a.epochs+1):
        model.train(); loss_sum=0.; n_sum=0
        for x,y in train_loader:
            x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y); loss.backward(); opt.step()
            loss_sum+=loss.item()*len(y); n_sum+=len(y)
        vm,_,_=evaluate(model,loaders["val"],device)
        hist.append({"epoch":epoch,"train_loss":loss_sum/max(n_sum,1),"val_macro_f1":vm["macro_f1"],"val_mcc":vm["mcc"]})
        print(f"epoch {epoch}: loss={hist[-1]['train_loss']:.5f} val_macro_f1={vm['macro_f1']:.4f}",flush=True)
        if vm["macro_f1"]>best+1e-7:
            best=vm["macro_f1"]; best_epoch=epoch; stale=0; best_state=copy.deepcopy(model.state_dict())
            torch.save({"state_dict":best_state,"q":a.q,"threshold_ticks":a.threshold_ticks,"tick_size":a.tick_size,"seed":a.seed,"best_epoch":best_epoch,"best_val_macro_f1":best},ckpt)
        else:
            stale+=1
            if stale>=a.patience: break
    if best_state is None: raise RuntimeError("No best checkpoint was selected")
    model.load_state_dict(best_state)
    ys=[]; ps=[]; day_rows=[]
    for name in ("day9","day10"):
        m,yt,yp=evaluate(model,loaders[name],device); ys.append(yt); ps.append(yp)
        day_rows.append({"split":name,**m,**dist(yt,"true"),**dist(yp,"pred")})
    yt=np.concatenate(ys); yp=np.concatenate(ps); test=score(yt,yp)
    maj=np.full(len(yt),int(np.bincount(tr_y,minlength=3).argmax())); majority=score(yt,maj)
    summary={"q":a.q,"threshold_ticks":a.threshold_ticks,"tick_size_price_units":a.tick_size,
             "best_epoch":best_epoch,"best_val_macro_f1":best,"test_accuracy":test["accuracy"],
             "test_macro_precision":test["macro_precision"],"test_macro_recall":test["macro_recall"],
             "test_macro_f1":test["macro_f1"],"test_mcc":test["mcc"],
             "majority_test_macro_f1":majority["macro_f1"],"majority_test_mcc":majority["mcc"],
             "train_used_n":len(tr_y),"train_available_n":len(train_y),"val_n":len(built["val"][1]),"test_n":len(yt),
             **dist(train_y,"train"),**dist(built["val"][1],"val"),**dist(yt,"test"),**dist(yp,"pred_test"),
             "train_weight_up":float(weights[0]),"train_weight_flat":float(weights[1]),"train_weight_down":float(weights[2]),
             "runtime_seconds":time.time()-start}
    cfg={"split":"days1-7 train; day8 validation; days9-10 test","normalization":"feature-wise z-score, fit on days1-7 only",
         "model":"repository DeepLOB","history":a.history,"levels":a.levels,"k_label_rows":10,"q":a.q,
         "label_window":"[e-q+1, e+10-q] inclusive","target":"sign(mean(mid-price over interval)-mid-price[e])",
         "class_map":{"0":"up","1":"flat","2":"down"},"threshold_ticks":a.threshold_ticks,
         "tick_size_price_units":a.tick_size,"seed":a.seed,"batch_size":a.batch_size,"learning_rate":a.learning_rate,
         "epochs_cap":a.epochs,"patience":a.patience,"checkpoint_selection":"validation macro-F1",
         "train_samples_used":len(tr_y),"train_samples_available":len(train_y),
         "interpretation":"q=0 future-only; q=5 mixed; q=10 past-only diagnostic. Custom mid-price labels, not released FI-2010 labels."}
    (out/"run_config.json").write_text(json.dumps(cfg,indent=2)); pd.DataFrame(hist).to_csv(out/"training_history.csv",index=False)
    pd.DataFrame(day_rows).to_csv(out/"test_metrics_by_day.csv",index=False)
    pd.DataFrame(confusion_matrix(yt,yp,labels=[0,1,2]),index=["true_up","true_flat","true_down"],columns=["pred_up","pred_flat","pred_down"]).to_csv(out/"test_confusion_matrix.csv")
    pd.DataFrame([summary]).to_csv(out/"summary.csv",index=False)
    print(json.dumps(summary,indent=2),flush=True); print(f"saved {out.resolve()}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-file",type=Path,default=Path("data/processed/fi2010.npz")); p.add_argument("--out-dir",type=Path,default=Path("results/rq3_label_shift_jobs"))
    p.add_argument("--q",type=int,choices=(0,5,10),required=True); p.add_argument("--threshold-ticks",type=int,choices=(0,1),required=True)
    p.add_argument("--tick-size",type=float,default=0.01); p.add_argument("--history",type=int,default=100); p.add_argument("--levels",type=int,default=10)
    p.add_argument("--batch-size",type=int,default=128); p.add_argument("--learning-rate",type=float,default=1e-4); p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--patience",type=int,default=5); p.add_argument("--seed",type=int,default=1234); p.add_argument("--max-train-samples",type=int,default=30000)
    p.add_argument("--max-eval-samples",type=int,default=0); p.add_argument("--cpu-threads",type=int,default=2); p.add_argument("--force-cpu",action="store_true")
    run(p.parse_args())

if __name__=="__main__": main()
