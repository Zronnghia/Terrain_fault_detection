#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
import terrain_models as TM


def effect_sizes(X, M):
    role = np.array([m["role"] for m in M])
    fault = np.array([m["fault"] for m in M])
    ter = np.array([m["terrain"] for m in M])
    te = role == "test"
    out = {}
    for f in sorted(set(fault[te]) - {"none"}):
        acc, wsum = np.zeros(X.shape[1]), 0
        for t in sorted(set(ter[te])):
            a = X[te & (fault == f) & (ter == t)]
            b = X[te & (fault == "none") & (ter == t)]
            if len(a) < 5 or len(b) < 5:
                continue
            sp = np.sqrt(0.5 * (a.var(0) + b.var(0))) + 1e-12
            acc += len(a) * (a.mean(0) - b.mean(0)) / sp
            wsum += len(a)
        out[f] = dict(zip(F.NAMES, (acc / max(wsum, 1)).tolist()))
    return out


def run(X, M, n_folds=5, seed=0, log=print, drop=()):
    role = np.array([m["role"] for m in M])
    fault = np.array([m["fault"] for m in M])
    ses = np.array([m["session"] for m in M])
    te = role == "test"
    keep = [j for j, n in enumerate(F.NAMES) if n not in drop]
    Xt, yt, st = X[te][:, keep], fault[te], ses[te]
    G = TM.session_folds(st, yt, n_folds, seed=seed)
    classes = sorted(set(yt))
    P = np.zeros((len(yt), len(classes)))
    imp = np.zeros(len(keep))
    for g in sorted(set(G)):
        m = G == g
        rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=2)
        rf.fit(Xt[~m], yt[~m])
        P[np.ix_(m, [classes.index(c) for c in rf.classes_])] = rf.predict_proba(Xt[m])
        imp += rf.feature_importances_
    pred = np.array(classes)[P.argmax(1)]
    k_none = classes.index("none")
    y_bin = yt != "none"
    s_fault = 1 - P[:, k_none]
    per = {}
    for f in classes:
        if f == "none":
            continue
        mm = (yt == f) | (yt == "none")
        per[f] = dict(auroc_vs_healthy=float(roc_auc_score(yt[mm] == f, s_fault[mm])),
                      recall_window=float(np.mean(pred[yt == f] == f)))
    rep = dict(note="trần tham chiếu CÓ GIÁM SÁT trên tập test, chia nếp theo phiên; không triển khai được (dùng nhãn lỗi để học)",
               n_folds=n_folds, classes=classes, macro_f1=float(f1_score(yt, pred, average="macro")),
               acc=float(np.mean(pred == yt)), auroc_fault_vs_healthy=float(roc_auc_score(y_bin, s_fault)),
               per_fault=per, confusion=confusion_matrix(yt, pred, labels=classes).tolist(),
               importance=dict(zip([F.NAMES[j] for j in keep], (imp / imp.sum()).tolist())), dropped=list(drop))
    if not drop:
        rep["effect_size"] = effect_sizes(X, M)
        rep["without_vbus"] = run(X, M, n_folds, seed, log=lambda *a: None, drop=("vbus",))
    if drop:
        return rep
    log(f"\n=== TRẦN CÓ GIÁM SÁT (RF, {n_folds} nếp theo phiên trên test; KHÔNG triển khai được) ===")
    log(f"macro-F1 5 lớp = {rep['macro_f1']:.3f}, acc = {rep['acc']:.3f}, AUROC lỗi-vs-khoẻ = {rep['auroc_fault_vs_healthy']:.3f}")
    log("  " + "  ".join(f"{f}: AUROC {d['auroc_vs_healthy']:.3f} / recall {d['recall_window']:.2f}" for f, d in per.items()))
    w = rep["without_vbus"]
    log(f"bỏ vbus (tránh học mức pin): macro-F1 = {w['macro_f1']:.3f}, AUROC lỗi-vs-khoẻ = {w['auroc_fault_vs_healthy']:.3f}; "
        + "  ".join(f"{f} {d['auroc_vs_healthy']:.3f}" for f, d in w["per_fault"].items()))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="fault_ceiling.json")
    a = ap.parse_args()
    X, M = F.load_dataset(a.dataset)
    rep = run(X, M, a.folds)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nđã ghi {a.out}")


if __name__ == "__main__":
    main()
