#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features as F

SPECS = {
    "T0": ("LR", ("IMU_TIME", "CTX")),
    "T1": ("RF", ("IMU_TIME", "IMU_FREQ", "CTX")),
    "T2": ("RF", ("MOTOR", "CTX")),
    "T3": ("RF", ("IMU_TIME", "IMU_FREQ", "MOTOR", "FUSION", "CTX")),
}
RF_KW = dict(n_estimators=40, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=2)


def make_model(kind):
    if kind == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
    if kind == "RF":
        return RandomForestClassifier(**RF_KW)
    raise ValueError(kind)


def fit_terrain_model(X, y, cols, kind="RF"):
    m = make_model(kind)
    m.fit(X[:, cols], y)
    return m


def mode_of(duty_l, duty_r):
    if duty_l * duty_r < 0:
        return "spin" + ("+" if duty_r > duty_l else "-")
    v = 0.5 * (abs(duty_l) + abs(duty_r))
    lvl = "L" if v < 0.5 else ("M" if v < 0.75 else "H")
    return ("f" if duty_l > 0 else "b") + lvl


def window_modes(X):
    return np.array([mode_of(a, b) for a, b in zip(X[:, F.IDX["duty_l"]], X[:, F.IDX["duty_r"]])])


def loso_predict(X, y, sessions, cols, kind, groups=None, train_ok=None, test_mask=None):
    groups = sessions if groups is None else groups
    test_mask = train_ok.copy() if test_mask is None else test_mask
    classes = np.array(sorted(set(y[train_ok])))
    P = np.full((len(y), len(classes)), np.nan)
    for g in sorted(set(groups[test_mask])):
        te = (groups == g) & test_mask
        tr = train_ok & ~te
        if len(set(y[tr])) < 2:
            continue
        m = fit_terrain_model(X[tr], y[tr], cols, kind)
        pr = m.predict_proba(X[te][:, cols])
        P[np.ix_(te, [list(classes).index(c) for c in m.classes_])] = pr
    return P, classes


def session_folds(sessions, terrains, k, mask=None, seed=0):
    mask = np.ones(len(sessions), bool) if mask is None else mask
    rng = np.random.default_rng(seed)
    by_t = {}
    for s, t in sorted({(s, t) for s, t, m in zip(sessions, terrains, mask) if m}):
        by_t.setdefault(t, []).append(s)
    fold_of = {}
    for t, ss in by_t.items():
        ss = list(rng.permutation(ss))
        for j, s in enumerate(ss):
            fold_of[s] = f"fold{j % k}"
    return np.array([fold_of.get(s, "x_" + s) for s in sessions], dtype=object)


def macro_f1(y, pred):
    return float(f1_score(y, pred, average="macro", labels=sorted(set(y)), zero_division=0))


def boot_ci(y, pred, sessions, n=500, seed=0, other=None):
    rng = np.random.default_rng(seed)
    us = sorted(set(sessions))
    idx = {u: np.nonzero(sessions == u)[0] for u in us}
    v = []
    for _ in range(n):
        pick = rng.choice(len(us), len(us))
        ii = np.concatenate([idx[us[k]] for k in pick])
        a = macro_f1(y[ii], pred[ii])
        v.append(a - macro_f1(y[ii], other[ii]) if other is not None else a)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def session_vote(y, pred, sessions):
    ok = []
    for u in sorted(set(sessions)):
        m = sessions == u
        vals, cnt = np.unique(pred[m], return_counts=True)
        ok.append(vals[np.argmax(cnt)] == y[m][0])
    return float(np.mean(ok))


def evaluate(X, M, spec_names=("T0", "T1", "T2", "T3"), n_perm=0, ablation=False, log=print, seed=0, n_folds=0, label="terrain"):
    y = np.array([m[label] for m in M])
    ses = np.array([m["session"] for m in M])
    fault = np.array([m["fault"] for m in M])
    date = np.array([m["date"] for m in M])
    healthy = fault == "none"
    test_mask = healthy
    G = session_folds(ses, y, n_folds, mask=test_mask, seed=seed) if n_folds else None
    cv_name = f"{n_folds}-fold theo phiên" if n_folds else "leave-one-session-out"
    if len(set(y[healthy])) < 2:
        sys.exit("cần >= 2 địa hình trong dữ liệu khỏe")
    sess_n = {str(t): len({s for s, tt, h in zip(ses, y, healthy) if tt == t and h}) for t in sorted(set(y[healthy]))}
    log(f"phiên khỏe theo địa hình: {sess_n}")
    if min(sess_n.values()) < 3:
        log("CẢNH BÁO: có địa hình < 3 phiên khỏe; LOSO gần như không có ý nghĩa thống kê")
    modes = window_modes(X)
    rep = dict(sessions_healthy=sess_n, models={}, n_windows=int(len(y)), cv=cv_name, label=label)
    store = {}
    for name in spec_names:
        kind, grp = SPECS[name]
        cols = F.cols(*grp)
        P, cl = loso_predict(X, y, ses, cols, kind, groups=G, train_ok=healthy, test_mask=test_mask)
        ok = healthy & ~np.isnan(P).any(1)
        pred = cl[np.nanargmax(np.where(np.isnan(P), -1, P), 1)]
        store[name] = (pred, ok)
        d = dict(kind=kind, groups=list(grp), n_features=len(cols), macro_f1_loso=macro_f1(y[ok], pred[ok]),
                 acc=float(np.mean(y[ok] == pred[ok])), session_vote_acc=session_vote(y[ok], pred[ok], ses[ok]),
                 ci95=boot_ci(y[ok], pred[ok], ses[ok], seed=seed),
                 confusion=dict(labels=list(cl), matrix=confusion_matrix(y[ok], pred[ok], labels=cl).tolist()),
                 macro_f1_by_mode={md: macro_f1(y[ok & (modes == md)], pred[ok & (modes == md)]) for md in sorted(set(modes)) if len(set(y[ok & (modes == md)])) > 1})
        bad = ~healthy
        if bad.any():
            m = fit_terrain_model(X[healthy], y[healthy], cols, kind)
            pf = m.predict(X[bad][:, cols])
            d["fault_robustness"] = {f: float(np.mean(pf[fault[bad] == f] == y[bad][fault[bad] == f])) for f in sorted(set(fault[bad]))}
        dates = sorted(set(date[healthy]) - {""})
        if len(dates) >= 2:
            P2, cl2 = loso_predict(X, y, ses, cols, kind, groups=date, train_ok=healthy, test_mask=test_mask)
            ok2 = healthy & ~np.isnan(P2).any(1)
            pred2 = cl2[np.nanargmax(np.where(np.isnan(P2), -1, P2), 1)]
            d["macro_f1_lodo"] = macro_f1(y[ok2], pred2[ok2]) if ok2.any() else None
        rep["models"][name] = d
    if "T0" in store and "T3" in store:
        (p0, o0), (p3, o3) = store["T0"], store["T3"]
        o = o0 & o3
        rep["T3_minus_T0_macro_f1"] = dict(diff=macro_f1(y[o], p3[o]) - macro_f1(y[o], p0[o]), ci95=boot_ci(y[o], p3[o], ses[o], other=p0[o], seed=seed))
    if n_perm:
        rng = np.random.default_rng(seed)
        us = sorted(set(ses[healthy]))
        truth = {u: y[ses == u][0] for u in us}
        rep["permutation"] = {}
        for name in ("T0", "T3"):
            if name not in spec_names:
                continue
            kind, grp = SPECS[name]
            cols = F.cols(*grp)
            vals = []
            for _ in range(n_perm):
                perm = dict(zip(us, rng.permutation([truth[u] for u in us])))
                yp = np.array([perm.get(s, "?") for s in ses])
                P, cl = loso_predict(X, yp, ses, cols, kind, groups=G, train_ok=healthy & (yp != "?"), test_mask=test_mask & (yp != "?"))
                ok = healthy & ~np.isnan(P).any(1)
                pr = cl[np.nanargmax(np.where(np.isnan(P), -1, P), 1)]
                vals.append(macro_f1(yp[ok], pr[ok]))
            rep["permutation"][name] = dict(mean=float(np.mean(vals)), max=float(np.max(vals)), n=n_perm, observed=rep["models"][name]["macro_f1_loso"])
    if ablation:
        grid = {}
        for kind in ("LR", "RF"):
            for gname, grp in (("IMU_TIME", ("IMU_TIME", "CTX")), ("IMU_TIME+FREQ", ("IMU_TIME", "IMU_FREQ", "CTX")), ("MOTOR", ("MOTOR", "CTX")),
                               ("TẤT CẢ", ("IMU_TIME", "IMU_FREQ", "MOTOR", "FUSION", "CTX"))):
                cols = F.cols(*grp)
                P, cl = loso_predict(X, y, ses, cols, kind, groups=G, train_ok=healthy, test_mask=test_mask)
                ok = healthy & ~np.isnan(P).any(1)
                pr = cl[np.nanargmax(np.where(np.isnan(P), -1, P), 1)]
                grid[f"{kind} | {gname}"] = macro_f1(y[ok], pr[ok])
        drop = {}
        full = ("IMU_TIME", "IMU_FREQ", "MOTOR", "FUSION", "CTX")
        for g in ("IMU_TIME", "IMU_FREQ", "MOTOR", "FUSION"):
            cols = F.cols(*[x for x in full if x != g])
            P, cl = loso_predict(X, y, ses, cols, "RF", groups=G, train_ok=healthy, test_mask=test_mask)
            ok = healthy & ~np.isnan(P).any(1)
            pr = cl[np.nanargmax(np.where(np.isnan(P), -1, P), 1)]
            drop[g] = macro_f1(y[ok], pr[ok])
        rep["ablation_grid_macro_f1"] = grid
        rep["ablation_drop_one_group_RF"] = drop
    print_report(rep, log)
    return rep


def print_report(r, log=print):
    log(f"\n=== PHÂN LOẠI ĐỊA HÌNH: {r.get('cv', 'leave-one-session-out')}, chỉ huấn luyện trên phiên khỏe ===")
    for n, d in r["models"].items():
        lodo = f"  LODO = {d['macro_f1_lodo']:.3f}" if d.get("macro_f1_lodo") is not None else ""
        log(f"{n} ({d['kind']}, {d['n_features']} đặc trưng {'+'.join(d['groups'])}): macro-F1 = {d['macro_f1_loso']:.3f} "
            f"[{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]  acc = {d['acc']:.3f}  bỏ phiếu theo phiên = {d['session_vote_acc']:.2f}{lodo}")
        if "fault_robustness" in d:
            log("     đoán đúng địa hình trên phiên LỖI: " + "  ".join(f"{k}={v:.2f}" for k, v in d["fault_robustness"].items()))
    if "T3_minus_T0_macro_f1" in r:
        d = r["T3_minus_T0_macro_f1"]
        log(f"T3 − T0: {d['diff']:+.3f}  (khoảng tin cậy 95% theo phiên [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}])"
            + ("   <- KHOẢNG TIN CẬY CHỨA 0: chưa kết luận được T3 hơn T0" if d["ci95"][0] <= 0 <= d["ci95"][1] else ""))
    if "permutation" in r:
        for n, d in r["permutation"].items():
            log(f"đối chứng hoán vị {n}: macro-F1 trung bình {d['mean']:.3f}, lớn nhất {d['max']:.3f} (n = {d['n']}); nhãn đúng = {d['observed']:.3f}")
    if "ablation_grid_macro_f1" in r:
        log("ablation mô hình x nhóm (macro-F1 LOSO): " + "; ".join(f"{k} = {v:.3f}" for k, v in r["ablation_grid_macro_f1"].items()))
        log("bỏ một nhóm khỏi T3: " + "; ".join(f"bỏ {k} -> {v:.3f}" for k, v in r["ablation_drop_one_group_RF"].items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--perm", type=int, default=0)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--folds", type=int, default=0, help="0 = leave-one-session-out; k > 0 = k nếp theo phiên (nhanh hơn khi có hàng trăm phiên)")
    ap.add_argument("--label", choices=("terrain", "terrain_orig"), default="terrain",
                    help="terrain = nhãn đã gộp (tile, wood -> smooth); terrain_orig = nhãn gốc, để xem cặp tile/wood nhầm nhau thế nào")
    ap.add_argument("--out", default="terrain_report.json")
    a = ap.parse_args()
    X, M = F.load_dataset(a.dataset)
    rep = evaluate(X, M, n_perm=a.perm, ablation=a.ablation, n_folds=a.folds, label=a.label)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nđã ghi {a.out}")


if __name__ == "__main__":
    main()
