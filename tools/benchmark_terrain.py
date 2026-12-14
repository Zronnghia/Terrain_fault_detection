#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time

import warnings

import numpy as np
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
import features as F

GROUPS_ALL = ("IMU_TIME", "IMU_FREQ", "MOTOR", "FUSION", "CTX")
FEATURE_SETS = {"IMU": ("IMU_TIME", "IMU_FREQ", "CTX"), "MOTOR": ("MOTOR", "CTX"), "ALL": GROUPS_ALL}


class _Centroid:
    def __init__(self):
        self.m = make_pipeline(StandardScaler(), NearestCentroid())

    def fit(self, X, y):
        self.m.fit(X, y)
        self.classes_ = self.m[-1].classes_
        self.c_ = self.m[-1].centroids_
        self.sc_ = self.m[0]
        return self

    def predict_proba(self, X):
        Z = self.sc_.transform(X)
        d = ((Z[:, None, :] - self.c_[None]) ** 2).sum(2)
        e = np.exp(-(d - d.min(1, keepdims=True)) / max(np.median(d), 1e-9))
        return e / e.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), 1)]


def _std(est):
    return make_pipeline(StandardScaler(), est)


REGISTRY = {
    "DUMMY": (lambda **k: DummyClassifier(strategy="prior"), {}, "không cần"),
    "CENTROID": (lambda **k: _Centroid(), {}, "dễ (vài dòng)"),
    "LR": (lambda C=1.0: _std(LogisticRegression(C=C, max_iter=3000, class_weight="balanced")), {"C": [0.1, 1.0, 10.0]}, "dễ (nhân ma trận)"),
    "LDA": (lambda shrinkage=0.1: _std(LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage)), {"shrinkage": [0.0, 0.1, 0.5]}, "dễ (nhân ma trận)"),
    "GNB": (lambda var_smoothing=1e-6: _std(GaussianNB(var_smoothing=var_smoothing)), {"var_smoothing": [1e-9, 1e-6, 1e-3]}, "dễ"),
    "KNN": (lambda k=7: _std(KNeighborsClassifier(n_neighbors=k)), {"k": [3, 7, 15]}, "khó (phải giữ toàn bộ dữ liệu huấn luyện)"),
    "SVM": (lambda C=3.0: _std(SVC(C=C, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=0)), {"C": [1.0, 10.0]}, "trung bình (vector hỗ trợ + hàm nhân)"),
    "MLP": (lambda alpha=1e-3: _std(MLPClassifier((32,), alpha=alpha, max_iter=600, random_state=0)), {"alpha": [1e-4, 1e-2]}, "trung bình (2 nhân ma trận)"),
    "RF": (lambda max_depth=8: RandomForestClassifier(n_estimators=40, max_depth=max_depth, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=2),
           {"max_depth": [5, 8, 12]}, "ĐÃ CÓ (inference)"),
    "ET": (lambda max_depth=10: ExtraTreesClassifier(n_estimators=60, max_depth=max_depth, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=2),
           {"max_depth": [6, 10]}, "dễ (cùng định dạng cây với RF)"),
    "HGB": (lambda learning_rate=0.1: HistGradientBoostingClassifier(learning_rate=learning_rate, max_iter=60, max_depth=4, random_state=0, class_weight="balanced"),
            {"learning_rate": [0.05, 0.2]}, "trung bình (cây khác định dạng)"),
}


def n_params(m):
    if hasattr(m, "steps"):
        m = m[-1]
    if isinstance(m, _Centroid):
        return int(m.c_.size + 2 * m.sc_.mean_.size)
    nm = type(m).__name__
    if nm in ("DummyClassifier",):
        return int(len(m.classes_))
    if nm in ("LogisticRegression", "LinearDiscriminantAnalysis"):
        return int(m.coef_.size + np.size(m.intercept_))
    if nm == "GaussianNB":
        return int(m.theta_.size + m.var_.size + len(m.class_prior_))
    if nm == "KNeighborsClassifier":
        return int(m._fit_X.size + len(m._y))
    if nm == "SVC":
        return int(m.support_vectors_.size + m.dual_coef_.size + np.size(m.intercept_))
    if nm == "MLPClassifier":
        return int(sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_))
    if nm in ("RandomForestClassifier", "ExtraTreesClassifier"):
        return int(sum(t.tree_.node_count * (4 + len(m.classes_)) for t in m.estimators_))
    if nm == "HistGradientBoostingClassifier":
        return int(sum(len(p.nodes) * 6 for it in m._predictors for p in it))
    return -1


def rank_folds(sessions, terrains, max_folds=9):
    by_t = {}
    for s, t in sorted({(s, t) for s, t in zip(sessions, terrains)}):
        by_t.setdefault(t, []).append(s)
    K = max(2, min(max_folds, min(len(v) for v in by_t.values())))
    fold_of = {s: i % K for v in by_t.values() for i, s in enumerate(v)}
    return np.array([fold_of[s] for s in sessions]), K


def _fit(name, X, y, params):
    return REGISTRY[name][0](**params).fit(X, y)


def _tune(name, X, y, ses, ter):
    grid = REGISTRY[name][1]
    if not grid:
        return {}
    (pname, vals), = grid.items()
    f_in, K = rank_folds(ses, ter, max_folds=3)
    best, best_s = None, -1
    for v in vals:
        sc = []
        for k in range(K):
            te = f_in == k
            if len(set(y[~te])) < 2:
                continue
            m = _fit(name, X[~te], y[~te], {pname: v})
            sc.append(f1_score(y[te], m.predict(X[te]), average="macro", zero_division=0))
        s = float(np.mean(sc)) if sc else -1
        if s > best_s:
            best, best_s = v, s
    return {pname: best}


def cv_predict(name, X, y, ses, ter, folds, tune=False):
    classes = np.array(sorted(set(y)))
    P = np.zeros((len(y), len(classes)))
    chosen = []
    for k in sorted(set(folds) - {-1}):
        te = folds == k
        trm = ~te
        params = _tune(name, X[trm], y[trm], ses[trm], ter[trm]) if tune else {}
        chosen.append(params)
        m = _fit(name, X[trm], y[trm], params)
        pr = m.predict_proba(X[te])
        P[np.ix_(te, [list(classes).index(c) for c in m.classes_])] = pr
    return P, classes, chosen


def macro_f1(y, p):
    return float(f1_score(y, p, average="macro", labels=sorted(set(y)), zero_division=0))


def session_stats(y, pred, ses):
    us = sorted(set(ses))
    acc_win = np.array([np.mean(pred[ses == u] == y[ses == u]) for u in us])
    vote = []
    for u in us:
        vals, cnt = np.unique(pred[ses == u], return_counts=True)
        vote.append(float(vals[np.argmax(cnt)] == y[ses == u][0]))
    return us, acc_win, np.array(vote)


def boot(y, pa, pb, ses, n=400, seed=0):
    rng = np.random.default_rng(seed)
    us = sorted(set(ses))
    idx = {u: np.nonzero(ses == u)[0] for u in us}
    da, a_only = [], []
    for _ in range(n):
        ii = np.concatenate([idx[us[j]] for j in rng.choice(len(us), len(us))])
        fa = macro_f1(y[ii], pa[ii])
        a_only.append(fa)
        if pb is not None:
            da.append(fa - macro_f1(y[ii], pb[ii]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return ci(a_only), (ci(da) if pb is not None else None)


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def benchmark(X, M, models=None, sets=("ALL",), tune=False, n_perm=0, seed=0, log=print):
    models = models or list(REGISTRY)
    y = np.array([m["terrain"] for m in M])
    ses = np.array([m["session"] for m in M])
    fault = np.array([m["fault"] for m in M])
    date = np.array([m["date"] for m in M])
    healthy = fault == "none"
    Xh, yh, sh = X[healthy], y[healthy], ses[healthy]
    folds, K = rank_folds(sh, yh)
    n_sessions = len(set(sh))
    log(f"{len(set(yh))} địa hình, {n_sessions} phiên khỏe, {len(yh)} cửa sổ, {K} nếp gấp theo hạng phiên; tune={tune}")
    if not tune:
        log("CẢNH BÁO: không --tune nên mọi mô hình dùng siêu tham số mặc định cố định; chênh lệch nhỏ giữa các mô hình có thể chỉ phản ánh tham số mặc định hợp mô hình nào hơn.")
    rep = dict(n_sessions=n_sessions, n_windows=int(len(yh)), n_folds=K, tuned=tune, results={}, seed=seed)
    store = {}
    for fs in sets:
        cols = F.cols(*FEATURE_SETS[fs])
        for name in models:
            key = f"{name}|{fs}"
            t0 = time.time()
            P, cl, chosen = cv_predict(name, Xh[:, cols], yh, sh, yh, folds, tune)
            ev_y, ev_s = yh, sh
            t_cv = time.time() - t0
            pred = cl[P.argmax(1)]
            us, acc_s, vote = session_stats(ev_y, pred, ev_s)
            ci, _ = boot(ev_y, pred, None, ev_s, n=200, seed=seed)
            t0 = time.time()
            mfull = _fit(name, Xh[:, cols], yh, {} if not tune else chosen[0])
            t_fit = time.time() - t0
            if hasattr(mfull, "set_params") and "n_jobs" in mfull.get_params():
                mfull.set_params(n_jobs=1)
            lat = []
            xs = Xh[:50, cols]
            for r in range(len(xs)):
                a = time.perf_counter()
                mfull.predict(xs[r:r + 1])
                lat.append(time.perf_counter() - a)
            d = dict(model=name, features=fs, n_features=len(cols), macro_f1=macro_f1(ev_y, pred), ci95=ci, acc_window=float(np.mean(ev_y == pred)),
                     session_vote_acc=float(vote.mean()), mean_session_acc=float(acc_s.mean()),
                     log_loss=float(log_loss(ev_y, np.clip(P, 1e-6, 1) / np.clip(P, 1e-6, 1).sum(1, keepdims=True), labels=list(cl))), n_params=n_params(mfull), flash_kb_est=max(n_params(mfull), 0) * 4 / 1024,
                     train_s=t_fit, cv_s=t_cv, predict_ms_host=1e3 * float(np.median(lat)), engine=REGISTRY[name][2], chosen_params=chosen[0] if tune else {})
            bad = ~healthy
            if bad.any():
                pf = mfull.predict(X[bad][:, cols])
                d["fault_robustness"] = {f: float(np.mean(pf[fault[bad] == f] == y[bad][fault[bad] == f])) for f in sorted(set(fault[bad]))}
            dates = sorted(set(date[healthy]) - {""})
            if len(dates) >= 2:
                dh = date[healthy]
                f2 = np.array([dates.index(v) if v else -1 for v in dh])
                P2, cl2, _ = cv_predict(name, Xh[:, cols], yh, sh, yh, f2, False)
                hd = f2 >= 0
                d["macro_f1_lodo"] = macro_f1(ev_y[hd], cl2[P2[hd].argmax(1)])
            rep["results"][key] = d
            store[key] = dict(pred=pred, acc=acc_s, us=us)
            log(f"  {key:14s} macro-F1 {d['macro_f1']:.3f} [{ci[0]:.3f},{ci[1]:.3f}]  phiên {d['session_vote_acc']:.2f}  log-loss {d['log_loss']:.3f}  "
                f"tham số {d['n_params']:>7d}  dự đoán {d['predict_ms_host']:.2f} ms")
    fs0 = "ALL" if "ALL" in sets else sets[0]
    keys = [f"{m}|{fs0}" for m in models]
    M_acc = np.array([store[k]["acc"] for k in keys])
    test = {}
    if len(keys) >= 3 and M_acc.shape[1] >= 5:
        if np.allclose(M_acc, M_acc[0]):
            test["friedman"] = dict(note="mọi mô hình giống hệt nhau trên từng phiên (trần): không có gì để kiểm định")
        else:
            chi, p = stats.friedmanchisquare(*M_acc)
            ranks = stats.rankdata(-M_acc, axis=0).mean(1)
            test["friedman"] = dict(chi2=float(chi), p=float(p), mean_rank={k.split("|")[0]: float(r) for k, r in zip(keys, ranks)})
            best = int(np.argmin(ranks))
            ps, names = [], []
            for i, k in enumerate(keys):
                if i == best:
                    continue
                try:
                    w = stats.wilcoxon(M_acc[best], M_acc[i], zero_method="pratt")
                    ps.append(float(w.pvalue))
                except ValueError:
                    ps.append(1.0)
                names.append(k.split("|")[0])
            adj = holm(np.array(ps))
            test["best_by_rank"] = keys[best].split("|")[0]
            test["wilcoxon_vs_best_holm"] = {n: dict(p_raw=p, p_holm=float(a)) for n, p, a in zip(names, ps, adj)}
    for ref in ("RF", "LR"):
        if f"{ref}|{fs0}" in store:
            test[f"paired_bootstrap_vs_{ref}"] = {}
            for k in keys:
                if k.split("|")[0] == ref:
                    continue
                _, dci = boot(yh, store[k]["pred"], store[f"{ref}|{fs0}"]["pred"], sh, n=300, seed=seed)
                test[f"paired_bootstrap_vs_{ref}"][k.split("|")[0]] = dict(
                    diff=rep["results"][k]["macro_f1"] - rep["results"][f"{ref}|{fs0}"]["macro_f1"], ci95=dci)
    rep["tests"] = test
    if n_perm and f"RF|{fs0}" in store:
        rng = np.random.default_rng(seed)
        us = sorted(set(sh))
        truth = {u: yh[sh == u][0] for u in us}
        vals = []
        cols = F.cols(*FEATURE_SETS[fs0])
        for _ in range(n_perm):
            perm = dict(zip(us, rng.permutation([truth[u] for u in us])))
            yp = np.array([perm.get(s, "?") for s in sh])
            keep = yp != "?"
            P, cl, _ = cv_predict("RF", Xh[keep][:, cols], yp[keep], sh[keep], yp[keep], folds[keep], False)
            vals.append(macro_f1(yp[keep], cl[P.argmax(1)]))
        rep["permutation_RF"] = dict(mean=float(np.mean(vals)), max=float(np.max(vals)), n=n_perm, observed=rep["results"][f"RF|{fs0}"]["macro_f1"])
    print_report(rep, log)
    return rep


def print_report(r, log=print):
    log("\n=== SO SÁNH THUẬT TOÁN NHẬN DẠNG ĐỊA HÌNH (nếp gấp theo hạng phiên, huấn luyện chỉ phiên khỏe) ===")
    log(f"{'mô hình|đặc trưng':16s} {'macro-F1 [CI95]':>22s} {'phiên':>6s} {'logloss':>8s} {'tham số':>8s} {'flash KB':>9s} {'huấn luyện s':>13s} {'dự đoán ms*':>12s}  chạy trên ESP32?")
    for k, d in sorted(r["results"].items(), key=lambda kv: -kv[1]["macro_f1"]):
        log(f"{k:16s} {d['macro_f1']:6.3f} [{d['ci95'][0]:.3f},{d['ci95'][1]:.3f}] {d['session_vote_acc']:6.2f} {d['log_loss']:8.3f} {d['n_params']:8d} {d['flash_kb_est']:9.1f} {d['train_s']:13.2f} {d['predict_ms_host']:12.2f}  {d['engine']}")
    log("(* thời gian trên máy chủ Python, chỉ có nghĩa tương đối; không phải độ trễ trên ESP32)")
    t = r["tests"]
    if "friedman" in t:
        f = t["friedman"]
        if "p" in f:
            log(f"Friedman (khối = phiên): chi2 = {f['chi2']:.1f}, p = {f['p']:.2g}; hạng trung bình (nhỏ = tốt): " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(f["mean_rank"].items(), key=lambda kv: kv[1])))
            log(f"Wilcoxon cặp với '{t['best_by_rank']}', hiệu chỉnh Holm: " + ", ".join(f"{k} p={v['p_holm']:.3f}" for k, v in t["wilcoxon_vs_best_holm"].items()))
            log("   (p_holm >= 0,05: CHƯA đủ bằng chứng để nói mô hình tốt nhất hơn mô hình đó; với ít phiên, kiểm định rất yếu)")
        else:
            log("Friedman: " + f["note"])
    for ref in ("RF", "LR"):
        b = t.get(f"paired_bootstrap_vs_{ref}")
        if b:
            log(f"hiệu macro-F1 so với {ref} (CI95 bootstrap theo phiên): " + ", ".join(
                f"{k} {v['diff']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]" + ("*" if v["ci95"][0] > 0 or v["ci95"][1] < 0 else "") for k, v in b.items()) + "   (* = CI không chứa 0)")
    if "permutation_RF" in r:
        p = r["permutation_RF"]
        log(f"đối chứng hoán vị nhãn RF: trung bình {p['mean']:.3f}, lớn nhất {p['max']:.3f} (n = {p['n']}); nhãn đúng {p['observed']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--perm", type=int, default=0)
    ap.add_argument("--sets", nargs="+", default=["ALL"], choices=sorted(FEATURE_SETS))
    ap.add_argument("--models", nargs="+", default=None, choices=sorted(REGISTRY))
    ap.add_argument("--out", default="terrain_benchmark.json")
    a = ap.parse_args()
    X, M = F.load_dataset(a.dataset)
    rep = benchmark(X, M, a.models, tuple(a.sets), a.tune, a.perm)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nđã ghi {a.out}")


if __name__ == "__main__":
    main()
