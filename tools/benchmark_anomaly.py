#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings

import numpy as np
from scipy import stats
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

warnings.filterwarnings("ignore")
import anomaly_models as AM
import features as F
import terrain_models as TM

CLIP = 10.0
ADAPT_ALPHA = 0.05
ALL_DETECTORS = ["A0", "A0c", "A1", "A2", "A3", "A3-AD", "MAH", "MAH-T", "PCA", "IF", "OCSVM", "KNN", "LOF", "AE", "IF-raw"]


class Resid:
    def fit(self, X):
        self.cg = AM.CondGauss(AM.ALL_ANOM, by_group=False).fit(X, None)
        return self

    def __call__(self, X):
        return np.clip(self.cg.z(X, np.array(["*"] * len(X), dtype=object)), -CLIP, CLIP)


class Learned:
    def __init__(self, kind, raw=False):
        self.kind, self.raw = kind, raw

    def _prep(self, X):
        return self.sc.transform(X[:, self.cols]) if self.raw else self.resid(X)

    def fit(self, X, terrain=None, t3_pred=None):
        self.cols = F.cols(*AM.ALL_ANOM)
        if self.raw:
            self.sc = StandardScaler().fit(X[:, self.cols])
        else:
            self.resid = Resid().fit(X)
        Z = self._prep(X)
        k = self.kind
        if k == "MAH":
            self.m = LedoitWolf().fit(Z)
        elif k == "MAH-T":
            self.m = LedoitWolf().fit(Z)
            self.mu0, self.S0 = self.m.location_, self.m.covariance_
            self.g = {}
            for t in sorted(set(terrain)):
                mk = terrain == t
                if mk.sum() < 12:
                    continue
                n = mk.sum()
                mu = Z[mk].mean(0)
                S = np.cov(Z[mk].T)
                S = (n * S + 40.0 * self.S0) / (n + 40.0)
                self.g[t] = (mu, np.linalg.inv(S))
            self.P0 = np.linalg.inv(self.S0)
        elif k == "PCA":
            self.m = PCA(n_components=0.95, svd_solver="full").fit(Z)
        elif k == "IF":
            self.m = IsolationForest(n_estimators=100, random_state=0, n_jobs=1).fit(Z)
        elif k == "OCSVM":
            self.m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(Z)
        elif k == "KNN":
            self.m = NearestNeighbors(n_neighbors=10).fit(Z)
        elif k == "LOF":
            self.m = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Z)
        elif k == "AE":
            self.m = MLPRegressor(hidden_layer_sizes=(24, 6, 24), alpha=1e-3, max_iter=500, random_state=0).fit(Z, Z)
        else:
            raise ValueError(k)
        return self

    def score(self, X, terrain=None):
        Z = self._prep(X)
        k = self.kind
        if k == "MAH":
            return self.m.mahalanobis(Z) / Z.shape[1]
        if k == "MAH-T":
            out = np.empty(len(Z))
            for t in set(terrain):
                mk = terrain == t
                mu, P = self.g.get(t, (self.mu0, self.P0))
                D = Z[mk] - mu
                out[mk] = np.einsum("ij,jk,ik->i", D, P, D) / Z.shape[1]
            return out
        if k == "PCA":
            R = Z - self.m.inverse_transform(self.m.transform(Z))
            return (R ** 2).sum(1)
        if k in ("IF", "LOF"):
            return -self.m.score_samples(Z)
        if k == "OCSVM":
            return -self.m.decision_function(Z)
        if k == "KNN":
            return self.m.kneighbors(Z)[0].mean(1)
        if k == "AE":
            return ((Z - self.m.predict(Z)) ** 2).mean(1)


def _fit_all_detectors(Xtr, ter_tr, dets):
    kind, grp = TM.SPECS["T3"]
    t3_cols = F.cols(*grp)
    t3 = TM.fit_terrain_model(Xtr, ter_tr, t3_cols, "RF")
    est = {}
    cond_needed = [d for d in dets if d in ("A1", "A2", "A3", "A3-AD")]
    if "A0" in dets:
        est["A0"] = AM.A0Pooled().fit(Xtr)
    if "A0c" in dets:
        est["A0c"] = AM.A0Cond().fit(Xtr, None)
    if "A1" in cond_needed:
        est["A1"] = AM.CondGauss(AM.ALL_ANOM, by_group=False).fit(Xtr, None)
    if any(d in cond_needed for d in ("A2", "A3", "A3-AD")):
        est["A23"] = AM.CondGauss(AM.ALL_ANOM, by_group=True).fit(Xtr, ter_tr)
    if "A3-AD" in dets:
        Ztr = est["A23"].z(Xtr, ter_tr)
        est["G"] = float(np.percentile(_topk(Ztr), 95))
    for d in dets:
        if d in ("MAH", "MAH-T", "PCA", "IF", "OCSVM", "KNN", "LOF", "AE"):
            est[d] = Learned(d).fit(Xtr, ter_tr)
        elif d == "IF-raw":
            est[d] = Learned("IF", raw=True).fit(Xtr, ter_tr)
    return est, t3, t3_cols


def _topk(Z):
    Z2 = np.minimum(Z ** 2, AM.WINSOR ** 2)
    return np.sort(Z2, 1)[:, -min(AM.TOPK, Z2.shape[1]):].mean(1)


def adaptive_scores(Z, session, gate, alpha=ADAPT_ALPHA):
    out = np.empty(len(Z))
    o = np.zeros(Z.shape[1])
    prev = None
    for i in range(len(Z)):
        if session is None or session[i] != prev:
            o = np.zeros(Z.shape[1])
            prev = None if session is None else session[i]
        z = Z[i] - o
        sc = float(_topk(z[None, :])[0])
        out[i] = sc
        if sc < gate:
            o = o + alpha * (Z[i] - o)
    return out


def _score(est, t3, t3_cols, X, terrain_true, dets, session=None):
    pred = np.array(t3.predict(X[:, t3_cols]), dtype=object)
    sc = {}
    for d in dets:
        if d == "A0":
            sc[d] = est["A0"].score(X)
        elif d == "A0c":
            sc[d] = est["A0c"].score(X, None)
        elif d == "A1":
            sc[d] = est["A1"].score(X, None)
        elif d == "A2":
            sc[d] = est["A23"].score(X, terrain_true)
        elif d == "A3":
            sc[d] = est["A23"].score(X, pred)
        elif d == "A3-AD":
            sc[d] = adaptive_scores(est["A23"].z(X, pred), session, est["G"])
        elif d == "MAH-T":
            sc[d] = est[d].score(X, pred)
        elif d == "IF-raw":
            sc[d] = est[d].score(X)
        else:
            sc[d] = est[d].score(X)
    return sc, pred


def fit_benchmark(X, M, dets=ALL_DETECTORS, calib="val+loso", log=print, n_folds=0):
    role, fault = AM.split(M)
    terrain = np.array([m["terrain"] for m in M], dtype=object)
    session = np.array([m["session"] for m in M])
    run = np.array([m["run"] for m in M])
    if ((role == "train") & (fault != "none")).any() or ((role == "val") & (fault != "none")).any():
        sys.exit("train/val chỉ được chứa phiên khỏe")
    tr, va = role == "train", role == "val"
    t0 = time.time()
    est, t3, t3c = _fit_all_detectors(X[tr], terrain[tr], dets)
    fit_s = time.time() - t0
    scores, pred_terrain = _score(est, t3, t3c, X, terrain, dets, session)
    cal_mask = va.copy()
    cal = {k: v.copy() for k, v in scores.items()}
    n_loso = 0
    if calib == "val+loso":
        for us in AM.calib_groups(session, terrain, tr, n_folds):
            held = np.isin(session, list(us))
            rest = tr & ~held
            if len(set(terrain[rest])) < 2:
                continue
            e2, t32, c2 = _fit_all_detectors(X[rest], terrain[rest], dets)
            s2, _ = _score(e2, t32, c2, X[held], terrain[held], dets, session[held])
            for k in cal:
                cal[k][held] = s2[k]
            cal_mask |= held
            n_loso += 1
    thr, hours = {}, {}
    for k in dets:
        thr[k], hours[k] = AM.pick_threshold(cal[k][cal_mask], session[cal_mask], run[cal_mask], AM.FA_TARGET[0])
    cost = {}
    for k in dets:
        te_idx = np.nonzero(role == "test")[0][:20]
        a = time.perf_counter()
        for i in te_idx:
            _score(est, t3, t3c, X[i:i + 1], terrain[i:i + 1], [k])
        cost[k] = 1e3 * (time.perf_counter() - a) / len(te_idx)
    return dict(scores=scores, thr=thr, val_hours=float(va.sum() * AM.STRIDE_S / 3600), calib_hours=hours[dets[0]], n_loso_folds=n_loso,
                pred_terrain=pred_terrain, score_ms_host=cost, fit_all_s=fit_s, cal_scores=cal, cal_mask=cal_mask,
                est=est, t3=t3, t3_cols=t3c, dets=list(dets))


def _holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def compare(X, M, fit, dets, n_boot=300, seed=0):
    role, fault = AM.split(M)
    session = np.array([m["session"] for m in M])
    te = role == "test"
    y = fault[te] != "none"
    ses = session[te]
    out = {}
    fault_sessions = sorted(set(ses[y]))
    A = np.array([[roc_auc_score(np.r_[np.ones((ses == u).sum()), np.zeros((~y).sum())], np.r_[fit["scores"][d][te][ses == u], fit["scores"][d][te][~y]])
                   for u in fault_sessions] for d in dets])
    out["per_fault_session_auroc_mean"] = {d: float(a.mean()) for d, a in zip(dets, A)}
    if len(dets) >= 3 and A.shape[1] >= 5 and not np.allclose(A, A[0]):
        chi, p = stats.friedmanchisquare(*A)
        ranks = stats.rankdata(-A, axis=0).mean(1)
        best = int(np.argmin(ranks))
        ps = []
        for i in range(len(dets)):
            if i == best:
                continue
            try:
                ps.append(float(stats.wilcoxon(A[best], A[i], zero_method="pratt").pvalue))
            except ValueError:
                ps.append(1.0)
        names = [d for i, d in enumerate(dets) if i != best]
        out["friedman"] = dict(chi2=float(chi), p=float(p), n_blocks=len(fault_sessions), mean_rank=dict(zip(dets, map(float, ranks))), best=dets[best],
                               wilcoxon_holm_vs_best={n: dict(p_raw=a, p_holm=float(b)) for n, a, b in zip(names, ps, _holm(ps))})
    rng = np.random.default_rng(seed)
    us = sorted(set(ses))
    idx = {u: np.nonzero(ses == u)[0] for u in us}
    boot = {d: [] for d in dets}
    for _ in range(n_boot):
        ii = np.concatenate([idx[us[j]] for j in rng.choice(len(us), len(us))])
        if y[ii].all() or (~y[ii]).all():
            continue
        for d in dets:
            boot[d].append(average_precision_score(y[ii], fit["scores"][d][te][ii]))
    out["paired_pr_auc"] = {}
    for ref in ("A0", "A1"):
        if ref not in dets:
            continue
        rows = {}
        ps = []
        for d in dets:
            if d == ref:
                continue
            diff = np.array(boot[d]) - np.array(boot[ref])
            p = float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))
            rows[d] = dict(diff=float(average_precision_score(y, fit["scores"][d][te]) - average_precision_score(y, fit["scores"][ref][te])),
                           ci95=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))], p_boot=max(p, 1.0 / max(len(diff), 1)))
            ps.append(rows[d]["p_boot"])
        for (d, r), a in zip(rows.items(), _holm(ps)):
            r["p_holm"] = float(a)
        out["paired_pr_auc"][ref] = rows
    return out


def open_set(X, M, dets, log=print, gate_quantile=5.0):
    role, fault = AM.split(M)
    terrain = np.array([m["terrain"] for m in M], dtype=object)
    session = np.array([m["session"] for m in M])
    run = np.array([m["run"] for m in M])
    out = {d: [] for d in dets}
    if "A3" in dets:
        out["A3+cổng"] = []
    for T in sorted(set(terrain)):
        tr = (role == "train") & (terrain != T)
        va = (role == "val") & (terrain != T)
        kn = (role == "test") & (fault == "none") & (terrain != T)
        nv = (role == "test") & (fault == "none") & (terrain == T)
        fk = (role == "test") & (fault != "none") & (terrain != T)
        if not (tr.any() and va.any() and nv.any()) or len(set(terrain[tr])) < 2:
            continue
        est, t3, t3c = _fit_all_detectors(X[tr], terrain[tr], dets)
        h_kn, h_nv = kn.sum() * AM.STRIDE_S / 3600, nv.sum() * AM.STRIDE_S / 3600
        sc_cache = {}
        for d in dets:
            sc = lambda m: _score(est, t3, t3c, X[m], terrain[m], [d], session[m])[0][d]
            thr, _ = AM.pick_threshold(sc(va), session[va], run[va], AM.FA_TARGET[0])
            e_kn = len(AM.event_list(sc(kn), thr, session[kn], run[kn]))
            e_nv = len(AM.event_list(sc(nv), thr, session[nv], run[nv]))
            out[d].append(dict(terrain=str(T), fa_per_hour_novel=e_nv / h_nv, frac_windows_over_novel=float((sc(nv) > thr).mean()), fa_per_hour_known=e_kn / h_kn))
            if d == "A3":
                sc_cache = dict(thr=thr, kn=sc(kn), nv=sc(nv), fk=sc(fk) if fk.any() else np.array([]))
        if "A3" in dets:
            pmax = lambda m: t3.predict_proba(X[m][:, t3c]).max(1)
            tau = float(np.percentile(pmax(va), gate_quantile))
            g_kn, g_nv, g_fk = pmax(kn) < tau, pmax(nv) < tau, (pmax(fk) < tau if fk.any() else np.array([], bool))
            thr = sc_cache["thr"]
            gs = lambda s, g: np.where(g, -np.inf, s)
            e_kn = len(AM.event_list(gs(sc_cache["kn"], g_kn), thr, session[kn], run[kn]))
            e_nv = len(AM.event_list(gs(sc_cache["nv"], g_nv), thr, session[nv], run[nv]))
            row = dict(terrain=str(T), fa_per_hour_novel=e_nv / h_nv, frac_windows_over_novel=float((gs(sc_cache["nv"], g_nv) > thr).mean()),
                       fa_per_hour_known=e_kn / h_kn, frac_novel_rejected=float(g_nv.mean()), gate_tau=tau)
            if fk.any():
                row["frac_fault_rejected"] = float(g_fk.mean())
                row["tpr_fault_no_gate"] = float((sc_cache["fk"] > thr).mean())
                row["tpr_fault_gate"] = float((gs(sc_cache["fk"], g_fk) > thr).mean())
            out["A3+cổng"].append(row)
    return out


def print_report(r, cmp_, os_=None, log=print):
    log("\n=== SO SÁNH THUẬT TOÁN PHÁT HIỆN BẤT THƯỜNG (huấn luyện chỉ trên khỏe, ngưỡng trên val + LOSO, test một lần) ===")
    log(f"giờ hiệu chuẩn ngưỡng = {r['calib_hours']:.3f} h; giờ khỏe test = {r['test_hours_healthy']:.3f} h; mục tiêu {r['target_fa_per_hour']}/h; tỉ lệ cửa sổ lỗi test = {r['prevalence_test_windows']:.2f}")
    faults = list(next(iter(r["models"].values()))["per_fault"])
    if r.get("healthy_only_test"):
        log("CHÚ Ý: tập test chỉ có phiên khỏe -> chỉ báo cáo FA/h trên khỏe + --open-set (không có PR-AUC/AUROC lỗi).")
        log(f"{'mô hình':7s} {'ngưỡng':>8s} {'FA/h [CI95]':>22s} {'vượt ngưỡng':>13s} {'ms/cửa sổ*':>11s}")
        for k, d in r["models"].items():
            ci = d["fa_per_hour_ci95"]
            log(f"{k:7s} {d['threshold']:8.3f} {d['fa_per_hour']:6.1f} [{ci[0]:4.1f},{ci[1]:6.1f}] {d.get('frac_windows_over_thr', 0.0):13.3f} {r['score_ms_host'][k]:11.2f}")
    else:
        log(f"{'mô hình':7s} {'PR-AUC':>7s} {'AUROC':>6s} {'FA/h [CI95]':>22s} {'ms/cửa sổ*':>11s}  " + "  ".join(f"{f[:10]:>10s}" for f in faults) + "   (TPR cửa sổ / phiên bắt)")
        for k, d in r["models"].items():
            ci = d["fa_per_hour_ci95"]
            log(f"{k:7s} {d['pr_auc']:7.3f} {d['auroc']:6.3f} {d['fa_per_hour']:6.1f} [{ci[0]:4.1f},{ci[1]:6.1f}] {r['score_ms_host'][k]:11.2f}  " +
                "  ".join(f"{d['per_fault'][f]['tpr_window']:.2f}/{d['per_fault'][f]['session_recall']:.2f}".rjust(10) for f in faults))
    log("(* máy chủ Python, chỉ có nghĩa tương đối)")
    fr = cmp_.get("friedman")
    if fr:
        log(f"Friedman trên AUROC từng phiên lỗi ({fr['n_blocks']} phiên): chi2 = {fr['chi2']:.1f}, p = {fr['p']:.2g}; tốt nhất theo hạng: {fr['best']}")
        log("  Wilcoxon-Holm so với tốt nhất: " + ", ".join(f"{k} {v['p_holm']:.3f}" for k, v in fr["wilcoxon_holm_vs_best"].items()))
    for ref, rows in cmp_.get("paired_pr_auc", {}).items():
        log(f"PR-AUC − {ref} (bootstrap cặp theo phiên, p đã Holm): " + ", ".join(
            f"{k} {v['diff']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] p={v['p_holm']:.2f}" for k, v in rows.items()))
    if os_:
        log("\nĐỊA HÌNH LẠ (bộ phát hiện chưa từng thấy địa hình đó): báo động giả/giờ trên địa hình lạ  vs  trên địa hình đã biết")
        for d, rows in os_.items():
            if rows and "frac_novel_rejected" in rows[0]:
                m = lambda k: np.mean([x[k] for x in rows if k in x])
                if any("frac_fault_rejected" in x for x in rows):
                    log(f"  {d:7s} lạ = {m('fa_per_hour_novel'):6.1f}/h   quen = {m('fa_per_hour_known'):6.1f}/h   cổng chặn {m('frac_novel_rejected'):.2f} cửa sổ địa hình lạ nhưng cũng chặn "
                        f"{m('frac_fault_rejected'):.2f} cửa sổ LỖI; TPR lỗi (địa hình quen) {m('tpr_fault_no_gate'):.2f} -> {m('tpr_fault_gate'):.2f}")
                else:
                    log(f"  {d:7s} lạ = {m('fa_per_hour_novel'):6.1f}/h   quen = {m('fa_per_hour_known'):6.1f}/h   cổng chặn {m('frac_novel_rejected'):.2f} cửa sổ địa hình lạ (không có phiên lỗi)")
            elif rows:
                log(f"  {d:7s} lạ = {np.mean([x['fa_per_hour_novel'] for x in rows]):6.1f}/h   quen = {np.mean([x['fa_per_hour_known'] for x in rows]):6.1f}/h   "
                    f"tỉ lệ cửa sổ vượt ngưỡng ở địa hình lạ = {np.mean([x['frac_windows_over_novel'] for x in rows]):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--fa-per-hour", type=float, default=6.0)
    ap.add_argument("--detectors", nargs="+", default=ALL_DETECTORS, choices=ALL_DETECTORS)
    ap.add_argument("--open-set", action="store_true")
    ap.add_argument("--calib", choices=("val", "val+loso"), default="val+loso")
    ap.add_argument("--folds", type=int, default=0, help="0 = LOSO các phiên train khi hiệu chuẩn; k > 0 = k nhóm theo phiên (nhanh hơn)")
    ap.add_argument("--out", default="anomaly_benchmark.json")
    a = ap.parse_args()
    AM.FA_TARGET[0] = a.fa_per_hour
    X, M = F.load_dataset(a.dataset)
    dets = list(a.detectors)
    fit = fit_benchmark(X, M, dets, a.calib, n_folds=a.folds)
    rep = AM.evaluate(X, M, fit, models=tuple(dets), n_boot=10, log=lambda *x: None)
    rep["score_ms_host"] = fit["score_ms_host"]
    cmp_ = compare(X, M, fit, dets) if not rep.get("healthy_only_test") else {}
    os_ = open_set(X, M, dets) if a.open_set else None
    print_report(rep, cmp_, os_)
    json.dump(dict(report=rep, compare=cmp_, open_set=os_), open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nđã ghi {a.out}")


if __name__ == "__main__":
    main()
