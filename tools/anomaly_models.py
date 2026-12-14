#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import sys

import numpy as np
from scipy.stats import chi2
from sklearn.metrics import average_precision_score, roc_auc_score

import features as F
import terrain_models as TM

STRIDE_S = F.STRIDE * F.NOM_DT
A0_FEATS = ("tq_mean_l", "tq_mean_r", "tq_asym", "e_l", "e_r", "e_asym")
WINSOR, TOPK, N0_SHRINK, RIDGE = 8.0, 5, 20.0, 1e-2
ALL_ANOM = [n for n in F.NAMES if n not in F.GROUPS["CTX"]]


def ctx_matrix(X):
    dl, dr = X[:, F.IDX["duty_l"]], X[:, F.IDX["duty_r"]]
    return np.stack([np.ones(len(X)), dl, dr, np.abs(dl), np.abs(dr), np.abs(dl + dr), np.abs(dl - dr)], 1)


def _mad_sigma(R, p):
    med = np.median(R, 0)
    sig = 1.4826 * np.median(np.abs(R - med), 0)
    n = len(R)
    return sig * np.sqrt(n / max(n - p, 1))


class CondGauss:
    def __init__(self, feats, by_group=False, agg="topk"):
        self.feats, self.by_group, self.agg = list(feats), by_group, agg
        self.cols = F.cols(*self.feats)

    def _fit_one(self, X, Y, lam=RIDGE):
        C = ctx_matrix(X)
        A = C.T @ C + lam * len(X) * np.diag([0.0] + [1.0] * (C.shape[1] - 1))
        beta = np.linalg.solve(A, C.T @ Y)
        return beta, Y - C @ beta

    def fit(self, X, groups):
        Y = X[:, self.cols]
        beta_all, R_all = self._fit_one(X, Y)
        sig_all = _mad_sigma(R_all, beta_all.shape[0])
        self.floor = 1e-3 * np.std(Y, 0) + 1e-9
        self.sig_all = np.maximum(sig_all, self.floor)
        self.model = {"*": (beta_all, self.sig_all)}
        if self.by_group:
            for g in sorted(set(groups)):
                m = groups == g
                if m.sum() < 12:
                    continue
                b, R = self._fit_one(X[m], Y[m])
                s = _mad_sigma(R, b.shape[0])
                n = m.sum()
                s = np.sqrt((n * s ** 2 + N0_SHRINK * self.sig_all ** 2) / (n + N0_SHRINK))
                self.model[g] = (b, np.maximum(s, self.floor))
        return self

    def z(self, X, groups):
        Y = X[:, self.cols]
        C = ctx_matrix(X)
        Z = np.zeros_like(Y)
        for g in set(groups) if self.by_group else {"*"}:
            m = (groups == g) if self.by_group else np.ones(len(X), bool)
            b, s = self.model.get(g, self.model["*"])
            Z[m] = (Y[m] - C[m] @ b) / s
        return Z

    def score(self, X, groups):
        Z2 = np.minimum(self.z(X, groups) ** 2, WINSOR ** 2)
        if self.agg == "max":
            return np.sqrt(Z2.max(1))
        k = min(TOPK, Z2.shape[1])
        return np.sort(Z2, 1)[:, -k:].mean(1)

    def params(self):
        return dict(feats=self.feats, by_group=self.by_group,
                    model={g: dict(beta=b.tolist(), sigma=s.tolist()) for g, (b, s) in self.model.items()})


class A0Pooled:
    def __init__(self):
        self.feats = A0_FEATS

    @staticmethod
    def _mat(X):
        e_asym = X[:, F.IDX["e_l"]] - X[:, F.IDX["e_r"]]
        return np.stack([X[:, F.IDX["tq_mean_l"]], X[:, F.IDX["tq_mean_r"]], X[:, F.IDX["tq_asym"]], X[:, F.IDX["e_l"]], X[:, F.IDX["e_r"]], e_asym], 1)

    def fit(self, X, groups=None):
        A = self._mat(X)
        self.mu = np.median(A, 0)
        self.sig = 1.4826 * np.median(np.abs(A - self.mu), 0) + 1e-9
        return self

    def score(self, X, groups=None):
        return np.abs((self._mat(X) - self.mu) / self.sig).max(1)

    def params(self):
        return dict(feats=list(self.feats), mu=self.mu.tolist(), sigma=self.sig.tolist())


class A0Cond(CondGauss):
    def __init__(self):
        super().__init__(["tq_mean_l", "tq_mean_r", "tq_asym", "e_l", "e_r"], by_group=False, agg="max")
        self.feats = ["tq_mean_l", "tq_mean_r", "tq_asym", "e_l", "e_r"]


def event_list(scores, thr, session, run, min_consec=2):
    over = scores > thr
    out, i, n = [], 0, len(scores)
    while i < n:
        if over[i]:
            j = i
            while j + 1 < n and over[j + 1] and session[j + 1] == session[i] and run[j + 1] == run[i]:
                j += 1
            if j - i + 1 >= min_consec:
                out.append((i, j - i + 1))
            i = j + 1
        else:
            i += 1
    return out


def pick_threshold(scores, session, run, fa_per_hour):
    hours = len(scores) * STRIDE_S / 3600
    cand = np.unique(np.concatenate([scores, [scores.max() * 1.01 + 1e-9]]))[::-1]
    thr = float(cand[0])
    for c in cand:
        if len(event_list(scores, c, session, run)) / hours > fa_per_hour:
            break
        thr = float(c)
    return thr, hours


def poisson_ci(k, hours):
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    hi = chi2.ppf(0.975, 2 * (k + 1)) / 2
    return [lo / hours, hi / hours]


UCAP, CUSUM_KSD, WARN_FA_FACTOR = 5.0, 0.25, 10.0


def reset_points(session, run=None):
    n = len(session)
    r = np.zeros(n, bool)
    r[0] = True
    r[1:] = session[1:] != session[:-1]
    if run is not None:
        r[1:] |= run[1:] != run[:-1]
    return r


def cusum_stream(u, reset, k):
    S = np.empty(len(u))
    s = 0.0
    for i in range(len(u)):
        s = 0.0 if reset[i] else s
        s = max(0.0, s + u[i] - k)
        S[i] = s
    return S


def pick_threshold_mc(stream, session, run, fa_per_hour, min_consec, ngrid=300):
    hours = len(stream) * STRIDE_S / 3600
    cand = np.unique(np.quantile(stream, np.linspace(0, 1, ngrid)))[::-1]
    cand = np.concatenate([[stream.max() * 1.01 + 1e-9], cand])
    h = float(cand[0])
    for c in cand:
        if len(event_list(stream, c, session, run, min_consec)) / hours > fa_per_hour:
            break
        h = float(c)
    return h, hours


def calibrate_cusum(score_cal, thr, session, fa_per_hour):
    u = np.minimum(score_cal / max(thr, 1e-9), UCAP)
    k = float(u.mean() + CUSUM_KSD * u.std())
    S = cusum_stream(u, reset_points(session), k)
    run0 = np.zeros(len(session), int)
    h, hours = pick_threshold_mc(S, session, run0, fa_per_hour, 1)
    hw, _ = pick_threshold_mc(S, session, run0, WARN_FA_FACTOR * fa_per_hour, 1)
    return dict(k=k, h=h, hw=min(hw, h), ucap=UCAP, cal_hours=float(hours))


def split(M):
    role = np.array([m["role"] for m in M])
    fault = np.array([m["fault"] for m in M])
    return role, fault


def _fit_models(X, terrain, feats):
    kind, grp = TM.SPECS["T3"]
    t3_cols = F.cols(*grp)
    t3 = TM.fit_terrain_model(X, terrain, t3_cols, "RF")
    est = dict(A0=A0Pooled().fit(X), A0c=A0Cond().fit(X, None), A1=CondGauss(feats, by_group=False).fit(X, None),
               A2=CondGauss(feats, by_group=True).fit(X, terrain))
    est["A3"] = est["A2"]
    return est, t3, t3_cols


def _score_models(est, t3, t3_cols, X, terrain_true):
    pred = np.array(t3.predict(X[:, t3_cols]), dtype=object)
    sc = dict(A0=est["A0"].score(X), A0c=est["A0c"].score(X, None), A1=est["A1"].score(X, None),
              A2=est["A2"].score(X, terrain_true), A3=est["A2"].score(X, pred))
    return sc, pred


def calib_groups(session, terrain, tr, n_folds):
    tr_sessions = sorted(set(session[tr]))
    if not n_folds or n_folds >= len(tr_sessions):
        return [{u} for u in tr_sessions]
    G = TM.session_folds(session, terrain, n_folds, mask=tr)
    return [set(session[G == g]) for g in sorted(set(G[tr]))]


def fit_all(X, M, drop_groups=(), calib="val+loso", log=print, n_folds=0):
    role, fault = split(M)
    terrain = np.array([m["terrain"] for m in M], dtype=object)
    session = np.array([m["session"] for m in M])
    run = np.array([m["run"] for m in M])
    if ((role == "train") & (fault != "none")).any() or ((role == "val") & (fault != "none")).any():
        sys.exit("train/val chỉ được chứa phiên khỏe (fault = none)")
    tr, va = role == "train", role == "val"
    if not tr.any() or not va.any() or not (role == "test").any():
        sys.exit(f"thiếu cửa sổ: train={tr.sum()} val={va.sum()} test={(role == 'test').sum()}")
    feats = [n for n in ALL_ANOM if all(n not in F.GROUPS[g] for g in drop_groups)]
    est, t3, t3_cols = _fit_models(X[tr], terrain[tr], feats)
    scores, pred_terrain = _score_models(est, t3, t3_cols, X, terrain)
    cal_mask = va.copy()
    cal_scores = {k: v.copy() for k, v in scores.items()}
    n_loso = 0
    if calib == "val+loso":
        tr_sessions = sorted(set(session[tr]))
        if len(tr_sessions) >= 3:
            for us in calib_groups(session, terrain, tr, n_folds):
                held = np.isin(session, list(us))
                rest = tr & ~held
                if len(set(terrain[rest])) < 2:
                    continue
                e2, t32, c2 = _fit_models(X[rest], terrain[rest], feats)
                sc2, _ = _score_models(e2, t32, c2, X[held], terrain[held])
                for k in cal_scores:
                    cal_scores[k][held] = sc2[k]
                cal_mask |= held
                n_loso += 1
    thr, hours = {}, {}
    for k in ("A0", "A0c", "A1", "A2", "A3"):
        thr[k], hours[k] = pick_threshold(cal_scores[k][cal_mask], session[cal_mask], run[cal_mask], FA_TARGET[0])
    s4 = lambda sc: np.maximum(sc["A3"] / max(thr["A3"], 1e-9), sc["A0"] / max(thr["A0"], 1e-9))
    scores["A4"] = s4(scores)
    cal_scores["A4"] = s4(cal_scores)
    thr["A4"], hours["A4"] = pick_threshold(cal_scores["A4"][cal_mask], session[cal_mask], run[cal_mask], FA_TARGET[0])
    cusum = calibrate_cusum(cal_scores["A3"][cal_mask], thr["A3"], session[cal_mask], FA_TARGET[0])
    return dict(scores=scores, thr=thr, val_hours=float(va.sum() * STRIDE_S / 3600), calib_hours=hours["A0"], n_loso_folds=n_loso,
                est=est, t3=t3, t3_cols=t3_cols, pred_terrain=pred_terrain, feats=feats, cusum=cusum)


FA_TARGET = [6.0]


def evaluate(X, M, fit, models=("A0", "A0c", "A1", "A2", "A3", "A4"), n_boot=300, log=print, seed=0):
    role, fault = split(M)
    session = np.array([m["session"] for m in M])
    run = np.array([m["run"] for m in M])
    terrain = np.array([m["terrain"] for m in M])
    te = role == "test"
    y = fault[te] != "none"
    if y.all():
        sys.exit("tập test cần ít nhất một phiên khỏe")
    has_fault = bool(y.any())
    ses_te, run_te = session[te], run[te]
    hours_h = (~y).sum() * STRIDE_S / 3600
    rep = dict(val_hours=fit["val_hours"], calib_hours=fit["calib_hours"], n_loso_folds=fit["n_loso_folds"],
               test_hours_healthy=hours_h, target_fa_per_hour=FA_TARGET[0], prevalence_test_windows=float(y.mean()),
               healthy_only_test=not has_fault, models={})
    faults = sorted(set(fault[te]) - {"none"})
    for k in models:
        s = fit["scores"][k][te]
        thr = fit["thr"][k]
        ev = event_list(s, thr, ses_te, run_te)
        ev_h = [e for e in ev if not y[e[0]]]
        d = dict(threshold=thr,
                 pr_auc=float(average_precision_score(y, s)) if has_fault else None,
                 auroc=float(roc_auc_score(y, s)) if has_fault else None,
                 fa_events=len(ev_h), fa_per_hour=len(ev_h) / hours_h,
                 fa_per_hour_ci95=poisson_ci(len(ev_h), hours_h),
                 frac_windows_over_thr=float(np.mean(s[~y] > thr)),
                 per_fault={})
        for f in faults:
            mf = (fault[te] == f)
            m = mf | ~y
            ss = sorted(set(ses_te[mf]))
            hit = {ses_te[i] for (i, _) in ev if mf[i]}
            d["per_fault"][f] = dict(auroc=float(roc_auc_score(mf[m], s[m])), pr_auc=float(average_precision_score(mf[m], s[m])),
                                     tpr_window=float(np.mean(s[mf] > thr)), session_recall=len(hit) / max(len(ss), 1), n_sessions=len(ss))
        rep["models"][k] = d
    if has_fault and "A3" in models and "A0" in models:
        rng = np.random.default_rng(seed)
        us = sorted(set(ses_te))
        idx = {u: np.nonzero(ses_te == u)[0] for u in us}
        diffs = []
        for _ in range(n_boot):
            ii = np.concatenate([idx[us[j]] for j in rng.choice(len(us), len(us))])
            if y[ii].all() or (~y[ii]).all():
                continue
            diffs.append(average_precision_score(y[ii], fit["scores"]["A3"][te][ii]) - average_precision_score(y[ii], fit["scores"]["A0"][te][ii]))
        rep["A3_minus_A0_prauc"] = dict(diff=rep["models"]["A3"]["pr_auc"] - rep["models"]["A0"]["pr_auc"],
                                       ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], n_boot=len(diffs))
    pt = fit["pred_terrain"][te]
    rep["terrain_absorption"] = {f: float(np.mean(pt[fault[te] == f] != terrain[te][fault[te] == f])) for f in ["none"] + faults}
    rep["A0b"] = a0b(M, role, fault, session)
    return rep


def a0b(M, role, fault, session):
    r = np.array([m.get("rint", np.nan) for m in M])
    if np.isnan(r).all():
        return None
    def per_session(mask):
        us = sorted(set(session[mask]))
        return {u: float(r[session == u][0]) for u in us if not np.isnan(r[session == u][0])}
    tr = per_session((role == "train"))
    va = per_session((role == "val"))
    if len(tr) < 3:
        return None
    v = np.array(list(tr.values()))
    mu, sg = float(np.median(v)), float(1.4826 * np.median(np.abs(v - np.median(v))) + 1e-3)
    zva = [abs(x - mu) / sg for x in va.values()] or [0.0]
    thr = max(3.0, max(zva))
    te_s = per_session(role == "test")
    fl = {u: str(fault[session == u][0]) for u in te_s}
    out = dict(mu_ohm=mu, sigma_ohm=sg, z_threshold=thr, per_fault={})
    for f in sorted(set(fl.values())):
        flagged = [abs(te_s[u] - mu) / sg > thr for u in te_s if fl[u] == f]
        out["per_fault"][f] = dict(flag_rate=float(np.mean(flagged)), n_sessions=len(flagged))
    return out


def ablation(X, M, calib="val+loso", log=print, n_folds=0):
    rows = {}
    base = fit_all(X, M, calib=calib, n_folds=n_folds)
    rows["A3 đầy đủ"] = evaluate(X, M, base, models=("A3",), n_boot=10)["models"]["A3"]
    rows["A2 (địa hình thật)"] = evaluate(X, M, base, models=("A2",), n_boot=10)["models"]["A2"]
    rows["A1 (không địa hình)"] = evaluate(X, M, base, models=("A1",), n_boot=10)["models"]["A1"]
    rows["A0c (6 đặc trưng, theo lệnh)"] = evaluate(X, M, base, models=("A0c",), n_boot=10)["models"]["A0c"]
    rows["A0 (6 đặc trưng, không ngữ cảnh)"] = evaluate(X, M, base, models=("A0",), n_boot=10)["models"]["A0"]
    for g in ("IMU_TIME", "IMU_FREQ", "MOTOR", "FUSION", "NUISANCE"):
        f = fit_all(X, M, drop_groups=(g,), calib=calib, n_folds=n_folds)
        rows[f"A3 bỏ {g}"] = evaluate(X, M, f, models=("A3",), n_boot=10)["models"]["A3"]
    for g in ("IMU_TIME+IMU_FREQ", "MOTOR"):
        gs = tuple(g.split("+")) if "+" in g else (g,)
        drop_others = [x for x in ("IMU_TIME", "IMU_FREQ", "MOTOR", "FUSION", "NUISANCE") if x not in gs]
        f = fit_all(X, M, drop_groups=tuple(drop_others), calib=calib, n_folds=n_folds)
        rows[f"A3 chỉ {g}"] = evaluate(X, M, f, models=("A3",), n_boot=10)["models"]["A3"]
    return rows


def print_report(r, abl=None, log=print):
    log("\n=== PHÁT HIỆN BẤT THƯỜNG: huấn luyện chỉ trên phiên khỏe, ngưỡng chọn trên val, đánh giá một lần trên test ===")
    log(f"giờ dữ liệu chọn ngưỡng = {r['calib_hours']:.3f} h (val {r['val_hours']:.3f} h + điểm ngoài mẫu của phiên train từ {r['n_loso_folds']} lần fit giữ lại theo phiên); "
        f"giờ khỏe trên test = {r['test_hours_healthy']:.3f} h; mục tiêu báo động giả = {r['target_fa_per_hour']}/h; "
        f"tỉ lệ cửa sổ lỗi trên test = {r['prevalence_test_windows']:.2f} (PR-AUC ngẫu nhiên = mức này)")
    if r["calib_hours"] * r["target_fa_per_hour"] < 5:
        log(f"CẢNH BÁO: {r['calib_hours']:.2f} h dữ liệu hiệu chuẩn chỉ cho kỳ vọng {r['calib_hours'] * r['target_fa_per_hour']:.1f} sự kiện báo giả ở mục tiêu: "
            "ngưỡng chọn trên đó rất nhiễu, và báo động giả/giờ trên test có khoảng tin cậy rộng. Thu thêm dữ liệu khỏe dài (không cần lỗi) để chọn ngưỡng.")
    faults = list(next(iter(r["models"].values()))["per_fault"])
    if r.get("healthy_only_test"):
        log("CHÚ Ý: tập test chỉ có phiên khỏe (không có phiên lỗi -> chỉ đo báo động giả trên dữ liệu khỏe, bỏ qua PR-AUC/AUROC/TPR).")
        log(f"{'mô hình':6s} {'ngưỡng':>8s} {'FA/h test [CI95]':>24s} {'vượt ngưỡng':>13s}")
        for k, d in r["models"].items():
            ci = d["fa_per_hour_ci95"]
            log(f"{k:6s} {d['threshold']:8.3f} {d['fa_per_hour']:7.1f} [{ci[0]:5.1f}, {ci[1]:6.1f}] {d.get('frac_windows_over_thr', 0.0):13.3f}")
    else:
        log(f"{'mô hình':6s} {'PR-AUC':>7s} {'AUROC':>6s} {'FA/h test [CI95]':>24s}   " + "  ".join(f"{f[:10]:>10s}" for f in faults) + "   (TPR cửa sổ / phiên bắt được)")
        for k, d in r["models"].items():
            ci = d["fa_per_hour_ci95"]
            log(f"{k:6s} {d['pr_auc']:7.3f} {d['auroc']:6.3f} {d['fa_per_hour']:7.1f} [{ci[0]:5.1f}, {ci[1]:6.1f}]   " +
                "  ".join(f"{d['per_fault'][f]['tpr_window']:.2f}/{d['per_fault'][f]['session_recall']:.2f}".rjust(10) for f in faults))
    if "A3_minus_A0_prauc" in r:
        d = r["A3_minus_A0_prauc"]
        log(f"PR-AUC A3 − A0 = {d['diff']:+.3f}  (95% bootstrap theo phiên [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}])"
            + ("   <- chứa 0: chưa kết luận được" if d["ci95"][0] <= 0 <= d["ci95"][1] else ""))
    log("lỗi bị hiểu nhầm thành địa hình khác (tỉ lệ cửa sổ T3 đoán sai địa hình; 'none' là mức nền): " + "  ".join(f"{k}={v:.2f}" for k, v in r["terrain_absorption"].items()))
    if r.get("A0b"):
        d = r["A0b"]
        log(f"A0b điện trở trong theo phiên (khỏe {d['mu_ohm']:.3f} ± {d['sigma_ohm']:.3f} Ω, ngưỡng z = {d['z_threshold']:.1f}): " +
            "  ".join(f"{f}: {v['flag_rate']:.2f} ({v['n_sessions']} phiên)" for f, v in d["per_fault"].items()))
    if abl:
        log("\nABLATION:")
        for k, d in abl.items():
            if d.get("pr_auc") is None:
                log(f"  {k:36s} FA/h = {d['fa_per_hour']:5.1f}  vượt ngưỡng = {d.get('frac_windows_over_thr', 0.0):.3f}")
            else:
                log(f"  {k:36s} PR-AUC = {d['pr_auc']:.3f}  FA/h = {d['fa_per_hour']:5.1f}  " + "  ".join(f"{f[:6]}={v['tpr_window']:.2f}" for f, v in d["per_fault"].items()))


def make_bundle(fit, fa_target):
    return dict(names=F.NAMES, t3=fit["t3"], t3_cols=fit["t3_cols"], cond=fit["est"]["A3"].params(), a0=fit["est"]["A0"].params(), thr=fit["thr"],
                classes=[str(c) for c in fit["t3"].classes_], val_hours=fit["val_hours"], calib_hours=fit["calib_hours"], fa_target=fa_target, feats=fit["feats"], cusum=fit["cusum"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--fa-per-hour", type=float, default=6.0)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--calib", choices=("val", "val+loso"), default="val+loso")
    ap.add_argument("--folds", type=int, default=0, help="0 = LOSO các phiên train khi hiệu chuẩn; k > 0 = k nhóm theo phiên (nhanh hơn)")
    ap.add_argument("--save", default=None, help="ghi bộ mô hình triển khai (pickle, chỉ mở tệp do chính bạn tạo)")
    ap.add_argument("--out", default="anomaly_report.json")
    a = ap.parse_args()
    FA_TARGET[0] = a.fa_per_hour
    X, M = F.load_dataset(a.dataset)
    fit = fit_all(X, M, calib=a.calib, n_folds=a.folds)
    rep = evaluate(X, M, fit)
    abl = ablation(X, M, calib=a.calib, n_folds=a.folds) if a.ablation else None
    print_report(rep, abl)
    rep["ablation"] = abl
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nđã ghi {a.out}")
    if a.save:
        with open(a.save, "wb") as f:
            pickle.dump(make_bundle(fit, a.fa_per_hour), f)
        print(f"đã ghi {a.save}")


if __name__ == "__main__":
    main()
