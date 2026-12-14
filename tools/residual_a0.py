#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import motor_model as mm
import trnlog

WIN_S, STRIDE_S, SETTLE_S = 1.0, 0.5, 0.4


def residuals(sess, params):
    out = {}
    for w in ("l", "r"):
        sig = mm.wheel_signal_set(sess, w, params)
        pred = mm.predict_supply_current(sig["duty"], sig["vbus"], sig["omega"], params["wheels"][w])
        wp = params["wheels"][w]
        if "J" not in wp or not np.isfinite(wp["J"]):
            sys.exit(f"motor_params.json thiếu J, b, tc của bánh {w}: cần đoạn thả trôi và động học trong dữ liệu hiệu chuẩn")
        tq = np.zeros(len(sig["t"]))
        d = sig["duty"]
        ok = np.abs(d) >= 0.1
        tq[ok] = mm.load_torque_estimate(d[ok], sig["i"][ok], sig["omega"][ok], sig["alpha"][ok], wp)
        out[w] = dict(e=sig["i"] - pred, tq=tq, valid=sig["valid"], omega=sig["omega"], duty=sig["duty"])
    return out


def make_windows(sess, params, min_duty=0.2, win_s=WIN_S, stride_s=STRIDE_S, settle_s=SETTLE_S):
    s = sess.slow
    res = residuals(sess, params)
    dt = float(np.median(np.diff(s["t"])))
    nw, ns, nset = int(round(win_s / dt)), int(round(stride_s / dt)), int(round(settle_s / dt))
    key = s["pwm_l"].astype(np.int64) * 100003 + s["pwm_r"].astype(np.int64)
    wins = []
    for run_id, (i0, i1) in enumerate(trnlog.constant_runs(key)):
        if s["coast_l"][i0] or s["coast_r"][i0]:
            continue
        if min(abs(s["duty_l"][i0]), abs(s["duty_r"][i0])) < min_duty:
            continue
        for a in range(i0 + nset, i1 - nw + 1, ns):
            b = a + nw
            ok = res["l"]["valid"][a:b].mean() >= 0.95 and res["r"]["valid"][a:b].mean() >= 0.95
            if not ok:
                continue
            el = float(np.mean(res["l"]["e"][a:b])) * 1e3
            er = float(np.mean(res["r"]["e"][a:b])) * 1e3
            tl = float(np.mean(res["l"]["tq"][a:b])) * 1e3
            tr = float(np.mean(res["r"]["tq"][a:b])) * 1e3
            wins.append(dict(run=run_id, t0=float(s["t"][a]), el=el, er=er, asym=el - er, tl=tl, tr=tr, tasym=tl - tr,
                             duty_l=float(s["duty_l"][i0]), duty_r=float(s["duty_r"][i0]),
                             w_l=float(np.mean(res["l"]["omega"][a:b])), w_r=float(np.mean(res["r"]["omega"][a:b]))))
    return wins


def internal_resistance(sess, params):
    s = sess.slow
    tau = params["wheels"]["l"]["lag_ms"] * 1e-3
    t = s["t"]
    i_tot = mm.align(t, s["i_l"], tau) + mm.align(t, s["i_r"], tau)
    v = 0.5 * (mm.align(t, s["v_l"], tau) + mm.align(t, s["v_r"], tau))
    m = ~(s["coast_l"] | s["coast_r"]) & ~s["read_error"] & ((np.abs(s["duty_l"]) > 0.1) | (np.abs(s["duty_r"]) > 0.1))
    if m.sum() < 400 or np.ptp(i_tot[m]) < 0.15:
        return None
    from identify_motor import robust_lstsq
    beta, _ = robust_lstsq(np.stack([i_tot[m], np.ones(m.sum())], 1), v[m])
    return float(-beta[0])


def robust_stats(x):
    med = float(np.median(x))
    return med, 1.4826 * float(np.median(np.abs(x - med))) + 1e-9


FEATS = ("tl", "tr", "tasym", "el", "er", "asym")


def score_windows(wins, stats):
    return np.array([max(abs(w[k] - stats[k][0]) / stats[k][1] for k in FEATS) for w in wins])


def count_events(scores, runs, session_ids, thr, min_consec=2):
    n, i = 0, 0
    over = scores > thr
    while i < len(scores):
        if over[i]:
            j = i
            while j + 1 < len(scores) and over[j + 1] and runs[j + 1] == runs[i] and session_ids[j + 1] == session_ids[i]:
                j += 1
            if j - i + 1 >= min_consec:
                n += 1
            i = j + 1
        else:
            i += 1
    return n


def load_windows(rows, params):
    allw = []
    sessions = []
    for r in rows:
        s = trnlog.load_session(r["path"])
        sessions.append(s)
        for w in make_windows(s, params):
            w.update(session=r["session_id"], terrain=r["terrain"], fault=r["fault"], role=r["role"])
            allw.append(w)
    return allw


def run(manifest_path, params_path, fa_per_hour=6.0, log=print):
    rows = trnlog.read_manifest(manifest_path)
    params = mm.load_params(params_path)
    for r in rows:
        if r["role"] in ("train", "val") and r["fault"] != "none":
            sys.exit(f"phiên {r['session_id']}: role={r['role']} nhưng fault={r['fault']}: tập train/val chỉ được chứa phiên khỏe")
    allw = load_windows(rows, params)
    rint = {}
    for r in rows:
        rint[r["session_id"]] = (r["fault"], internal_resistance(trnlog.load_session(r["path"]), params))
    by = lambda role: [w for w in allw if w["role"] == role]
    tr, va, te = by("train"), by("val"), by("test")
    if not tr or not va or not te:
        sys.exit(f"thiếu cửa sổ: train={len(tr)} val={len(va)} test={len(te)}. Kiểm tra manifest và đoạn lệnh PWM không đổi")
    stats = {k: robust_stats(np.array([w[k] for w in tr])) for k in FEATS}

    def arr(ws):
        return (score_windows(ws, stats), np.array([w["run"] for w in ws]), np.array([hash(w["session"]) for w in ws]))

    sv, rv, iv = arr(va)
    hours_val = len(va) * STRIDE_S / 3600
    cand = np.unique(np.concatenate([np.quantile(sv, np.linspace(0.0, 1, 401)), [sv.max() * 1.01]]))[::-1]
    thr = float(cand[0])
    for c in cand:
        if count_events(sv, rv, iv, c) / hours_val > fa_per_hour:
            break
        thr = float(c)
    fa_val = count_events(sv, rv, iv, thr) / hours_val

    st, rt, it = arr(te)
    y = np.array([w["fault"] != "none" for w in te])
    healthy = ~y
    report = dict(stats={k: dict(mu=v[0], sigma=v[1]) for k, v in stats.items()}, threshold=thr,
                  n_windows=dict(train=len(tr), val=len(va), test=len(te)), val_hours=hours_val,
                  val_false_alarms_per_hour=fa_val, target_fa_per_hour=fa_per_hour, per_fault={}, per_terrain_healthy={})
    hours_h = healthy.sum() * STRIDE_S / 3600
    report["test_false_alarms_per_hour"] = (count_events(st[healthy], rt[healthy], it[healthy], thr) / hours_h) if hours_h > 0 else None
    if y.any() and healthy.any():
        report["auroc_all"] = float(roc_auc_score(y, st))
        report["pr_auc_all"] = float(average_precision_score(y, st))
    faults = sorted({w["fault"] for w in te} - {"none"})
    for f in faults:
        m = np.array([(w["fault"] == f) or (w["fault"] == "none") for w in te])
        yf = np.array([w["fault"] == f for w in te])[m]
        d = dict(n_fault_windows=int(yf.sum()))
        if yf.any() and (~yf).any():
            d["auroc"] = float(roc_auc_score(yf, st[m]))
            d["pr_auc"] = float(average_precision_score(yf, st[m]))
            d["tpr_at_thr"] = float(np.mean(st[m][yf] > thr))
        report["per_fault"][f] = d
    for terr in sorted({w["terrain"] for w in te if w["fault"] == "none"}):
        m = np.array([(w["terrain"] == terr) and (w["fault"] == "none") for w in te])
        h = m.sum() * STRIDE_S / 3600
        report["per_terrain_healthy"][terr] = dict(
            n=int(m.sum()), mean_tl_mNm=float(np.mean([w["tl"] for w, k in zip(te, m) if k])),
            mean_el_mA=float(np.mean([w["el"] for w, k in zip(te, m) if k])),
            fa_per_hour=(count_events(st[m], rt[m], it[m], thr) / h) if h > 0 else None,
            frac_windows_over_thr=float(np.mean(st[m] > thr)))
    groups = {}
    for fault, rv in rint.values():
        if rv is not None:
            groups.setdefault(fault, []).append(rv)
    report["internal_resistance_ohm_by_fault"] = {k: dict(mean=float(np.mean(v)), std=float(np.std(v)), n=len(v)) for k, v in groups.items()}
    print_report(report, log)
    return report


def print_report(r, log=print):
    log("\n=== BASELINE A0 (phần dư mô hình vật lý, không biết địa hình) ===")
    log(f"cửa sổ: {r['n_windows']}   ngưỡng = {r['threshold']:.2f} (z)   báo động giả/giờ trên val = {r['val_false_alarms_per_hour']:.1f} "
        f"(mục tiêu {r['target_fa_per_hour']})   trên test khỏe = {r['test_false_alarms_per_hour']}")
    if "auroc_all" in r:
        log(f"gộp mọi lỗi: AUROC = {r['auroc_all']:.3f}  PR-AUC = {r['pr_auc_all']:.3f}")
    for f, d in r["per_fault"].items():
        if "auroc" in d:
            log(f"  {f:16s} AUROC = {d['auroc']:.3f}  PR-AUC = {d['pr_auc']:.3f}  TPR@ngưỡng = {d['tpr_at_thr']:.2f}  (n lỗi = {d['n_fault_windows']})")
    log("điện trở trong nguồn ước lượng theo phiên (A0b, bắt lỗi pin yếu mà phần dư dòng bỏ sót):")
    for k, d in r["internal_resistance_ohm_by_fault"].items():
        log(f"  {k:16s} {d['mean']:.3f} ± {d['std']:.3f} ohm  (n = {d['n']} phiên)")
    log("khỏe theo địa hình (A0 không biết địa hình, nên chênh lệch ở đây là điểm yếu của nó):")
    for t, d in r["per_terrain_healthy"].items():
        log(f"  {t:16s} mô-men cản L = {d['mean_tl_mNm']:+.1f} mN.m   e_L = {d['mean_el_mA']:+.1f} mA   tỉ lệ cửa sổ vượt ngưỡng = {d['frac_windows_over_thr']:.2%}   báo động giả/giờ = {d['fa_per_hour']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--params", required=True)
    ap.add_argument("--fa-per-hour", type=float, default=6.0)
    ap.add_argument("--out", default="a0_report.json")
    a = ap.parse_args()
    rep = run(a.manifest, a.params, a.fa_per_hour)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    print(f"\nđã ghi {a.out}")


if __name__ == "__main__":
    main()
