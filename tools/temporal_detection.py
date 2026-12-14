#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import numpy as np

import anomaly_models as AM
import benchmark_anomaly as BA
import features as F

UCAP, EWMA_LAMBDA, CUSUM_KSD = AM.UCAP, 0.2, AM.CUSUM_KSD
FA_SWEEP = (1.0, 3.0, 6.0, 12.0, 30.0)
RULES = ["P2", "P3", "P4", "CUSUM", "EWMA"]


def _reset_points(session, run):
    return AM.reset_points(session, run)


cusum_stream = AM.cusum_stream


def ewma_stream(u, reset, lam=EWMA_LAMBDA):
    E = np.empty(len(u))
    e = 0.0
    for i in range(len(u)):
        e = u[i] if reset[i] else lam * u[i] + (1 - lam) * e
        E[i] = e
    return E


pick_h = AM.pick_threshold_mc


def _first_alarm_delay(events, idx_session, offset):
    if not events:
        return None
    first = min(a + offset for a, _ in events)
    return float(first) * AM.STRIDE_S


def evaluate_temporal(X, M, fit, dets, fa_per_hour=6.0, log=print):
    role, fault = AM.split(M)
    session = np.array([m["session"] for m in M])
    run = np.array([m["run"] for m in M])
    cal_mask = fit["cal_mask"]
    te = role == "test"
    reset = _reset_points(session, np.zeros_like(run))
    run0 = np.zeros_like(run)
    seg = AM.reset_points(session, run)
    seg_len = np.diff(np.r_[np.nonzero(seg)[0], len(seg)])
    max_seg = int(seg_len.max())
    out = {}
    for d in dets:
        sc, cal, thr = fit["scores"][d], fit["cal_scores"][d], fit["thr"][d]
        u_all = np.minimum(sc / max(thr, 1e-9), UCAP)
        u_cal = np.minimum(cal / max(thr, 1e-9), UCAP)
        k = float(u_cal[cal_mask].mean() + CUSUM_KSD * u_cal[cal_mask].std())
        streams = {"CUSUM": (cusum_stream(u_all, reset, k), cusum_stream(u_cal, reset, k), 1),
                   "EWMA": (ewma_stream(u_all, reset), ewma_stream(u_cal, reset), 1)}
        rules = {}
        for name, mc in (("P2", 2), ("P3", 3), ("P4", 4)):
            streams[name] = (sc, cal, mc)
        active = [n for n in RULES if not (n.startswith("P") and streams[n][2] > max_seg)]
        for name in active:
            s_te, s_cal, mc = streams[name]
            rr = run if name.startswith("P") else run0
            h, hours = pick_h(s_cal[cal_mask], session[cal_mask], rr[cal_mask], fa_per_hour, mc)
            rules[name] = dict(h=h, mc=mc, cal_hours=hours, stream=s_te, run=rr)
        healthy = te & (fault == "none")
        fsess = sorted(set(session[te & (fault != "none")]))
        res = {}
        for name in RULES:
            if name not in active:
                res[name] = dict(applicable=False, note=f"đoạn lệnh dài tối đa {max_seg} cửa sổ < {streams[name][2]}: quy tắc không thể báo",
                                 threshold=None, fa_per_hour=None, fa_ci95=None, session_recall=None, median_delay_s=None, recall_by_fault={})
        for name, r in rules.items():
            hh = healthy
            hours = hh.sum() * AM.STRIDE_S / 3600
            ev = AM.event_list(r["stream"][hh], r["h"], session[hh], r["run"][hh], r["mc"])
            det, delays, by_fault = 0, [], {}
            for u in fsess:
                m = te & (session == u)
                e = AM.event_list(r["stream"][m], r["h"], session[m], r["run"][m], r["mc"])
                f = fault[m][0]
                hit = bool(e)
                by_fault.setdefault(f, []).append(hit)
                if hit:
                    det += 1
                    delays.append(_first_alarm_delay(e, None, r["mc"] - 1))
            res[name] = dict(applicable=True, threshold=r["h"], fa_per_hour=len(ev) / hours, fa_ci95=AM.poisson_ci(len(ev), hours), healthy_hours=float(hours),
                             session_recall=det / max(len(fsess), 1), n_fault_sessions=len(fsess),
                             median_delay_s=float(np.median(delays)) if delays else None,
                             recall_by_fault={f: float(np.mean(v)) for f, v in by_fault.items()})
        cs = rules["CUSUM"]["stream"]
        h_a = rules["CUSUM"]["h"]
        h_w, _ = pick_h(streams["CUSUM"][1][cal_mask], session[cal_mask], run0[cal_mask], 10 * fa_per_hour, 1)
        h_w = min(h_w, h_a)
        lead, det_w = [], []
        for u in fsess:
            m = te & (session == u)
            ew = AM.event_list(cs[m], h_w, session[m], run0[m], 1)
            ea = AM.event_list(cs[m], h_a, session[m], run0[m], 1)
            det_w.append(bool(ew))
            if ew and ea:
                lead.append(_first_alarm_delay(ea, None, 0) - _first_alarm_delay(ew, None, 0))
        hh = healthy
        hours = hh.sum() * AM.STRIDE_S / 3600
        ew_h = AM.event_list(cs[hh], h_w, session[hh], run0[hh], 1)
        res["TIER"] = dict(warn_threshold=h_w, alarm_threshold=h_a, warn_fa_per_hour=len(ew_h) / hours, warn_session_recall=float(np.mean(det_w)),
                           alarm=res["CUSUM"], median_lead_s=float(np.median(lead)) if lead else None)
        sweep = {}
        for tgt in FA_SWEEP:
            row = {}
            for name in active:
                s_te, s_cal, mc = streams[name]
                rr = run if name.startswith("P") else run0
                h, _ = pick_h(s_cal[cal_mask], session[cal_mask], rr[cal_mask], tgt, mc)
                hit = [bool(AM.event_list(s_te[te & (session == u)], h, session[te & (session == u)], rr[te & (session == u)], mc)) for u in fsess]
                row[name] = float(np.mean(hit))
            sweep[f"{tgt:g}"] = row
        res["SWEEP_recall_by_fa_target"] = sweep
        res["max_windows_per_segment"] = max_seg
        out[d] = res
    return out


def print_report(r, log=print):
    log("\n=== QUY TẮC QUYẾT ĐỊNH THEO THỜI GIAN (mục tiêu báo động giả %.1f/h trên dữ liệu hiệu chuẩn) ===" % AM.FA_TARGET[0])
    for d, res in r.items():
        log(f"\n[{d}]  {'quy tắc':8s} {'FA/h test':>10s} {'CI95':>14s} {'phiên lỗi phát hiện':>20s} {'trễ trung vị (s)':>17s}")
        for name in RULES:
            x = res[name]
            if not x.get("applicable", True):
                log(f"      {name:8s} không áp dụng: {x['note']}")
                continue
            dl = "-" if x["median_delay_s"] is None else f"{x['median_delay_s']:.1f}"
            log(f"      {name:8s} {x['fa_per_hour']:10.1f} [{x['fa_ci95'][0]:5.1f},{x['fa_ci95'][1]:6.1f}] {x['session_recall']:20.2f} {dl:>17s}")
        sw = res["SWEEP_recall_by_fa_target"]
        log("      thu hồi theo mục tiêu FA/h (hiệu chuẩn):  " + "  ".join(f"{k:>5s}" for k in sw))
        for name in RULES:
            if name in next(iter(sw.values())):
                log(f"      {name:8s}                             " + "  ".join(f"{sw[k][name]:5.2f}" for k in sw))
        t = res["TIER"]
        lead = "-" if t["median_lead_s"] is None else f"{t['median_lead_s']:.1f}"
        log(f"      TIER     cảnh báo: FA/h {t['warn_fa_per_hour']:.1f}, phát hiện {t['warn_session_recall']:.2f}; hai ngưỡng CUSUM; cảnh báo đến sớm hơn báo động {lead} s (trung vị)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--fa-per-hour", type=float, default=6.0)
    ap.add_argument("--detectors", nargs="+", default=["A3", "A3-AD", "MAH"], choices=BA.ALL_DETECTORS)
    ap.add_argument("--folds", type=int, default=0, help="0 = LOSO các phiên train khi hiệu chuẩn; k > 0 = k nhóm theo phiên")
    ap.add_argument("--out", default="temporal.json")
    a = ap.parse_args()
    AM.FA_TARGET[0] = a.fa_per_hour
    X, M = F.load_dataset(a.dataset)
    dets = list(a.detectors)
    fit = BA.fit_benchmark(X, M, dets, n_folds=a.folds)
    rep = evaluate_temporal(X, M, fit, dets, a.fa_per_hour)
    print_report(rep)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nđã ghi {a.out}")


if __name__ == "__main__":
    main()
