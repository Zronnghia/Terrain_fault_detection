#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anomaly_models as AM
import features as F

ROOT = os.path.abspath(os.path.join(HERE, ".."))


def python_side(bundle, X):
    rf, cols = bundle["t3"], bundle["t3_cols"]
    P = rf.predict_proba(X[:, cols].astype(np.float32))
    pred = np.array(rf.classes_)[P.argmax(1)]
    cg = AM.CondGauss(bundle["cond"]["feats"], by_group=True)
    cg.model = {g: (np.array(d["beta"]), np.array(d["sigma"])) for g, d in bundle["cond"]["model"].items()}
    a3 = cg.score(X, pred.astype(object))
    a0m = AM.A0Pooled()
    a0m.mu, a0m.sig = np.array(bundle["a0"]["mu"]), np.array(bundle["a0"]["sigma"])
    a0 = a0m.score(X)
    a4 = np.maximum(a3 / bundle["thr"]["A3"], a0 / bundle["thr"]["A0"])
    return P, P.argmax(1), a3, a0, a4


def verify(bundle_path, dataset, header=None, n_max=None, log=print):
    gxx = shutil.which("g++")
    if not gxx:
        log("bỏ qua: không có g++")
        return dict(skipped="không có g++")
    bundle = pickle.load(open(bundle_path, "rb"))
    X, M = F.load_dataset(dataset)
    if n_max:
        X, M = X[:n_max], M[:n_max]
    ses = np.array([m["session"] for m in M])
    header = os.path.abspath(header or os.path.join(ROOT, "inference", "lib", "model_data.h"))
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "lib")); os.makedirs(os.path.join(td, "test"))
        for fn in ("trn_engine.cpp", "trn_engine.h"):
            shutil.copy(os.path.join(ROOT, "inference", "lib", fn), os.path.join(td, "lib", fn))
        shutil.copy(header, os.path.join(td, "lib", "model_data.h"))
        src = os.path.join(td, "test", "host_check.cpp")
        shutil.copy(os.path.join(ROOT, "tests", "cpp", "host_check.cpp"), src)
        exe = os.path.join(td, "host_check")
        cmd = [gxx, "-std=gnu++17", "-O2", src, "-o", exe, "-lm"]
        subprocess.run(cmd, check=True)
        lines = []
        for i, row in enumerate(X):
            if i == 0 or ses[i] != ses[i - 1]:
                lines.append("R")
            lines.append(",".join(repr(float(np.float32(v))) for v in row))
        inp = "\n".join(lines) + "\n"
        r = subprocess.run([exe], input=inp, capture_output=True, text=True, check=True)
    C = np.array([[float(v) for v in ln.split(",")] for ln in r.stdout.strip().splitlines()])
    K = len(bundle["classes"])
    c_cls, c_P, c_a3, c_a0, c_a4 = C[:, 0].astype(int), C[:, 1:1 + K], C[:, 1 + K], C[:, 2 + K], C[:, 3 + K]
    c_cs, c_alarm, c_warn = C[:, 4 + K], C[:, 5 + K].astype(bool), C[:, 6 + K].astype(bool)
    Xf = X.astype(np.float32).astype(np.float64)
    P, p_cls, a3, a0, a4 = python_side(bundle, Xf)
    rel = lambda a, b: np.abs(a - b) / np.maximum(np.abs(b), 1e-6)
    thr = bundle["thr"]
    cu = bundle["cusum"]
    p_cs = AM.cusum_stream(np.minimum(a3 / thr["A3"], cu["ucap"]), AM.reset_points(ses), cu["k"])
    res = dict(n=int(len(X)), class_agreement=float(np.mean(c_cls == p_cls)), prob_max_abs_diff=float(np.abs(c_P - P).max()),
               a3_max_rel_diff=float(rel(c_a3, a3).max()), a0_max_rel_diff=float(rel(c_a0, a0).max()), a4_max_rel_diff=float(rel(c_a4, a4).max()),
               over_a3_agreement=float(np.mean((c_a3 > thr["A3"]) == (a3 > thr["A3"]))),
               over_a4_agreement=float(np.mean((c_a4 > thr["A4"]) == (a4 > thr["A4"]))),
               cusum_max_abs_diff=float(np.abs(c_cs - p_cs).max()),
               alarm_cusum_agreement=float(np.mean(c_alarm == (p_cs > cu["h"]))),
               warn_cusum_agreement=float(np.mean(c_warn == (p_cs > cu["hw"]))),
               cusum_params=dict(k=cu["k"], h=cu["h"], hw=cu["hw"], ucap=cu["ucap"]))
    res["cusum_deployed_test"] = deployed_cusum_metrics(c_cs, M, cu)
    ok = (res["class_agreement"] > 0.999 and res["prob_max_abs_diff"] < 1e-4 and res["a3_max_rel_diff"] < 1e-3 and res["over_a3_agreement"] > 0.999 and res["over_a4_agreement"] > 0.999
          and res["alarm_cusum_agreement"] > 0.999 and res["cusum_max_abs_diff"] < 1e-2)
    res["pass"] = bool(ok)
    log(f"khớp C++/Python trên {res['n']} cửa sổ: địa hình {res['class_agreement']:.4%}, |Δp| max {res['prob_max_abs_diff']:.2e}, "
        f"Δ tương đối A3 {res['a3_max_rel_diff']:.2e} / A0 {res['a0_max_rel_diff']:.2e} / A4 {res['a4_max_rel_diff']:.2e}, "
        f"quyết định vượt ngưỡng A3 {res['over_a3_agreement']:.4%}, A4 {res['over_a4_agreement']:.4%}, "
        f"CUSUM |Δ| max {res['cusum_max_abs_diff']:.1e}, cờ báo động CUSUM {res['alarm_cusum_agreement']:.4%} -> {'ĐẠT' if ok else 'KHÔNG ĐẠT'}")
    d = res["cusum_deployed_test"]
    if d and d["alarm"]["session_recall"] is not None:
        for name in ("alarm", "warn"):
            x = d[name]
            log(f"  CUSUM đã xuất, {'BÁO ĐỘNG (chính)' if name == 'alarm' else 'cảnh báo'} h = {x['h']:.2f}: test khỏe {x['fa_per_hour']:.1f} lần/giờ "
                f"[CI95 {x['fa_ci95'][0]:.1f}; {x['fa_ci95'][1]:.1f}], phiên lỗi được báo {x['session_recall']:.2f} ("
                + ", ".join(f"{f} {v:.2f}" for f, v in x["recall_by_fault"].items()) + f"), trễ trung vị {x['median_delay_s']} s")
    return res


def deployed_cusum_metrics(S, M, cu):
    role = np.array([m["role"] for m in M])
    fault = np.array([m["fault"] for m in M])
    ses = np.array([m["session"] for m in M])
    te = role == "test"
    h_ = te & (fault == "none")
    if not h_.any():
        return None
    hours = h_.sum() * AM.STRIDE_S / 3600
    z = np.zeros(len(M), int)
    out = {}
    for name, H in (("alarm", cu["h"]), ("warn", cu["hw"])):
        ev = AM.event_list(S[h_], H, ses[h_], z[h_], 1)
        by, delays = {}, []
        for u in sorted(set(ses[te & (fault != "none")])):
            m = ses == u
            e = AM.event_list(S[m], H, ses[m], z[m], 1)
            by.setdefault(str(fault[m][0]), []).append(bool(e))
            if e:
                delays.append(e[0][0] * AM.STRIDE_S)
        allv = [x for v in by.values() for x in v]
        out[name] = dict(h=float(H), fa_per_hour=len(ev) / hours, fa_ci95=[float(x) for x in AM.poisson_ci(len(ev), hours)], healthy_hours=float(hours),
                         session_recall=float(np.mean(allv)) if allv else None, recall_by_fault={f: float(np.mean(v)) for f, v in by.items()},
                         median_delay_s=float(np.median(delays)) if delays else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--header", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = verify(a.bundle, a.dataset, a.header, a.n)
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    sys.exit(0 if res.get("pass", True) else 1)


if __name__ == "__main__":
    main()
