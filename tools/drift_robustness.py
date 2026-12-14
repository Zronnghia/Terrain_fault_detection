#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anomaly_models as AM
import benchmark_anomaly as BA
import features as F

SCENARIOS = {
    "friction": {"tq_mean_l": +1, "tq_mean_r": +1, "i_l": +1, "i_r": +1, "e_l": +1, "e_r": +1},
    "battery": {"vbus": -1, "omega_l": -1, "omega_r": -1},
    "imu_bias": {"acc_mean_x": +1, "acc_mean_y": +1},
}
DELTAS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)


def drift(X, sig, scenario, delta):
    Xd = X.copy()
    for name, sgn in SCENARIOS[scenario].items():
        j = F.IDX[name]
        Xd[:, j] = Xd[:, j] + sgn * delta * sig[j]
    if scenario == "friction":
        Xd[:, F.IDX["tq_asym"]] = Xd[:, F.IDX["tq_mean_l"]] - Xd[:, F.IDX["tq_mean_r"]]
    return Xd


def run(X, M, dets, n_folds=10, log=print):
    fit = BA.fit_benchmark(X, M, dets, n_folds=n_folds, log=log)
    role, fault = AM.split(M)
    session = np.array([m["session"] for m in M])
    run_ = np.array([m["run"] for m in M])
    terrain = np.array([m["terrain"] for m in M], dtype=object)
    tr, te = role == "train", role == "test"
    sig = X[tr].std(0) + 1e-12
    h = te & (fault == "none")
    f = te & (fault != "none")
    hours = h.sum() * AM.STRIDE_S / 3600
    out = dict(deltas=list(DELTAS), healthy_test_hours=float(hours), thresholds={d: float(fit["thr"][d]) for d in dets}, scenarios={})
    for sc in SCENARIOS:
        res = {d: dict(fa_per_hour=[], tpr_fault=[], terrain_acc=[]) for d in dets}
        for dl in DELTAS:
            Xd = drift(X[te], sig, sc, dl)
            s, pred = BA._score(fit["est"], fit["t3"], fit["t3_cols"], Xd, terrain[te], dets, session[te])
            hm, fm = h[te], f[te]
            for d in dets:
                ev = AM.event_list(s[d][hm], fit["thr"][d], session[te][hm], run_[te][hm])
                res[d]["fa_per_hour"].append(len(ev) / hours)
                res[d]["tpr_fault"].append(float(np.mean(s[d][fm] > fit["thr"][d])))
                res[d]["terrain_acc"].append(float(np.mean(pred[hm] == terrain[te][hm])))
        out["scenarios"][sc] = res
        log(f"\n[trôi {sc}: {', '.join(SCENARIOS[sc])}]  delta (đơn vị sigma train) = " + "  ".join(f"{x:5.2f}" for x in DELTAS))
        for d in dets:
            log(f"  {d:6s} FA/h khoẻ   " + "  ".join(f"{x:5.1f}" for x in res[d]["fa_per_hour"]))
            log(f"  {'':6s} TPR lỗi     " + "  ".join(f"{x:5.2f}" for x in res[d]["tpr_fault"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--detectors", nargs="+", default=["A0", "A0c", "A1", "A3", "A3-AD"], choices=BA.ALL_DETECTORS)
    ap.add_argument("--fa-per-hour", type=float, default=6.0)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--out", default="drift.json")
    a = ap.parse_args()
    AM.FA_TARGET[0] = a.fa_per_hour
    X, M = F.load_dataset(a.dataset)
    rep = run(X, M, list(a.detectors), a.folds)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nđã ghi {a.out}")


if __name__ == "__main__":
    main()
