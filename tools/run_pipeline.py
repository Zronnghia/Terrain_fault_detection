#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import anomaly_models as AM
import check_manifest as CM
import features as F
import terrain_models as TM


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def jdump(obj, path):
    json.dump(obj, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o)))


def step(log, name):
    log(f"\n{'=' * 100}\n[{time.strftime('%H:%M:%S')}] {name}\n{'=' * 100}")
    return time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data"), help="thư mục chứa dataset.csv (+ motor_params.json, geometry.json)")
    ap.add_argument("--out", default=os.path.join(ROOT, "out"))
    ap.add_argument("--manifest", default=None, help="nếu có: dựng lại <data>/dataset.csv từ manifest + log .bin trước (bản cũ được giữ ở dataset.csv.bak)")
    ap.add_argument("--params", default=None, help="motor_params.json (mặc định <data>/motor_params.json)")
    ap.add_argument("--geometry", default=None, help="geometry.json (mặc định <data>/geometry.json)")
    ap.add_argument("--fa-per-hour", type=float, default=6.0)
    ap.add_argument("--perm", type=int, default=10, help="số lần hoán vị nhãn (đối chứng rò rỉ)")
    ap.add_argument("--terrain-folds", type=int, default=10, help="0 = LOSO đúng nghĩa (chậm với hàng trăm phiên)")
    ap.add_argument("--calib-folds", type=int, default=0, help="nhóm phiên train cho điểm hiệu chuẩn của mô hình TRIỂN KHAI; 0 = LOSO")
    ap.add_argument("--bench-folds", type=int, default=10, help="như trên nhưng cho benchmark/ablation (nặng)")
    ap.add_argument("--quick", action="store_true", help="bỏ benchmark_terrain và benchmark_anomaly đầy đủ")
    ap.add_argument("--no-export", action="store_true", help="không ghi đè inference/lib/model_data.h")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    log = Tee(os.path.join(a.out, "train_log.txt"))
    T0 = time.time()
    AM.FA_TARGET[0] = a.fa_per_hour
    params_p = a.params or os.path.join(a.data, "motor_params.json")
    geom_p = a.geometry or os.path.join(a.data, "geometry.json")
    timings = {}

    if a.manifest:
        t = step(log, "0. Dựng dataset từ manifest + log .bin")
        X, M = F.build_dataset(a.manifest, params_p, geom_p if os.path.isfile(geom_p) else None, log=log)
        old = os.path.join(a.data, F.DATASET_CSV)
        if os.path.isfile(old):
            shutil.copy2(old, old + ".bak")
            log(f"giữ bản dataset cũ ở {old}.bak")
        log(f"đã ghi {F.save_dataset(a.data, X, M)}")
        timings["build"] = time.time() - t

    t = step(log, "1. Kiểm tra dataset")
    err, warn, summ = CM.audit_dataset(a.data)
    CM.report(err, warn, summ, strict=False, log=log)
    jdump(dict(errors=err, warnings=warn, summary=summ), os.path.join(a.out, "dataset_audit.json"))
    if err:
        sys.exit("dataset có lỗi: dừng (xem dataset_audit.json)")
    X, M = F.load_dataset(a.data)
    log(f"{X.shape[0]} cửa sổ x {X.shape[1]} đặc trưng, {len({m['session'] for m in M})} phiên")
    timings["audit"] = time.time() - t

    t = step(log, f"2. Phân loại địa hình T0-T3 ({a.terrain_folds or 'LOSO'} nếp theo phiên, {a.perm} hoán vị, ablation)")
    rep_t = TM.evaluate(X, M, n_perm=a.perm, ablation=True, log=log, n_folds=a.terrain_folds)
    jdump(rep_t, os.path.join(a.out, "terrain_report.json"))
    log("\n-- 4 lớp gốc (tile, wood KHÔNG gộp) --")
    rep_t4 = TM.evaluate(X, M, spec_names=("T0", "T1", "T2", "T3"), log=log, n_folds=a.terrain_folds, label="terrain_orig")
    jdump(rep_t4, os.path.join(a.out, "terrain_report_4class.json"))
    y = np.array([m["terrain"] for m in M]); ses = np.array([m["session"] for m in M]); fault = np.array([m["fault"] for m in M])
    healthy = fault == "none"
    G = TM.session_folds(ses, y, a.terrain_folds, mask=healthy) if a.terrain_folds else None
    P, cl = TM.loso_predict(X, y, ses, F.cols(*TM.SPECS["T3"][1]), "RF", groups=G, train_ok=healthy, test_mask=healthy)
    np.savez_compressed(os.path.join(a.out, "terrain_cv_T3.npz"), P=P, classes=np.array(cl, dtype=str))
    timings["terrain"] = time.time() - t

    t = step(log, f"3. Phát hiện bất thường A0-A4 (mục tiêu {a.fa_per_hour} báo động giả/giờ)")
    fit = AM.fit_all(X, M, calib="val+loso", n_folds=a.calib_folds)
    rep_a = AM.evaluate(X, M, fit, log=log)
    log("ablation (hiệu chuẩn bằng %s nhóm theo phiên)..." % (a.bench_folds or "LOSO"))
    abl = AM.ablation(X, M, n_folds=a.bench_folds)
    AM.print_report(rep_a, abl, log=log)
    rep_a["ablation"] = abl
    jdump(rep_a, os.path.join(a.out, "anomaly_report.json"))
    bundle = AM.make_bundle(fit, a.fa_per_hour)
    with open(os.path.join(a.out, "bundle.pkl"), "wb") as f:
        pickle.dump(bundle, f)
    with open(os.path.join(a.out, "window_scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = ["A0", "A0c", "A1", "A2", "A3", "A4"]
        w.writerow(["idx", "session", "role", "terrain", "terrain_orig", "fault", "run", "pred_terrain", "rint"] + keys
                   + [f"thr_{k}" for k in keys])
        for i, m in enumerate(M):
            w.writerow([i, m["session"], m["role"], m["terrain"], m["terrain_orig"], m["fault"], m["run"], fit["pred_terrain"][i], m["rint"]]
                       + [repr(float(fit["scores"][k][i])) for k in keys] + [repr(float(fit["thr"][k])) for k in keys])
    timings["anomaly"] = time.time() - t

    t = step(log, "4. Xuất mô hình cho ESP32 + kiểm khớp C++/Python")
    import export_model as EM
    import verify_export as VE
    params = json.load(open(params_p, encoding="utf-8"))
    geom = json.load(open(geom_p, encoding="utf-8")) if os.path.isfile(geom_p) else None
    hdr_out = os.path.join(a.out, "model_data.h")
    info = EM.export(bundle, params, hdr_out, geom, log=log)
    chk = VE.verify(os.path.join(a.out, "bundle.pkl"), a.data, hdr_out, log=log)
    info["verify"] = chk
    if not a.no_export:
        if chk.get("pass", True):
            shutil.copy(hdr_out, os.path.join(ROOT, "inference", "lib", "model_data.h"))
            log("đã cập nhật inference/lib/model_data.h")
        else:
            log("KHÔNG cập nhật inference/lib/model_data.h vì kiểm khớp C++/Python không đạt")
    jdump(info, os.path.join(a.out, "export_check.json"))
    timings["export"] = time.time() - t

    import benchmark_anomaly as BA
    import drift_robustness as DR
    import fault_ceiling as FC
    import temporal_detection as TD
    if not a.quick:
        t = step(log, "5a. So sánh thuật toán nhận dạng địa hình (11 mô hình x 3 nhóm đặc trưng)")
        import benchmark_terrain as BT
        rep_bt = BT.benchmark(X, M, sets=("ALL", "IMU", "MOTOR"), n_perm=0, log=log)
        jdump(rep_bt, os.path.join(a.out, "terrain_benchmark.json"))
        timings["bench_terrain"] = time.time() - t

        t = step(log, "5b. So sánh thuật toán phát hiện bất thường (15 bộ) + địa hình lạ")
        dets = list(BA.ALL_DETECTORS)
        fb = BA.fit_benchmark(X, M, dets, n_folds=a.bench_folds, log=log)
        rb = AM.evaluate(X, M, fb, models=tuple(dets), n_boot=10, log=lambda *x: None)
        rb["score_ms_host"] = fb["score_ms_host"]
        cmp_ = BA.compare(X, M, fb, dets)
        os_ = BA.open_set(X, M, ["A0", "A1", "A3", "MAH", "IF"], log=log)
        BA.print_report(rb, cmp_, os_, log=log)
        jdump(dict(report=rb, compare=cmp_, open_set=os_), os.path.join(a.out, "anomaly_benchmark.json"))
        timings["bench_anomaly"] = time.time() - t

    t = step(log, "5c. Quy tắc quyết định theo thời gian (P2/P3/P4/CUSUM/EWMA)")
    tdets = ["A3", "A3-AD", "MAH"] if not a.quick else ["A3"]
    ft = BA.fit_benchmark(X, M, tdets, n_folds=a.bench_folds, log=log)
    rep_td = TD.evaluate_temporal(X, M, ft, tdets, a.fa_per_hour, log=log)
    TD.print_report(rep_td, log=log)
    jdump({d: {k: v for k, v in r.items()} for d, r in rep_td.items()}, os.path.join(a.out, "temporal.json"))
    thr = ft["thr"]["A3"]
    u = np.minimum(ft["scores"]["A3"] / thr, AM.UCAP)
    ucal = np.minimum(ft["cal_scores"]["A3"] / thr, AM.UCAP)
    k = float(ucal[ft["cal_mask"]].mean() + AM.CUSUM_KSD * ucal[ft["cal_mask"]].std())
    S = AM.cusum_stream(u, AM.reset_points(ses), k)
    np.savez_compressed(os.path.join(a.out, "cusum_A3.npz"), S=S, u=u, k=k, h=rep_td["A3"]["CUSUM"]["threshold"])
    timings["temporal"] = time.time() - t

    t = step(log, "5d. Độ bền trước trôi chậm (mô phỏng cộng tính)")
    jdump(DR.run(X, M, ["A0", "A0c", "A1", "A3", "A3-AD"], n_folds=a.bench_folds, log=log), os.path.join(a.out, "drift.json"))
    timings["drift"] = time.time() - t

    t = step(log, "5e. Trần tham chiếu có giám sát (chẩn đoán, KHÔNG triển khai)")
    jdump(FC.run(X, M, 5, log=log), os.path.join(a.out, "fault_ceiling.json"))
    timings["ceiling"] = time.time() - t

    jdump(dict(timings_s=timings, total_s=time.time() - T0, args=vars(a)), os.path.join(a.out, "run_info.json"))
    if not a.no_figures:
        t = step(log, "6. Hình, bảng số liệu, báo cáo")
        import make_figures as MF
        MF.make_all(a.out, a.data, log=log)
    log(f"\nXONG sau {(time.time() - T0) / 60:.1f} phút. Kết quả: {a.out}")


if __name__ == "__main__":
    main()
