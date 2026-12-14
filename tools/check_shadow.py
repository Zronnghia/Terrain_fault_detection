#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import anomaly_models as AM
import features as F
import motor_model as mm
import trnlog
from verify_export import python_side

MERGE = F.MERGE


def load_plan(path):
    if not path or not os.path.isfile(path):
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["session_id"].strip(): r for r in csv.DictReader(f) if r.get("session_id")}


def a0b_limits(report_path):
    if not report_path or not os.path.isfile(report_path):
        return None
    d = json.load(open(report_path, encoding="utf-8")).get("A0b")
    return d if d else None


def replay_session(path, bundle, params, geom):
    sess = trnlog.load_session(path)
    X, meta, skipped = F.session_dataset(sess, params, geom)
    out = dict(n_windows=int(len(X)), skipped=skipped, duration_s=round(sess.duration_s, 1))
    if not len(X):
        return out, sess
    P, cls, a3, a0, a4 = python_side(bundle, X)
    classes = list(bundle["classes"])
    pred = np.array(classes)[cls]
    thr, cu = bundle["thr"], bundle["cusum"]
    u = np.minimum(a3 / thr["A3"], cu["ucap"])
    reset = np.zeros(len(X), bool)
    reset[0] = True
    S = AM.cusum_stream(u, reset, cu["k"])
    t = np.array([m[2] for m in meta])
    run = np.array([m[1] for m in meta])
    ses = np.zeros(len(X), int)
    first = lambda mask: float(t[np.argmax(mask)]) if mask.any() else None
    vals, cnt = np.unique(pred, return_counts=True)
    out.update(terrain_majority=str(vals[np.argmax(cnt)]), terrain_share=float(cnt.max() / len(pred)),
               terrain_counts={str(v): int(c) for v, c in zip(vals, cnt)}, mean_conf=float(P.max(1).mean()),
               cusum_max=float(S.max()), cusum_h=float(cu["h"]), alarm=bool((S > cu["h"]).any()), first_alarm_s=first(S > cu["h"]),
               warn=bool((S > cu["hw"]).any()), first_warn_s=first(S > cu["hw"]),
               a3_over_frac=float(np.mean(a3 > thr["A3"])), p2_events=len(AM.event_list(a3, thr["A3"], ses, run, 2)),
               a4_p2_events=len(AM.event_list(a4, thr["A4"], ses, run, 2)))
    return out, sess


def adapt_summary(sess, classes):
    ad = sess.adapt
    if not ad:
        return None
    import report_adapt as RA
    ter = ad["terrain"][ad["terrain"] >= 0]
    chosen = classes[int(np.bincount(ter).argmax())] if len(ter) else None
    seen = int(np.bitwise_or.reduce(ad["faults"].astype(np.int64)))
    flags = [RA.FAULTS[b] for b in range(len(RA.FAULTS)) if seen >> b & 1]
    return dict(chosen=chosen, flags=flags, modes=sorted({int(x) for x in ad["mode"]}), decisions=int(ad["decisions"][-1]))


def verdict(row, r, a0b):
    exp_t = (row.get("expect_terrain") or "").strip()
    exp_a = (row.get("expect_alarm") or "").strip()
    fault = row.get("fault", "none")
    v = {}
    if r.get("n_windows", 0) == 0:
        return dict(overall="KHÔNG CHẤM ĐƯỢC", why="không có cửa sổ hợp lệ (lệnh PWM không giữ đủ 1,4 s với |duty| >= 0,2?)")
    if exp_t:
        v["terrain"] = "ĐẠT" if r["terrain_majority"] == exp_t else f"KHÔNG ĐẠT (chọn {r['terrain_majority']})"
    if exp_a == "khong":
        v["alarm"] = "ĐẠT" if not r["alarm"] else f"KHÔNG ĐẠT (báo động lúc {r['first_alarm_s']:.0f} s)"
    elif exp_a == "co":
        v["alarm"] = "BẮT ĐƯỢC" if r["alarm"] else "BỎ SÓT"
    elif exp_a == "ghi_nhan":
        v["alarm"] = "ghi nhận: " + ("có báo động" if r["alarm"] else "không báo động")
    if a0b and r.get("rint") is not None:
        z = abs(r["rint"] - a0b["mu_ohm"]) / a0b["sigma_ohm"]
        flagged = z > a0b["z_threshold"]
        r["a0b_z"], r["a0b_flag"] = float(z), bool(flagged)
        if fault == "weak_battery":
            v["a0b"] = "BẮT ĐƯỢC" if flagged else "BỎ SÓT"
        elif fault == "none" and flagged:
            v["a0b"] = "báo nhầm pin yếu"
    ad = r.get("adapt")
    if ad and "unknown" in ad["flags"] and not r["alarm"] and exp_a == "khong":
        v["chip"] = "lớp thích nghi bật 'unknown' (từ alarm_cusum trên chip) nhưng tính lại KHÔNG báo động: kiểm việc đặt lại CUSUM / model_data.h trên chip"
    bad = [k for k, x in v.items() if x.startswith("KHÔNG ĐẠT") or k == "chip"]
    v["overall"] = "KHÔNG ĐẠT" if bad else ("ghi nhận" if exp_a == "ghi_nhan" and not exp_t else "ĐẠT")
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", nargs="?", default=os.path.join(ROOT, "data", "manifest_shadow.csv"))
    ap.add_argument("--plan", default=None, help="mặc định data/plan_shadow.csv, nếu không có thì templates/plan_shadow.csv")
    ap.add_argument("--bundle", default=os.path.join(ROOT, "out", "bundle.pkl"))
    ap.add_argument("--anomaly-report", default=os.path.join(ROOT, "out", "anomaly_report.json"))
    ap.add_argument("--params", default=os.path.join(ROOT, "data", "motor_params.json"))
    ap.add_argument("--geometry", default=os.path.join(ROOT, "data", "geometry.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "shadow"))
    a = ap.parse_args()
    if a.plan is None:
        c = os.path.join(os.path.dirname(os.path.abspath(a.manifest)), "plan_shadow.csv")
        a.plan = c if os.path.isfile(c) else os.path.join(ROOT, "templates", "plan_shadow.csv")
    bundle = pickle.load(open(a.bundle, "rb"))
    params = mm.load_params(a.params)
    geom = json.load(open(a.geometry, encoding="utf-8")) if os.path.isfile(a.geometry) else None
    plan = load_plan(a.plan)
    a0b = a0b_limits(a.anomaly_report)
    import residual_a0 as R0
    rows = trnlog.read_manifest(a.manifest)
    print(f"mô hình {os.path.relpath(a.bundle, ROOT)}: lớp {bundle['classes']}, ngưỡng A3 {bundle['thr']['A3']:.2f}, "
          f"CUSUM k={bundle['cusum']['k']:.3f} h={bundle['cusum']['h']:.2f} hw={bundle['cusum']['hw']:.2f}; kịch bản: {os.path.relpath(a.plan, ROOT)}")
    res = []
    for row in rows:
        sid = row["session_id"]
        pl = plan.get(sid, {})
        lech = [f"{k}: kế hoạch {pl[k]!r}, manifest {row.get(k)!r}" for k in ("terrain", "fault")
                if pl.get(k) and row.get(k) and pl[k].strip() != row[k].strip()]
        if lech:
            print(f"{sid}: CẢNH BÁO lệch kế hoạch ({'; '.join(lech)}) -> bỏ expect_* của kế hoạch, suy từ manifest")
            pl = {k: v for k, v in pl.items() if k in ("scenario", "how")}
            pl["scenario"] = (pl.get("scenario") or "") + " (lệch kế hoạch)"
        pr = {**row, **{k: v for k, v in pl.items() if k in ("scenario", "expect_terrain", "expect_alarm", "how")}}
        if not pr.get("expect_terrain") and row.get("fault", "none") in ("none", "wheel_block", "load_imbalance", "weak_battery", "bumpy_wheel"):
            pr["expect_terrain"] = MERGE.get(row["terrain"], row["terrain"]) if MERGE.get(row["terrain"], row["terrain"]) in bundle["classes"] else ""
        if not pr.get("expect_alarm"):
            pr["expect_alarm"] = "khong" if row.get("fault", "none") == "none" else "co"
        if not os.path.isfile(row["path"]):
            r = dict(session=sid, error=f"không thấy {row['file']}")
            res.append(r)
            print(f"{sid}: {r['error']}")
            continue
        try:
            r, sess = replay_session(row["path"], bundle, params, geom)
        except Exception as e:
            r = dict(session=sid, error=f"{type(e).__name__}: {e}")
            res.append(r)
            print(f"{sid}: LỖI đọc log: {r['error']}")
            continue
        try:
            r["rint"] = R0.internal_resistance(sess, params)
        except Exception:
            r["rint"] = None
        r["adapt"] = adapt_summary(sess, list(bundle["classes"]))
        r.update(session=sid, file=row["file"], terrain_label=row["terrain"], fault=row.get("fault", "none"), battery_v_start=row.get("battery_v_start", ""),
                 scenario=pr.get("scenario", ""), expect_terrain=pr.get("expect_terrain", ""), expect_alarm=pr.get("expect_alarm", ""))
        r["verdict"] = verdict(pr, r, a0b)
        res.append(r)

    print(f"\n{'phiên':6s} {'kịch bản':26s} {'nhãn':>8s} {'lỗi':>14s} {'pin V':>6s} {'cửa sổ':>6s} {'địa hình':>15s} {'CUSUM max/h':>12s} "
          f"{'báo động':>9s} {'Rint Ω':>7s}  kết luận")
    for r in res:
        if "error" in r:
            continue
        if r.get("n_windows", 0) == 0:
            print(f"{r['session']:6s} {r['scenario'][:26]:26s} {r['terrain_label']:>8s} {r['fault']:>14s} {r['battery_v_start']:>6s} {0:6d}  {r['verdict']['overall']}: {r['verdict']['why']}")
            continue
        al = f"{r['first_alarm_s']:.0f} s" if r["alarm"] else "không"
        ri = f"{r['rint']:.2f}" if r.get("rint") is not None else "-"
        det = "; ".join(f"{k}: {v}" for k, v in r["verdict"].items() if k != "overall")
        print(f"{r['session']:6s} {r['scenario'][:26]:26s} {r['terrain_label']:>8s} {r['fault']:>14s} {r['battery_v_start']:>6s} {r['n_windows']:6d} "
              f"{r['terrain_majority']:>10s} {r['terrain_share']:4.0%} {r['cusum_max']:6.1f}/{r['cusum_h']:<5.1f} {al:>9s} {ri:>7s}  {r['verdict']['overall']} ({det})")
        if r.get("adapt"):
            ad = r["adapt"]
            print(f"{'':6s}   lớp thích nghi trên chip: chọn {ad['chosen']}, cờ {ad['flags'] or 'không'}, {ad['decisions']} quyết định")

    ok = [r for r in res if "verdict" in r and r.get("n_windows", 0) > 0]
    healthy = [r for r in ok if r["expect_alarm"] == "khong"]
    faulty = [r for r in ok if r["expect_alarm"] == "co"]
    terr = [r for r in ok if r["expect_terrain"]]
    summ = dict(n_sessions=len(res), n_scored=len(ok),
                terrain_correct=sum(r["terrain_majority"] == r["expect_terrain"] for r in terr), terrain_total=len(terr),
                healthy_false_alarm=sum(r["alarm"] for r in healthy), healthy_total=len(healthy),
                fault_detected=sum(r["alarm"] for r in faulty), fault_total=len(faulty),
                failed=[r["session"] for r in ok if r["verdict"]["overall"] == "KHÔNG ĐẠT"],
                errors=[r["session"] for r in res if "error" in r])
    print("\nTỔNG HỢP")
    if terr:
        print(f"  địa hình đúng (đa số cửa sổ): {summ['terrain_correct']}/{summ['terrain_total']} phiên")
    if healthy:
        print(f"  phiên khỏe bị báo động CUSUM: {summ['healthy_false_alarm']}/{summ['healthy_total']}   (mong đợi 0)")
    if faulty:
        print(f"  phiên lỗi bị báo động CUSUM:  {summ['fault_detected']}/{summ['fault_total']}   (trên test của dataset: ~34%; wheel_block ~70%, load_imbalance ~49%)")
    print("  KẾT LUẬN: " + ("ĐẠT" if not summ["failed"] and not summ["errors"] else f"KHÔNG ĐẠT ở {summ['failed'] + summ['errors']}"))

    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(summary=summ, sessions=res), open(os.path.join(a.out, "shadow_report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    cols = ["session", "scenario", "terrain_label", "fault", "battery_v_start", "n_windows", "terrain_majority", "terrain_share", "expect_terrain",
            "cusum_max", "cusum_h", "alarm", "first_alarm_s", "warn", "first_warn_s", "p2_events", "rint", "a0b_flag", "expect_alarm", "overall", "chi_tiet", "error"]
    with open(os.path.join(a.out, "shadow_report.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in res:
            d = dict(r)
            if "verdict" in r:
                d["overall"] = r["verdict"]["overall"]
                d["chi_tiet"] = "; ".join(f"{k}: {v}" for k, v in r["verdict"].items() if k != "overall")
            w.writerow(d)
    print(f"\nđã ghi {os.path.join(a.out, 'shadow_report.csv')} và shadow_report.json")
    sys.exit(0 if not summ["failed"] and not summ["errors"] else 1)


if __name__ == "__main__":
    main()
