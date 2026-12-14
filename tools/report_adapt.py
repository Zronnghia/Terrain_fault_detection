#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trnlog

FAULTS = ["stall_l", "stall_r", "drag_l", "drag_r", "drag_both", "weak_batt", "low_batt", "yaw_trim", "tilt", "bumpy_l", "bumpy_r", "overcurrent",
          "unknown", "sensor_sign"]
STATES = ["IDLE", "PROBE", "RUN", "SAFE", "LOCKOUT"]
MERGE = {"tile": "smooth", "wood": "smooth"}


def summarize(path, label, classes):
    s = trnlog.load_session(path)
    ad = s.adapt
    if not ad:
        return dict(file=os.path.basename(path), label=label, ok=None, note="không có bản ghi thích nghi (chế độ OFF hoặc firmware không có ENABLE_ADAPTATION)")
    ter = ad["terrain"][ad["terrain"] >= 0]
    chosen = classes[int(np.bincount(ter).argmax())] if len(ter) and classes else (str(int(np.bincount(ter).argmax())) if len(ter) else "—")
    seen = int(np.bitwise_or.reduce(ad["faults"].astype(np.int64)))
    flags = [FAULTS[b] for b in range(len(FAULTS)) if seen >> b & 1]
    st = {STATES[k]: float(np.mean(ad["state"] == k)) for k in range(len(STATES)) if (ad["state"] == k).any()}
    lab = MERGE.get(label, label) if label else None
    return dict(file=os.path.basename(path), label=lab, chosen=chosen, ok=(chosen == lab) if lab else None, flags=flags, states=st,
                decisions=int(ad["decisions"][-1]), g_l=float(np.median(ad["g_l"])), g_r=float(np.median(ad["g_r"])),
                rint=float(np.median(ad["rint"])), cap=float(np.median(ad["speed_cap"])), mode=sorted(set(int(x) for x in ad["mode"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="manifest .csv hoặc một log .bin")
    ap.add_argument("--label", default=None)
    ap.add_argument("--classes", nargs="+", default=["bumpy", "rough_concrete", "smooth"],
                    help="tên lớp theo đúng thứ tự trong inference/lib/model_data.h (CLASS_NAME)")
    a = ap.parse_args()
    if a.src.endswith(".csv"):
        rows = [r for r in trnlog.read_manifest(a.src) if r["role"] != "calib"]
        items = [(r["path"], r["terrain"], r["fault"]) for r in rows]
    else:
        items = [(a.src, a.label, "none")]
    res = []
    for path, lab, fault in items:
        r = summarize(path, lab, a.classes)
        r["fault"] = fault
        res.append(r)
        if r.get("note"):
            print(f"{r['file']}: {r['note']}")
            continue
        okm = "" if r["ok"] is None else ("ĐÚNG" if r["ok"] else "SAI")
        print(f"{r['file']}: nhãn {r['label']} | chọn {r['chosen']} {okm} | cờ {r['flags'] or 'không'} | quyết định {r['decisions']} | "
              f"g {r['g_l']:.2f}/{r['g_r']:.2f} | Rint {r['rint']:.2f} Ω | trần {r['cap']:.1f} rad/s | trạng thái " +
              ", ".join(f"{k} {v:.0%}" for k, v in r["states"].items()))
    lab_ok = [r["ok"] for r in res if r.get("ok") is not None]
    healthy = [r for r in res if r.get("fault") == "none" and not r.get("note")]
    hard = {"stall_l", "stall_r", "sensor_sign", "overcurrent"}
    fa = [r for r in healthy if set(r["flags"]) & hard]
    if lab_ok:
        print(f"\nchọn đúng địa hình: {sum(lab_ok)}/{len(lab_ok)} phiên ({np.mean(lab_ok):.0%})")
    if healthy:
        print(f"phiên khỏe bị bật cờ kẹt/quá dòng/ngược dấu: {len(fa)}/{len(healthy)}")
        soft = [r for r in healthy if r["flags"]]
        print(f"phiên khỏe có bất kỳ cờ nào: {len(soft)}/{len(healthy)} (cờ mềm như yaw_trim/tilt cần xem từng trường hợp)")


if __name__ == "__main__":
    main()
