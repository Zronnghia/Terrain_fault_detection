#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random

FAULTS = ("wheel_block", "load_imbalance", "weak_battery", "bumpy_wheel")


def build_plan(terrains, days=2, n_train=3, n_val=1, n_test=2, n_fault=2, seed=0, faults=FAULTS):
    rnd = random.Random(seed)
    groups = []
    for t in terrains:
        groups += [(t, "none", "train", n_train), (t, "none", "val", n_val), (t, "none", "test", n_test)]
        groups += [(t, f, "test", n_fault) for f in faults]
    rows = []
    day_load = [0] * days
    for t, f, role, n in groups:
        start = min(range(days), key=lambda d: (day_load[d], rnd.random()))
        bat0 = rnd.randrange(2)
        visits = [0] * days
        for k in range(n):
            d = (start + k) % days
            b = ("high", "low")[(bat0 + visits[d] + d) % 2]
            visits[d] += 1
            rows.append(dict(day=d + 1, terrain=t, fault=f, role=role, battery_target=b, severity=1.0))
            day_load[d] += 1
    rows.sort(key=lambda r: (r["day"], rnd.random()))
    for i, r in enumerate(rows, 1):
        r["order"] = i
        r["session_id"] = f"S{i:03d}"
    return rows


def audit(rows):
    out = []
    terrains = sorted({r["terrain"] for r in rows})
    days = sorted({r["day"] for r in rows})
    for t in terrains:
        per_day = [sum(1 for r in rows if r["terrain"] == t and r["day"] == d) for d in days]
        if min(per_day) == 0:
            out.append(f"địa hình {t} không có phiên nào ở ngày {days[per_day.index(0)]}: địa hình lẫn với ngày")
        if max(per_day) - min(per_day) > 2:
            out.append(f"địa hình {t} lệch giữa các ngày {per_day}")
        bat = {b: sum(1 for r in rows if r["terrain"] == t and r["battery_target"] == b) for b in ("high", "low")}
        if min(bat.values()) == 0:
            out.append(f"địa hình {t} chỉ có một mức pin {bat}")
        for role in ("train", "test"):
            ds = {r["day"] for r in rows if r["terrain"] == t and r["role"] == role and r["fault"] == "none"}
            if len(ds) < 2 and len(days) >= 2:
                out.append(f"địa hình {t}, vai trò {role}: chỉ có ở {sorted(ds)}: LOSO sẽ lạc quan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terrains", nargs="+", default=["tile", "carpet", "wood", "rough_concrete", "bumpy"])
    ap.add_argument("--days", type=int, default=2)
    ap.add_argument("--train", type=int, default=3)
    ap.add_argument("--val", type=int, default=1)
    ap.add_argument("--test", type=int, default=2)
    ap.add_argument("--fault-sessions", type=int, default=2, help="số phiên mỗi (lỗi x địa hình)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="plan.csv")
    a = ap.parse_args()
    rows = build_plan(a.terrains, a.days, a.train, a.val, a.test, a.fault_sessions, a.seed)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["order", "day", "session_id", "terrain", "fault", "role", "battery_target", "severity"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["order"]))
    per_day = {d: sum(1 for r in rows if r["day"] == d) for d in sorted({r["day"] for r in rows})}
    n = len(rows)
    print(f"{n} phiên ({per_day} mỗi ngày), khoảng {n * 61 / 3600:.1f} giờ ghi + chuẩn bị ~ {n * 2 / 60:.1f} giờ (2 phút/phiên)")
    for msg in audit(rows):
        print("CẢNH BÁO:", msg)
    print(f"đã ghi {a.out} (seed {a.seed})")


if __name__ == "__main__":
    main()
