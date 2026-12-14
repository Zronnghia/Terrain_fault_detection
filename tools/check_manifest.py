#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROLES = ("calib", "train", "val", "test")


def _battery_level(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return ""
    return "high" if x >= 12.0 else "low"


def audit_rows(rows, check_files=False):
    err, warn = [], []
    by_sid = defaultdict(list)
    for r in rows:
        by_sid[r["session_id"]].append(r)
    for sid, rs in by_sid.items():
        for k in ("role", "terrain", "fault"):
            vals = {r[k] for r in rs}
            if len(vals) > 1:
                err.append(f"phiên {sid} có nhiều giá trị {k}: {sorted(vals)} (phiên là đơn vị chia dữ liệu)")
    sess = {sid: rs[0] for sid, rs in by_sid.items()}
    if check_files:
        dup = [k for k, n in Counter(r["session_id"] for r in rows).items() if n > 1]
        if dup:
            err.append(f"session_id trùng trong manifest: {dup[:10]}")
        for r in rows:
            if not os.path.isfile(r.get("path", "")):
                err.append(f"{r['session_id']}: không thấy file log {r.get('file')}")
    for sid, r in sess.items():
        if r["role"] not in ROLES:
            err.append(f"{sid}: role '{r['role']}' không hợp lệ (phải là {ROLES})")
        if r["role"] in ("train", "val") and r["fault"] != "none":
            err.append(f"{sid}: role={r['role']} nhưng fault={r['fault']}: train/val chỉ được chứa phiên khoẻ")
        for k in ("terrain", "fault"):
            if " " in r[k]:
                warn.append(f"{sid}: nhãn {k} '{r[k]}' có dấu cách")
    use = {s: r for s, r in sess.items() if r["role"] != "calib" and r["terrain"] != "air"}
    for role in ("train", "val", "test"):
        if not any(r["role"] == role for r in use.values()):
            err.append(f"không có phiên role={role}")
    terrains = sorted({r["terrain"] for r in use.values()})
    summary = {}
    for t in terrains:
        rs = [r for r in use.values() if r["terrain"] == t]
        n = {role: sum(1 for r in rs if r["role"] == role and r["fault"] == "none") for role in ("train", "val", "test")}
        nf = Counter(r["fault"] for r in rs if r["fault"] != "none")
        summary[t] = dict(healthy=n, faults=dict(nf))
        if n["train"] < 3:
            warn.append(f"địa hình {t}: chỉ {n['train']} phiên train khoẻ (cần >= 3)")
        if n["val"] < 1:
            warn.append(f"địa hình {t}: không có phiên val")
        if n["test"] < 1:
            warn.append(f"địa hình {t}: không có phiên test khoẻ (không đo được báo động giả trên địa hình này)")
        dates = {r.get("date", "") for r in rs} - {""}
        bats = {_battery_level(r.get("battery_v_start")) for r in rs} - {""}
        if len(dates) < 2 and len(bats) < 2:
            warn.append(f"địa hình {t}: chỉ có {len(dates)} ngày và {len(bats)} mức pin ghi nhận -> có thể lẫn với ngày/pin "
                        "(nếu dataset không có cột date/battery_v_start thì không kiểm được)")
        for f, k in nf.items():
            if k < 2:
                warn.append(f"(lỗi {f} x địa hình {t}): chỉ {k} phiên test (cần >= 2)")
    return err, warn, summary


def audit_dataset(path):
    import features as F
    X, M = F.load_dataset(path)
    rows = {}
    for m in M:
        rows.setdefault(m["session"], dict(session_id=m["session"], terrain=m["terrain"], fault=m["fault"], role=m["role"],
                                           date=m.get("date", ""), battery_v_start=""))
    flat = [dict(session_id=m["session"], terrain=m["terrain"], fault=m["fault"], role=m["role"], date=m.get("date", "")) for m in M]
    err, warn, summary = audit_rows(flat)
    win = Counter(m["session"] for m in M)
    short = [s for s, n in win.items() if n < 15]
    if short:
        warn.append(f"{len(short)} phiên có < 15 cửa sổ (phiên ngắn: {short[:8]}{'...' if len(short) > 8 else ''})")
    return err, warn, dict(per_terrain=summary, n_windows=len(M), n_sessions=len(rows), n_features=int(X.shape[1]))


def report(err, warn, summary, strict, log=print):
    for t, d in summary.get("per_terrain", summary).items():
        log(f"  {t:16s} khoẻ train/val/test = {d['healthy']['train']}/{d['healthy']['val']}/{d['healthy']['test']}   lỗi (test) = {d['faults']}")
    for w in warn:
        log(("LỖI (strict): " if strict else "CẢNH BÁO: ") + w)
    for e in err:
        log("LỖI: " + e)
    bad = bool(err) or (strict and bool(warn))
    log("KẾT QUẢ: " + ("KHÔNG ĐẠT" if bad else "ĐẠT") + f" ({len(err)} lỗi, {len(warn)} cảnh báo)")
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", nargs="?")
    ap.add_argument("--dataset", default=None, help="kiểm bộ dataset (thư mục hoặc tệp csv) thay vì manifest")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    if a.dataset:
        err, warn, summary = audit_dataset(a.dataset)
        print(f"dataset {a.dataset}: {summary['n_sessions']} phiên, {summary['n_windows']} cửa sổ x {summary['n_features']} đặc trưng")
    elif a.manifest:
        import trnlog
        rows = trnlog.read_manifest(a.manifest)
        err, warn, summary = audit_rows(rows, check_files=True)
        print(f"manifest {a.manifest}: {len(rows)} dòng")
    else:
        ap.error("cần manifest hoặc --dataset")
    sys.exit(report(err, warn, summary, a.strict))


if __name__ == "__main__":
    main()
