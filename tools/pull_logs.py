#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import zlib

import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import analyze_log as al
import features as feat
import motor_model as mm
import trnlog

DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_get_json(base_url: str, path: str, timeout: float = 10.0) -> dict:
    url = base_url.rstrip("/") + path
    with DIRECT_OPENER.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_download_bytes(base_url: str, path: str, expected_size: int, timeout: float = 30.0) -> bytes:
    url = base_url.rstrip("/") + path
    with DIRECT_OPENER.open(url, timeout=timeout) as resp:
        chunks = []
        got = 0
        while True:
            buf = resp.read(65536)
            if not buf:
                break
            chunks.append(buf)
            got += len(buf)
        data = b"".join(chunks)
    if got != expected_size:
        raise ValueError(f"kích thước tải về {got} B != mong đợi {expected_size} B")
    return data


def next_run_number(out_dir: str, manifest_path: str | None) -> int:
    mx = 30
    for d in (out_dir, os.path.join(out_dir, "archive")):
        if os.path.isdir(d):
            for name in os.listdir(d):
                m = re.match(r"^run_(\d{4})\.bin$", name)
                if m:
                    mx = max(mx, int(m.group(1)))
    if manifest_path and os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                m = re.match(r"^run_(\d{4})\.bin$", (row.get("file") or "").strip())
                if m:
                    mx = max(mx, int(m.group(1)))
    return mx + 1


def load_plan(plan_path: str) -> dict:
    if not os.path.exists(plan_path):
        sys.exit(f"Không thấy file kế hoạch: {plan_path}")
    by_sid = {}
    with open(plan_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = (row.get("session_id") or "").strip()
            if sid:
                by_sid[sid] = row
    return by_sid


def existing_manifest_sids(manifest_path: str) -> set[str]:
    if not manifest_path or not os.path.exists(manifest_path):
        return set()
    with open(manifest_path, "r", encoding="utf-8") as f:
        return {(r.get("session_id") or "").strip() for r in csv.DictReader(f)}


MANIFEST_COLS = ["file", "session_id", "terrain", "fault", "role", "battery_v_start", "date", "notes"]


def append_manifest(path: str, row: dict, cols=None) -> None:
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    if not new:
        with open(path, newline="", encoding="utf-8-sig") as f:
            cols = next(csv.reader(f), None) or cols
        miss = [c for c in MANIFEST_COLS if c not in (cols or [])]
        if miss:
            print(f"  [CẢNH BÁO] {path} thiếu cột {miss} so với lược đồ chuẩn; dòng mới giữ header cũ nên các cột này bị bỏ. "
                  "Thêm cột vào header (và điền cho các dòng cũ) để không mất thông tin.")
    cols = cols or MANIFEST_COLS
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def verify_saved_bin(fpath: str, slot_meta: dict, allow_short: bool, params, geom) -> tuple[bool, str]:
    meta, rec = al.load(fpath)
    t_imu_raw, _, imu = al.decode(rec, 1, al.IMU_DT)
    t_sl_raw, fl_sl, slow = al.decode(rec, 2, al.SLOW_DT)
    _, _, st = al.decode(rec, 3, al.ST_DT)

    fails = []
    tu_imu = al.unwrap_us(t_imu_raw)
    tu_sl = al.unwrap_us(t_sl_raw)
    dur_s = float(tu_imu[-1]) if len(tu_imu) else 0.0
    if not allow_short and int(slot_meta.get("dur_ms", 0)) < 45000 and dur_s < 45.0:
        fails.append(f"dur={dur_s:.1f}s<45s")

    if len(tu_imu) < 100 or dur_s <= 0:
        fails.append(f"imu_n={len(tu_imu)}")
    else:
        nom_i = 1000.0 / meta["imu_hz"]
        dt_i = np.diff(tu_imu) * 1000.0
        eff_i = (len(tu_imu) - 1) / dur_s
        rate_err = abs(eff_i - meta["imu_hz"]) / meta["imu_hz"] * 100.0
        gaps_i = dt_i > 1.5 * nom_i
        miss_i = int(np.sum(np.maximum(np.round(dt_i[gaps_i] / nom_i) - 1, 0)))
        mf_i = miss_i / (len(tu_imu) + miss_i)
        if rate_err >= 3.0:
            fails.append(f"imu_rate_err={rate_err:.2f}%")
        if mf_i >= 0.001:
            fails.append(f"imu_miss_frac={mf_i:.4%}")
        if int(np.sum(dt_i <= 0)) > 0:
            fails.append("imu_dt<=0")

    if len(tu_sl) < 10 or tu_sl[-1] <= 0:
        fails.append(f"slow_n={len(tu_sl)}")
    else:
        nom_s = 1000.0 / meta["slow_hz"]
        dt_s = np.diff(tu_sl) * 1000.0
        gaps_s = dt_s > 1.5 * nom_s
        miss_s = int(np.sum(np.maximum(np.round(dt_s[gaps_s] / nom_s) - 1, 0)))
        mf_s = miss_s / (len(tu_sl) + miss_s)
        if mf_s >= 0.001:
            fails.append(f"slow_miss_frac={mf_s:.4%}")
        if int(np.sum(dt_s <= 0)) > 0:
            fails.append("slow_dt<=0")

    qd = int(slot_meta.get("q_dropped", 0))
    if len(st):
        qd = max(qd, int(st[-1]["q_dropped"]))
        imu_miss = int(st[-1]["imu_missed"])
    else:
        imu_miss = int(slot_meta.get("imu_missed", 0))
        fails.append("no_status_rec")
    if qd != 0:
        fails.append(f"q_dropped={qd}")

    ina_err = int(np.sum(fl_sl & 1)) if len(fl_sl) else 0
    if len(slow):
        kv = meta["bus_lsb_uv"] * 1e-6
        vl_mean = float(np.mean(slow["vbus_l"] * kv))
        vr_mean = float(np.mean(slow["vbus_r"] * kv))
        if vl_mean <= 6.0 or vr_mean <= 6.0:
            fails.append(f"vbus={vl_mean:.2f}/{vr_mean:.2f}V<=6V")
    else:
        fails.append("no_slow")

    acc_sat = int(np.sum((np.abs(imu["ax"]) >= 32760) | (np.abs(imu["ay"]) >= 32760) | (np.abs(imu["az"]) >= 32760))) if len(imu) else 0
    wins = -1
    if params is not None:
        s = trnlog.load_session(fpath)
        X, _, _ = feat.session_dataset(s, params, geom)
        wins = int(len(X))
        if not np.isfinite(X).all():
            fails.append("nan_features")
        if not allow_short and wins < 15:
            fails.append(f"wins={wins}<15")

    ok = len(fails) == 0
    tag = "PASS" if ok else f"FAIL({'; '.join(fails)})"
    return ok, f"{tag} (wins={wins}, imu_miss={imu_miss}, ina_err={ina_err}, acc_sat={acc_sat})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://robot-log.local", help="địa chỉ HTTP của ESP32 (mặc định http://robot-log.local, hoặc --url http://<IP> / http://192.168.4.1)")
    ap.add_argument("--list", action="store_true", help="chỉ xem trạng thái các slot trên ESP32, không tải")
    ap.add_argument("--out-dir", default="data", help="thư mục lưu file .bin (mặc định: data)")
    ap.add_argument("--slots", default=None, help="chỉ tải các slot chỉ định, ví dụ 0,1,2")
    ap.add_argument("--assign", default=None, help="gán tuần tự session_id theo plan.csv, ví dụ S001,S002,S003")
    ap.add_argument("--plan", default="data/plan.csv", help="đường dẫn plan.csv")
    ap.add_argument("--manifest", default="data/manifest.csv", help="đường dẫn manifest.csv")
    ap.add_argument("--params", default="data/motor_params.json", help="đường dẫn motor_params.json")
    ap.add_argument("--geometry", default="data/geometry.json", help="đường dẫn geometry.json")
    ap.add_argument("--allow-short", action="store_true", help="cho phép phiên ngắn < 45 s / < 15 cửa sổ")
    ap.add_argument("--clear", action="store_true", help="xoá toàn bộ slot trên Flash SAU KHI tải & kiểm tra đạt 100%%")
    ap.add_argument("--shadow", action="store_true",
                    help="phiên kiểm thử SHADOW: --tag shadow, manifest mặc định data/manifest_shadow.csv, plan mặc định data/plan_shadow.csv")
    ap.add_argument("--tag", default=None, help="lưu log vào <out-dir>/<tag>/ và ghi notes 'slot=N <tag>'")
    a = ap.parse_args(argv)
    if a.shadow:
        a.tag = a.tag or "shadow"
        if a.manifest == "data/manifest.csv":
            a.manifest = os.path.join(a.out_dir, "manifest_shadow.csv")
        if a.plan == "data/plan.csv":
            cand = os.path.join(a.out_dir, "plan_shadow.csv")
            a.plan = cand if os.path.exists(cand) else os.path.join(TOOLS_DIR, "..", "templates", "plan_shadow.csv")
    save_dir = os.path.join(a.out_dir, a.tag) if a.tag else a.out_dir
    man_dir = os.path.dirname(os.path.abspath(a.manifest))

    try:
        st = http_get_json(a.url, "/status", timeout=8.0)
    except urllib.error.URLError as e:
        sys.exit(f"Không kết nối được {a.url}/status ({e}). Thử lại với --url http://<IP> (xem dòng [WIFI] STA OK) hoặc nối Wi-Fi 'ROBOT-LOG' (12345678) với --url http://192.168.4.1.")

    slots = st.get("slots", [])
    print(f"ESP32 Flash: trống {st.get('free_slots')}/{st.get('total_slots')} slot | "
          f"PSRAM={'OK' if st.get('psram_ok') else 'LOI'} | Vbus={st.get('vbus_l', 0):.2f}/{st.get('vbus_r', 0):.2f} V")
    if not slots:
        print("Không có dữ liệu trong Flash.")
        return 0

    for s in slots:
        print(f"  slot {s['slot']}: size={s['size']} B crc=0x{s['crc32_hex']} dur={s['dur_ms']/1000:.2f}s "
              f"Vbus={s['vbus_start_v']:.2f}V q_drop={s['q_dropped']} imu_miss={s['imu_missed']} "
              f"ina_sat={s['ina_sat']} bad={s['bad_l']}/{s['bad_r']} auto={s['auto']} ok={s['ok']}")
    if a.list:
        return 0

    by_idx = {int(s["slot"]): s for s in slots}
    if a.slots is not None:
        wanted = [int(x.strip()) for x in a.slots.split(",") if x.strip()]
        for idx in wanted:
            if idx not in by_idx:
                sys.exit(f"Slot {idx} đang trống hoặc không tồn tại.")
        target_slots = [by_idx[idx] for idx in wanted]
    else:
        target_slots = sorted(slots, key=lambda s: int(s["slot"]))

    assign_ids = None
    plan_map = None
    if a.assign is not None:
        assign_ids = [x.strip() for x in a.assign.split(",") if x.strip()]
        if len(assign_ids) != len(target_slots):
            sys.exit(f"--assign có {len(assign_ids)} phiên ({assign_ids}) nhưng đang chọn {len(target_slots)} slot ({[s['slot'] for s in target_slots]}).")
        plan_map = load_plan(a.plan)
        existing_sids = existing_manifest_sids(a.manifest)
        for sid in assign_ids:
            if sid not in plan_map:
                sys.exit(f"Không thấy {sid} trong {a.plan}")
            if sid in existing_sids:
                sys.exit(f"{sid} đã có trong {a.manifest}; kiểm tra lại trước khi ghi đè.")

    os.makedirs(save_dir, exist_ok=True)
    run_num = max(next_run_number(a.out_dir, a.manifest), next_run_number(save_dir, None))
    params = mm.load_params(a.params) if a.params and os.path.exists(a.params) else None
    geom = json.load(open(a.geometry, encoding="utf-8")) if a.geometry and os.path.exists(a.geometry) else None

    all_ok = True
    downloaded = []
    for k, s in enumerate(target_slots):
        idx = int(s["slot"])
        exp_size = int(s["size"])
        exp_crc = int(s["crc32"])
        data = http_download_bytes(a.url, f"/slot?i={idx}", exp_size)
        got_crc = zlib.crc32(data) & 0xFFFFFFFF
        if got_crc != exp_crc:
            all_ok = False
            print(f"[LOI] slot {idx}: CRC32 tải về 0x{got_crc:08x} != Flash 0x{exp_crc:08x}")
            continue
        if len(data) < 32 or data[:4] != b"TRN1":
            all_ok = False
            print(f"[LOI] slot {idx}: header không phải TRN1 ({data[:4]!r})")
            continue

        while True:
            fname = f"run_{run_num:04d}.bin"
            fpath = os.path.join(save_dir, fname)
            run_num += 1
            if not os.path.exists(fpath):
                break

        with open(fpath, "wb") as f:
            f.write(data)

        al_ok, summary = verify_saved_bin(fpath, s, a.allow_short, params, geom)
        if not al_ok:
            all_ok = False
        print(f"  -> lưu {fpath} (slot {idx}, {len(data)} B, CRC OK) | {summary}")
        downloaded.append((idx, fname, fpath, s, al_ok))

    if assign_ids is not None and all_ok:
        today = time.strftime("%Y-%m-%d")
        for (_, fname, fpath, s, _), sid in zip(downloaded, assign_ids):
            pr = plan_map[sid]
            notes = f"slot={s['slot']} {a.tag or 'flash_wifi'}"
            if int(s["imu_missed"]) > 0:
                notes += f" imu_missed={s['imu_missed']}"
            rel = os.path.relpath(os.path.abspath(fpath), man_dir).replace(os.sep, "/")
            append_manifest(
                a.manifest,
                cols=MANIFEST_COLS,
                row=dict(
                    file=rel,
                    session_id=sid,
                    terrain=pr["terrain"],
                    fault=pr["fault"],
                    role=pr["role"],
                    battery_v_start=f"{float(s['vbus_start_v']):.2f}",
                    date=today,
                    notes=notes,
                ),
            )
            print(f"  + manifest: {sid} ({pr['terrain']}, {pr['fault']}, {pr['role']}) -> {fname}")
    elif assign_ids is not None and not all_ok:
        print("KHÔNG ghi vào manifest.csv vì có slot lỗi kiểm tra.")

    if a.clear:
        if not all_ok or len(downloaded) != len(slots):
            print("KHÔNG xoá Flash vì chưa tải/kiểm tra hết toàn bộ slot hoặc có lỗi.")
            return 2
        res = http_get_json(a.url, "/clear?confirm=1", timeout=15.0)
        print(f"Đã xoá trống Flash trên ESP32: {res}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
