#!/usr/bin/env python3
import argparse
import struct
import sys

import numpy as np

HDR = struct.Struct("<4sHHfffIHHHH")
assert HDR.size == 32
REC_DT = np.dtype([("type", "u1"), ("flags", "u1"), ("t_us", "<u4"), ("raw", "u1", 26)])
IMU_DT = np.dtype([(n, "<i2") for n in ("ax", "ay", "az", "temp", "gx", "gy", "gz")])
SLOW_DT = np.dtype([("enc_l", "<i4"), ("enc_r", "<i4"), ("shunt_l", "<i2"), ("shunt_r", "<i2"),
                    ("vbus_l", "<u2"), ("vbus_r", "<u2"), ("pwm_l", "<i2"), ("pwm_r", "<i2")])
ST_DT = np.dtype([("q_dropped", "<u4"), ("imu_missed", "<u4"), ("sd_write_max_us", "<u4"), ("slow_late", "<u4")])
AD_DT = np.dtype([("mode", "u1"), ("state", "u1"), ("terrain", "i1"), ("conf_pct", "u1"), ("faults", "<u2"), ("g_l", "<i2"), ("g_r", "<i2"),
                  ("rint_mohm", "<i2"), ("voc_cv", "<i2"), ("trim_milli", "<i2"), ("cap_cent", "<i2"), ("duty_l", "<i2"), ("duty_r", "<i2"), ("decisions", "<u2")])
FAULT_NAMES = ["stall_l", "stall_r", "drag_l", "drag_r", "drag_both", "weak_batt", "low_batt", "yaw_trim", "tilt", "bumpy_l", "bumpy_r", "overcurrent", "unknown", "sensor_sign"]
assert REC_DT.itemsize == 32 and IMU_DT.itemsize == 14 and SLOW_DT.itemsize == 20 and ST_DT.itemsize == 16

THRESH = {
    "rate_err_pct": 3.0,
    "missing_frac": 0.001,
    "max_dt_x_nominal": 5.0,
    "std_dt_x_nominal": 0.10,
    "acc_norm_g": 0.05,
}


def load(path):
    with open(path, "rb") as f:
        head = f.read(HDR.size)
        body = f.read()
    if len(head) < HDR.size:
        sys.exit("File quá ngắn, không có header")
    magic, ver, rec_size, a_lsb, g_lsb, shunt, t0, imu_hz, slow_hz, sh_nv, bus_uv = HDR.unpack(head)
    if magic != b"TRN1" or rec_size != 32 or ver != 2:
        sys.exit(f"File không đúng định dạng (magic={magic!r}, version={ver}, rec_size={rec_size})")
    n = len(body) // 32
    if len(body) % 32:
        print(f"CẢNH BÁO: {len(body) % 32} byte thừa cuối file (ghi dở?), bỏ qua")
    rec = np.frombuffer(body[: n * 32], dtype=REC_DT)
    valid = (rec["type"] >= 1) & (rec["type"] <= 4)
    if not valid.all():
        print(f"CẢNH BÁO: {int((~valid).sum())} bản ghi có loại không hợp lệ, bỏ qua")
        rec = rec[valid]
    meta = dict(version=ver, accel_lsb_per_g=a_lsb, gyro_lsb_per_dps=g_lsb, shunt_ohm=shunt, t0_us=t0,
                imu_hz=imu_hz, slow_hz=slow_hz, shunt_lsb_nv=sh_nv, bus_lsb_uv=bus_uv)
    return meta, rec


def decode(rec, typ, dt):
    sel = rec[rec["type"] == typ]
    raw = np.ascontiguousarray(sel["raw"][:, : dt.itemsize])
    data = np.frombuffer(raw.tobytes(), dtype=dt) if len(sel) else np.zeros(0, dtype=dt)
    return sel["t_us"], sel["flags"], data


def unwrap_us(t):
    if len(t) == 0:
        return np.zeros(0)
    d = np.diff(t.astype(np.int64))
    d = ((d + 2**31) % 2**32) - 2**31
    return np.concatenate([[0], np.cumsum(d)]) / 1e6


def timing_report(name, t_s, nominal_hz):
    res = []
    if len(t_s) < 3:
        return [(f"{name}: đủ dữ liệu", False, f"chỉ có {len(t_s)} mẫu")], np.zeros(0)
    nom_ms = 1000.0 / nominal_hz
    dt_ms = np.diff(t_s) * 1000
    dur = t_s[-1] - t_s[0]
    eff = (len(t_s) - 1) / dur
    gaps = dt_ms > 1.5 * nom_ms
    missing = int(np.sum(np.maximum(np.round(dt_ms[gaps] / nom_ms) - 1, 0)))
    nonmono = int(np.sum(dt_ms <= 0))
    print(f"\n[{name}] n={len(t_s)}  thời lượng={dur:.2f} s  tốc độ hiệu dụng={eff:.2f} Hz (danh định {nominal_hz})")
    print(f"  dt[ms]: mean={dt_ms.mean():.4f} std={dt_ms.std():.4f} p50={np.percentile(dt_ms, 50):.4f} "
          f"p99={np.percentile(dt_ms, 99):.4f} p99.9={np.percentile(dt_ms, 99.9):.4f} max={dt_ms.max():.3f}")
    print(f"  khoảng trống (>1,5 chu kỳ): {int(gaps.sum())}  mẫu thiếu ước tính: {missing}  dt<=0: {nonmono}")
    rate_err = abs(eff - nominal_hz) / nominal_hz * 100
    res.append((f"{name}: tốc độ lệch danh định < {THRESH['rate_err_pct']}%", rate_err < THRESH["rate_err_pct"], f"{rate_err:.2f}%"))
    mf = missing / (len(t_s) + missing)
    res.append((f"{name}: tỉ lệ mẫu thiếu < {THRESH['missing_frac']:.3%}", mf < THRESH["missing_frac"], f"{mf:.4%}"))
    res.append((f"{name}: dt lớn nhất < {THRESH['max_dt_x_nominal']}x chu kỳ", dt_ms.max() < THRESH["max_dt_x_nominal"] * nom_ms,
                f"{dt_ms.max():.2f} ms"))
    res.append((f"{name}: std(dt) < {THRESH['std_dt_x_nominal']}x chu kỳ", dt_ms.std() < THRESH["std_dt_x_nominal"] * nom_ms,
                f"{dt_ms.std():.4f} ms"))
    res.append((f"{name}: dt luôn dương", nonmono == 0, str(nonmono)))
    return res, dt_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--static", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    meta, rec = load(args.file)
    print(f"File {args.file}: {len(rec)} bản ghi; meta={meta}")
    checks = []

    t_imu_raw, fl_imu, imu = decode(rec, 1, IMU_DT)
    t_slow_raw, fl_slow, slow = decode(rec, 2, SLOW_DT)
    _, _, st = decode(rec, 3, ST_DT)

    _, _, ad = decode(rec, 4, AD_DT)
    if len(ad):
        seen = int(np.bitwise_or.reduce(ad["faults"].astype(np.int64)))
        names = [FAULT_NAMES[b] for b in range(len(FAULT_NAMES)) if seen >> b & 1]
        print(f"\n[THÍCH NGHI] {len(ad)} bản ghi; chế độ {sorted(set(int(x) for x in ad['mode']))}; địa hình đã chọn {sorted(set(int(x) for x in ad['terrain']))}; "
              f"số quyết định {int(ad['decisions'][-1])}; cờ từng bật: {names or 'không'}")
    t_imu = unwrap_us(t_imu_raw)
    t_slow = unwrap_us(t_slow_raw)

    r, dt_imu = timing_report("IMU", t_imu, meta["imu_hz"])
    checks += r
    r, dt_slow = timing_report("SLOW", t_slow, meta["slow_hz"])
    checks += r

    if len(st):
        last = st[-1]
        print(f"\n[STATUS cuối] q_dropped={last['q_dropped']} imu_missed={last['imu_missed']} "
              f"sd_write_max={last['sd_write_max_us']} us slow_late={last['slow_late']}")
        checks.append(("firmware: không rớt bản ghi (q_dropped = 0)", int(last["q_dropped"]) == 0, str(int(last["q_dropped"]))))
        miss = int(last["imu_missed"])
        miss_frac = miss / max(1, len(t_imu) + miss)
        checks.append((f"firmware: ngắt IMU bị lỡ < {THRESH['missing_frac']:.3%} (imu_missed)", miss_frac < THRESH["missing_frac"], f"{miss} ({miss_frac:.4%})"))
    else:
        checks.append(("có bản ghi STATUS", False, "không có (file ngắn hơn 1 s hoặc ghi dở)"))
    if len(slow):
        errs = int(np.sum(fl_slow & 1))
        checks.append(("INA226 không lỗi đọc", errs == 0, f"{errs} lần lỗi"))

    if len(imu):
        acc = np.stack([imu["ax"], imu["ay"], imu["az"]], 1) / meta["accel_lsb_per_g"]
        gyr = np.stack([imu["gx"], imu["gy"], imu["gz"]], 1) / meta["gyro_lsb_per_dps"]
        norm = np.linalg.norm(acc, axis=1)
        print(f"\n[IMU giá trị] |a| mean={norm.mean():.4f} g  std={norm.std() * 1000:.1f} mg | "
              f"acc mean(g)={np.round(acc.mean(0), 4)} std(mg)={np.round(acc.std(0) * 1000, 1)}")
        print(f"             gyro mean(dps)={np.round(gyr.mean(0), 3)} std(dps)={np.round(gyr.std(0), 3)}")
        sat = int(np.sum(np.abs(imu["ax"]) >= 32760) + np.sum(np.abs(imu["ay"]) >= 32760) + np.sum(np.abs(imu["az"]) >= 32760))
        checks.append(("IMU gia tốc không bão hòa", sat == 0, f"{sat} mẫu"))
        if args.static:
            checks.append((f"--static: | |a| - 1 g | < {THRESH['acc_norm_g']} g", abs(norm.mean() - 1) < THRESH["acc_norm_g"],
                           f"{norm.mean():.4f} g"))
    if len(slow):
        k_i = meta["shunt_lsb_nv"] * 1e-9 / meta["shunt_ohm"] * 1000
        k_v = meta["bus_lsb_uv"] * 1e-6
        i_l = slow["shunt_l"] * k_i
        i_r = slow["shunt_r"] * k_i
        v_l = slow["vbus_l"] * k_v
        v_r = slow["vbus_r"] * k_v
        full = 32767 * k_i
        sat_i = int(np.sum(np.abs(slow["shunt_l"]) >= 32700) + np.sum(np.abs(slow["shunt_r"]) >= 32700))
        print(f"[Dải đo INA226] toàn thang ±{full:.0f} mA với shunt {meta['shunt_ohm']} ohm (kiểm tra khớp điện trở thật trên module)")
        checks.append(("INA226 không bão hòa dải đo", sat_i == 0, f"{sat_i} mẫu"))
        print(f"\n[Dòng/áp] I_L mean={i_l.mean():.1f} mA (min {i_l.min():.1f}, max {i_l.max():.1f}); "
              f"I_R mean={i_r.mean():.1f} mA (min {i_r.min():.1f}, max {i_r.max():.1f})")
        print(f"          Vbus_L {v_l.min():.3f}..{v_l.max():.3f} V; Vbus_R {v_r.min():.3f}..{v_r.max():.3f} V")
        print(f"[Encoder] L: {int(slow['enc_l'][0])} -> {int(slow['enc_l'][-1])}   R: {int(slow['enc_r'][0])} -> {int(slow['enc_r'][-1])}")
        checks.append(("Vbus hai INA226 hợp lý (> 1 V)", bool(v_l.mean() > 1 and v_r.mean() > 1),
                       f"L {v_l.mean():.2f} V, R {v_r.mean():.2f} V"))

    if args.plot:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
            for a, dt, nm in ((ax[0], dt_imu, "IMU"), (ax[1], dt_slow, "SLOW")):
                if len(dt):
                    a.hist(dt, bins=100, log=True)
                a.set_title(f"dt {nm} [ms]")
            out = args.file.rsplit(".", 1)[0] + "_timing.png"
            fig.tight_layout()
            fig.savefig(out, dpi=120)
            print(f"\nĐã lưu {out}")
        except Exception as e:
            print(f"Không vẽ được: {e}")

    print("\n===== KẾT QUẢ =====")
    ok_all = True
    for name, ok, info in checks:
        ok_all &= bool(ok)
        print(f"{'ĐẠT ' if ok else 'TRƯỢT'}  {name}   [{info}]")
    print("\nTỔNG: " + ("ĐẠT" if ok_all else "CHƯA ĐẠT"))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
