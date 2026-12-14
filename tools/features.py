#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.signal import savgol_filter

import motor_model as mm
import trnlog

NOM_DT = 0.005
WIN, STRIDE, SETTLE, SG_WIN, SG_POLY = 200, 100, 80, 11, 3
HALF = SG_WIN // 2
FS_IMU, NFFT = 1000.0, 1024
IMU_N_MIN, IMU_N_MAX, IMU_GAP_US = 950, 1024, 3000
SLOW_GAP_US = 7500
BAND_EDGES = (2, 8, 20, 51, 102, 205)
MIN_DUTY = 0.2
MIN_VALID_FRAC = 0.95

NAMES = (
    ["acc_mean_x", "acc_mean_y", "acc_mean_z", "acc_std_x", "acc_std_y", "acc_std_z",
     "gyr_std_x", "gyr_std_y", "gyr_mean_z", "gyr_std_z", "az_kurt", "az_p2p"]
    + [f"az_band{i}" for i in range(5)] + [f"ax_band{i}" for i in range(5)] + ["az_centroid_hz", "az_rot_l", "az_rot_r"]
    + ["tq_rot_l", "tq_rot_r", "tq_mean_l", "tq_mean_r", "tq_asym", "tq_std_l", "tq_std_r", "e_l", "e_r",
       "omega_l", "omega_r", "duty_l", "duty_r", "i_l", "i_r", "vbus", "yaw_slip"]
)
assert len(NAMES) == 42 and len(set(NAMES)) == 42
IDX = {n: i for i, n in enumerate(NAMES)}
GROUPS = {
    "IMU_TIME": NAMES[0:12],
    "IMU_FREQ": NAMES[12:25],
    "MOTOR": ["tq_rot_l", "tq_rot_r", "tq_mean_l", "tq_mean_r", "tq_asym", "tq_std_l", "tq_std_r", "e_l", "e_r", "omega_l", "omega_r", "i_l", "i_r"],
    "CTX": ["duty_l", "duty_r"],
    "FUSION": ["yaw_slip"],
    "NUISANCE": ["vbus"],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(NAMES)

DEFAULT_GEOMETRY = dict(wheel_radius_m=0.032, track_m=0.14, gz_sign=1.0, measured=False)


def cols(*groups_or_names):
    out = []
    for g in groups_or_names:
        out += GROUPS[g] if g in GROUPS else [g]
    return [IDX[n] for n in dict.fromkeys(out)]


class Prep:
    def __init__(self, sess, params, geometry=None):
        self.sess = sess
        s, im = sess.slow, sess.imu
        self.geometry = {**DEFAULT_GEOMETRY, **(geometry or params.get("geometry", {}))}
        self.tu_slow = np.round(s["t"] * 1e6).astype(np.int64)
        self.tu_imu = np.round(im["t"] * 1e6).astype(np.int64)
        self.acc, self.gyro = im["acc"], im["gyro"]
        N = len(s["t"])
        bad = np.zeros(N, dtype=bool)
        for g in np.nonzero(np.diff(self.tu_slow) > SLOW_GAP_US)[0]:
            bad[max(0, g - SG_WIN): g + SG_WIN + 1] = True
        self.valid = ~bad & ~s["read_error"]
        self.omega, self.alpha, self.tq, self.e = {}, {}, {}, {}
        for w in ("l", "r"):
            wp = params["wheels"][w]
            theta = s["enc_" + w].astype(np.float64) * wp["enc_sign"] * 2 * np.pi / params["cpr"]
            self.omega[w] = savgol_filter(theta, SG_WIN, SG_POLY, deriv=1, delta=NOM_DT)
            self.alpha[w] = savgol_filter(theta, SG_WIN, SG_POLY, deriv=2, delta=NOM_DT)
            d = s["duty_" + w]
            tq = np.zeros(N)
            ok = np.abs(d) >= 0.1
            tq[ok] = mm.load_torque_estimate(d[ok], s["i_" + w][ok], self.omega[w][ok], self.alpha[w][ok], wp) * 1e3
            self.tq[w] = tq
            pred = mm.predict_supply_current(d, s["v_" + w], self.omega[w], wp)
            self.e[w] = (s["i_" + w] - pred) * 1e3


def sg_coeffs():
    from scipy.signal import savgol_coeffs
    return (savgol_coeffs(SG_WIN, SG_POLY, deriv=1, delta=NOM_DT, use="dot"), savgol_coeffs(SG_WIN, SG_POLY, deriv=2, delta=NOM_DT, use="dot"))


def amp_at(x, w, f, fs):
    n = np.arange(len(x))
    z = np.sum(w * x * np.exp(-2j * np.pi * f * n / fs))
    return 2.0 * abs(z) / np.sum(w)


def _stats(x):
    m = x.mean()
    d = x - m
    m2 = float(np.mean(d * d))
    m4 = float(np.mean(d ** 4))
    return m, np.sqrt(m2), (m4 / (m2 * m2) - 3.0) if m2 > 1e-12 else 0.0


def _bands(x):
    N = len(x)
    w = np.hanning(N)
    X = np.fft.rfft((x - x.mean()) * w, NFFT)
    P = X.real ** 2 + X.imag ** 2
    S = float(np.sum(w * w))
    b = np.array([2.0 * P[lo:hi].sum() / (NFFT * S) for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:])])
    k = np.arange(BAND_EDGES[0], BAND_EDGES[-1])
    pk = P[BAND_EDGES[0]:BAND_EDGES[-1]]
    cen = float(np.sum(k * FS_IMU / NFFT * pk) / max(float(pk.sum()), 1e-30))
    return np.log10(b + 1e-10), cen


def window_features(prep: Prep, a: int, duty_l: float, duty_r: float):
    b = a + WIN
    s = prep.sess.slow
    if a < HALF or b + HALF > len(s["t"]):
        return None, "sát đầu/cuối phiên"
    if prep.valid[a:b].mean() < MIN_VALID_FRAC:
        return None, "mẫu không hợp lệ"
    t0 = prep.tu_slow[a]
    i0 = int(np.searchsorted(prep.tu_imu, t0, side="left"))
    i1 = int(np.searchsorted(prep.tu_imu, t0 + 1_000_000, side="left"))
    n = i1 - i0
    if n < IMU_N_MIN or n > IMU_N_MAX:
        return None, "số mẫu IMU ngoài khoảng"
    if np.diff(prep.tu_imu[i0:i1]).max() > IMU_GAP_US:
        return None, "IMU có khoảng trống"
    acc, gyr = prep.acc[i0:i1], prep.gyro[i0:i1]
    f = np.zeros(42)
    for k in range(3):
        m, sd, _ = _stats(acc[:, k])
        f[k], f[3 + k] = m, sd
    for k, j in ((0, 6), (1, 7), (2, 9)):
        f[j] = _stats(gyr[:, k])[1]
    f[8] = _stats(gyr[:, 2])[0]
    f[10] = _stats(acc[:, 2])[2]
    f[11] = float(acc[:, 2].max() - acc[:, 2].min())
    baz, cen = _bands(acc[:, 2])
    bax, _ = _bands(acc[:, 0])
    f[12:17], f[17:22], f[22] = baz, bax, cen
    om = {w: prep.omega[w][a:b] for w in ("l", "r")}
    f_rot = {w: abs(float(om[w].mean())) / (2 * np.pi) for w in ("l", "r")}
    hz = np.hanning(n)
    az0 = acc[:, 2] - acc[:, 2].mean()
    f[23] = amp_at(az0, hz, f_rot["l"], FS_IMU)
    f[24] = amp_at(az0, hz, f_rot["r"], FS_IMU)
    hs = np.hanning(WIN)
    tq = {w: prep.tq[w][a:b] for w in ("l", "r")}
    f[25] = amp_at(tq["l"] - tq["l"].mean(), hs, f_rot["l"], 1.0 / NOM_DT)
    f[26] = amp_at(tq["r"] - tq["r"].mean(), hs, f_rot["r"], 1.0 / NOM_DT)
    f[27], f[28] = float(tq["l"].mean()), float(tq["r"].mean())
    f[29] = f[27] - f[28]
    f[30], f[31] = float(tq["l"].std()), float(tq["r"].std())
    f[32], f[33] = float(prep.e["l"][a:b].mean()), float(prep.e["r"][a:b].mean())
    f[34], f[35] = float(om["l"].mean()), float(om["r"].mean())
    f[36], f[37] = duty_l, duty_r
    f[38], f[39] = float(s["i_l"][a:b].mean()), float(s["i_r"][a:b].mean())
    f[40] = 0.5 * float(s["v_l"][a:b].mean() + s["v_r"][a:b].mean())
    g = prep.geometry
    f[41] = np.radians(f[8]) - g["gz_sign"] * g["wheel_radius_m"] * (f[35] - f[34]) / g["track_m"]
    return f, None


def enumerate_windows(sess):
    s = sess.slow
    key = s["pwm_l"].astype(np.int64) * 100003 + s["pwm_r"].astype(np.int64)
    out = []
    for run_id, (i0, i1) in enumerate(trnlog.constant_runs(key)):
        if s["coast_l"][i0] or s["coast_r"][i0]:
            continue
        dl, dr = float(s["duty_l"][i0]), float(s["duty_r"][i0])
        if min(abs(dl), abs(dr)) < MIN_DUTY:
            continue
        for a in range(i0 + SETTLE, i1 - WIN + 1, STRIDE):
            out.append((a, dl, dr, run_id))
    return out


def session_dataset(sess, params, geometry=None):
    prep = Prep(sess, params, geometry)
    X, meta, skipped = [], [], {}
    for a, dl, dr, run in enumerate_windows(sess):
        f, why = window_features(prep, a, dl, dr)
        if f is None:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        X.append(f)
        meta.append((a, run, float(sess.slow["t"][a])))
    return (np.array(X).reshape(-1, 42), meta, skipped)


def build_dataset(manifest_path, params_path, geometry_path=None, log=print):
    rows = trnlog.read_manifest(manifest_path)
    params = mm.load_params(params_path)
    geometry = json.load(open(geometry_path, encoding="utf-8")) if geometry_path else None
    if not (geometry or params.get("geometry")):
        log("CẢNH BÁO: chưa có hình học (bán kính bánh, khoảng cách hai bánh, dấu gz). Dùng giá trị mặc định CHƯA ĐO: "
            "đặc trưng yaw_slip chỉ có giá trị tương đối. Chạy bringup_check.py spin để biết dấu gz.")
    import residual_a0 as a0
    Xs, M, sessions = [], [], []
    for r in rows:
        if r["role"] == "calib" or r["terrain"] == "air":
            continue
        sess = trnlog.load_session(r["path"])
        sessions.append(sess)
        X, meta, skipped = session_dataset(sess, params, geometry)
        rint = a0.internal_resistance(sess, params)
        for k, (a, run, t0) in enumerate(meta):
            M.append(dict(session=r["session_id"], terrain=r["terrain"], fault=r["fault"], role=r["role"], run=run, t0=t0,
                          date=r.get("date", ""), battery_v=r.get("battery_v_start", ""), rint=float("nan") if rint is None else rint))
        Xs.append(X)
        log(f"  {r['session_id']:>6s} {r['terrain']:>15s} {r['fault']:>15s} {r['role']:>5s}: {len(meta)} cửa sổ" + (f"  (bỏ: {skipped})" if skipped else ""))
    X = np.concatenate(Xs) if Xs else np.zeros((0, 42))
    return X, M


DATASET_CSV = "dataset.csv"
DATASET_META = ("session", "role", "terrain", "terrain_orig", "fault", "run", "rint", "date")
MERGE = {"tile": "smooth", "wood": "smooth"}


def _fmt(v):
    return repr(float(v)) if isinstance(v, (float, np.floating)) else str(v)


def write_csv(path, X, M, meta=DATASET_META):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(meta) + list(NAMES))
        for x, m in zip(X, M):
            w.writerow([_fmt(m.get(k, "")) for k in meta] + [repr(float(v)) for v in x])


def read_csv(path):
    import csv
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f)
        head = next(r)
        rows = list(r)
    nm = [h for h in head if h in NAMES]
    assert nm == list(NAMES), f"{path}: cột đặc trưng khác định nghĩa features.py: dựng lại"
    j0 = head.index(NAMES[0])
    X = np.array([[float(v) for v in row[j0:]] for row in rows], dtype=np.float64).reshape(-1, len(NAMES))
    M = []
    for row in rows:
        d = dict(zip(head[:j0], row[:j0]))
        M.append(dict(session=d["session"], terrain=d["terrain"], terrain_orig=d.get("terrain_orig", d["terrain"]), fault=d["fault"],
                      role=d["role"], run=int(float(d["run"])), rint=_float_or_nan(d.get("rint", "")), date=d.get("date", "")))
    if not np.isfinite(X).all():
        bad = int((~np.isfinite(X)).any(1).sum())
        raise ValueError(f"{path}: {bad} cửa sổ có giá trị NaN/vô cực trong đặc trưng: dựng lại dataset")
    return X, M


def _float_or_nan(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def save_dataset(path, X, M):
    import os
    if path.lower().endswith(".csv"):
        out = path
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    else:
        os.makedirs(path, exist_ok=True)
        out = os.path.join(path, DATASET_CSV)
    for m in M:
        m.setdefault("terrain_orig", m["terrain"])
        m["terrain"] = MERGE.get(m["terrain_orig"], m["terrain_orig"])
    write_csv(out, X, M)
    return out


def load_dataset(path):
    import os
    if os.path.isdir(path):
        path = os.path.join(path, DATASET_CSV)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"không thấy dataset: {path}")
    return read_csv(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--params", required=True)
    ap.add_argument("--geometry", default=None, help="JSON: wheel_radius_m, track_m, gz_sign (đo thật; gz_sign từ bringup_check.py spin)")
    ap.add_argument("--out", default="dataset", help="thư mục ra (ghi <out>/dataset.csv) hoặc đường dẫn tệp .csv")
    a = ap.parse_args()
    X, M = build_dataset(a.manifest, a.params, a.geometry)
    out = save_dataset(a.out, X, M)
    print(f"đã ghi {out}: {len(X)} cửa sổ x {X.shape[1]} đặc trưng")


if __name__ == "__main__":
    main()
