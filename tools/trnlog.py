from __future__ import annotations

import csv
import hashlib
import os
import struct
from dataclasses import dataclass, field

import numpy as np

HDR = struct.Struct("<4sHHfffIHHHH")
REC_DT = np.dtype([("type", "u1"), ("flags", "u1"), ("t_us", "<u4"), ("raw", "u1", 26)])
IMU_DT = np.dtype([(n, "<i2") for n in ("ax", "ay", "az", "temp", "gx", "gy", "gz")])
SLOW_DT = np.dtype([("enc_l", "<i4"), ("enc_r", "<i4"), ("shunt_l", "<i2"), ("shunt_r", "<i2"),
                    ("vbus_l", "<u2"), ("vbus_r", "<u2"), ("pwm_l", "<i2"), ("pwm_r", "<i2")])
ST_DT = np.dtype([("q_dropped", "<u4"), ("imu_missed", "<u4"), ("sd_write_max_us", "<u4"), ("slow_late", "<u4")])
AD_DT = np.dtype([("mode", "u1"), ("state", "u1"), ("terrain", "i1"), ("conf_pct", "u1"), ("faults", "<u2"),
                  ("g_l", "<i2"), ("g_r", "<i2"), ("rint_mohm", "<i2"), ("voc_cv", "<i2"), ("trim_milli", "<i2"),
                  ("cap_cent", "<i2"), ("duty_l", "<i2"), ("duty_r", "<i2"), ("decisions", "<u2")])
assert AD_DT.itemsize == 24
V_BUS_MIN, V_BUS_MAX = 5.0, 14.0
assert HDR.size == 32 and REC_DT.itemsize == 32 and IMU_DT.itemsize == 14 and SLOW_DT.itemsize == 20 and ST_DT.itemsize == 16

PWM_COAST = 32767


@dataclass
class Session:
    path: str
    meta: dict
    imu: dict = field(default_factory=dict)
    slow: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)
    adapt: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        t = self.slow["t"]
        return float(t[-1] - t[0]) if len(t) > 1 else 0.0


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode(rec, typ, dt):
    sel = rec[rec["type"] == typ]
    if len(sel) == 0:
        return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=dt), np.zeros(0, dtype=np.int64)
    raw = np.ascontiguousarray(sel["raw"][:, : dt.itemsize])
    return sel["t_us"], sel["flags"], np.frombuffer(raw.tobytes(), dtype=dt), np.nonzero(rec["type"] == typ)[0]


def load_session(path: str) -> Session:
    with open(path, "rb") as f:
        head = f.read(HDR.size)
        body = f.read()
    if len(head) < HDR.size:
        raise ValueError(f"{path}: file quá ngắn")
    magic, ver, rec_size, a_lsb, g_lsb, shunt_ohm, t0, imu_hz, slow_hz, sh_nv, bus_uv = HDR.unpack(head)
    if magic != b"TRN1" or rec_size != 32 or ver != 2:
        raise ValueError(f"{path}: không đúng định dạng (magic={magic!r}, version={ver}, rec_size={rec_size})")
    n = len(body) // 32
    rec = np.frombuffer(body[: n * 32], dtype=REC_DT)
    valid = (rec["type"] >= 1) & (rec["type"] <= 4)
    n_invalid = int(n - valid.sum())
    rec = rec[valid]
    meta = dict(version=ver, accel_lsb_per_g=a_lsb, gyro_lsb_per_dps=g_lsb, shunt_ohm=shunt_ohm, t0_us=t0,
                imu_hz=imu_hz, slow_hz=slow_hz, shunt_lsb_nv=sh_nv, bus_lsb_uv=bus_uv, n_records=len(rec),
                invalid_records=n_invalid, trailing_bytes=len(body) - n * 32)

    t_all = rec["t_us"].astype(np.int64)
    d = np.diff(t_all)
    d = ((d + 2**31) % 2**32) - 2**31
    t_s = np.concatenate([[0], np.cumsum(d)]) / 1e6
    t_s = t_s - t_s.min()

    s = Session(path=path, meta=meta)

    tu, fl, d_imu, idx = _decode(rec, 1, IMU_DT)
    if len(d_imu):
        ts = t_s[idx]
        s.imu = dict(
            t=ts, flags=fl,
            acc=np.stack([d_imu["ax"], d_imu["ay"], d_imu["az"]], 1).astype(np.float64) / a_lsb,
            gyro=np.stack([d_imu["gx"], d_imu["gy"], d_imu["gz"]], 1).astype(np.float64) / g_lsb,
            temp_c=d_imu["temp"].astype(np.float64) / 340.0 + 36.53,
        )
    tu, fl, d_slow, idx = _decode(rec, 2, SLOW_DT)
    if len(d_slow):
        ts = t_s[idx]
        i_scale = sh_nv * 1e-9 / shunt_ohm
        pwm_l = d_slow["pwm_l"].astype(np.int32)
        pwm_r = d_slow["pwm_r"].astype(np.int32)
        coast_l, coast_r = pwm_l == PWM_COAST, pwm_r == PWM_COAST
        s.slow = dict(
            t=ts, flags=fl,
            enc_l=d_slow["enc_l"].astype(np.int64), enc_r=d_slow["enc_r"].astype(np.int64),
            i_l=d_slow["shunt_l"].astype(np.float64) * i_scale, i_r=d_slow["shunt_r"].astype(np.float64) * i_scale,
            v_l=d_slow["vbus_l"].astype(np.float64) * bus_uv * 1e-6, v_r=d_slow["vbus_r"].astype(np.float64) * bus_uv * 1e-6,
            pwm_l=pwm_l, pwm_r=pwm_r, coast_l=coast_l, coast_r=coast_r,
            duty_l=np.where(coast_l, 0.0, pwm_l / 255.0), duty_r=np.where(coast_r, 0.0, pwm_r / 255.0),
            read_error=(fl & 1).astype(bool),
        )
        vl, vr = s.slow["v_l"], s.slow["v_r"]
        glitch = (vl < V_BUS_MIN) | (vl > V_BUS_MAX) | (vr < V_BUS_MIN) | (vr > V_BUS_MAX)
        meta["read_error_flagged"] = int(s.slow["read_error"].sum())
        meta["read_error_unflagged_vbus"] = int((glitch & ~s.slow["read_error"]).sum())
        s.slow["read_error"] = s.slow["read_error"] | glitch
        bad = s.slow["read_error"]
        if bad.any():
            first = int(np.argmax(~bad)) if (~bad).any() else 0
            idx = np.where(~bad, np.arange(len(bad)), first)
            np.maximum.accumulate(idx, out=idx)
            for k in ("i_l", "i_r", "v_l", "v_r"):
                s.slow[k] = s.slow[k][idx]
    tu, fl, d_st, idx = _decode(rec, 3, ST_DT)
    if len(d_st):
        s.status = dict(t=t_s[idx], **{k: d_st[k].astype(np.int64) for k in d_st.dtype.names})

    tu, fl, d_ad, idx = _decode(rec, 4, AD_DT)
    if len(d_ad):
        s.adapt = dict(
            t=t_s[idx], mode=d_ad["mode"].astype(int), state=d_ad["state"].astype(int), terrain=d_ad["terrain"].astype(int),
            conf=d_ad["conf_pct"] / 100.0, faults=d_ad["faults"].astype(int),
            g_l=d_ad["g_l"] / 1000.0, g_r=d_ad["g_r"] / 1000.0, rint=d_ad["rint_mohm"] / 1000.0, voc=d_ad["voc_cv"] / 100.0,
            yaw_trim=d_ad["trim_milli"] / 1000.0, speed_cap=d_ad["cap_cent"] / 100.0,
            duty_l=d_ad["duty_l"] / 1000.0, duty_r=d_ad["duty_r"] / 1000.0, decisions=d_ad["decisions"].astype(int),
        )

    return s


def wheel_omega(sess: Session, wheel: str, cpr: float, sign: float = 1.0, half: int = 2) -> np.ndarray:
    t = sess.slow["t"]
    n = sess.slow["enc_" + wheel].astype(np.float64)
    N = len(t)
    k = np.arange(N)
    a = np.clip(k - half, 0, N - 1)
    b = np.clip(k + half, 0, N - 1)
    dt = t[b] - t[a]
    dt[dt <= 0] = np.nan
    w = (n[b] - n[a]) / dt * (2 * np.pi / cpr) * sign
    return np.nan_to_num(w)


def constant_runs(x: np.ndarray, coast: np.ndarray | None = None, min_len: int = 1):
    key = x.astype(np.int64) * 2 + (coast.astype(np.int64) if coast is not None else 0)
    change = np.nonzero(np.diff(key) != 0)[0] + 1
    edges = np.concatenate([[0], change, [len(x)]])
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b - a >= min_len]


def read_manifest(path: str) -> list[dict]:
    base = os.path.dirname(os.path.abspath(path))
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        head = f.readline()
        f.seek(0)
        delim = ";" if head.count(";") > head.count(",") else ","
        reader = csv.DictReader(f, delimiter=delim)
        missing = {"file", "session_id", "terrain", "fault", "role"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest thiếu cột: {sorted(missing)} (cột tìm thấy: {reader.fieldnames})")
        for r in reader:
            if not r.get("file"):
                continue
            r = {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
            r["path"] = r["file"] if os.path.isabs(r["file"]) else os.path.join(base, r["file"])
            rows.append(r)
    return rows
