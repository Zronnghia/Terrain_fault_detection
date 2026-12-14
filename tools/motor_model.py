from __future__ import annotations

import json

import numpy as np
from scipy.signal import savgol_filter

TANH_SCALE = 5.0


def kinematics(sess, wheel: str, cpr: float, sign: float = 1.0, win: int = 11, poly: int = 3):
    t = sess.slow["t"]
    theta = sess.slow["enc_" + wheel].astype(np.float64) * sign * 2 * np.pi / cpr
    dts = np.diff(t)
    dt = float(np.median(dts))
    w = savgol_filter(theta, win, poly, deriv=1, delta=dt)
    a = savgol_filter(theta, win, poly, deriv=2, delta=dt)
    bad = np.zeros(len(t), dtype=bool)
    for g in np.nonzero(dts > 1.5 * dt)[0]:
        bad[max(0, g - win): g + win + 1] = True
    return w, a, ~bad


def align(t: np.ndarray, x: np.ndarray, tau_s: float) -> np.ndarray:
    return np.interp(t + tau_s, t, x)


def predict_supply_current(duty, vbus, omega, p: dict):
    duty = np.asarray(duty, dtype=np.float64)
    return (duty * duty * vbus - p["Ke"] * duty * omega - p["Vbr"] * np.abs(duty)) / p["R"] + p["I0"]


def motor_current(duty, vbus, omega, p: dict):
    return (duty * vbus - p["Ke"] * omega - p["Vbr"] * np.sign(duty)) / p["R"]


def load_torque_estimate(duty, i_supply, omega, alpha, p: dict):
    duty = np.asarray(duty, dtype=np.float64)
    im = (i_supply - p["I0"]) / duty
    tau = p["Ke"] * im - p["J"] * alpha - p["b"] * omega - p["tc"] * smooth_sign(omega)
    return tau * np.sign(duty)


def smooth_sign(w):
    return np.tanh(TANH_SCALE * np.asarray(w))


def load_params(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def wheel_signal_set(sess, wheel: str, params: dict):
    wp = params["wheels"][wheel]
    s = sess.slow
    w, a, valid = kinematics(sess, wheel, params["cpr"], wp["enc_sign"])
    t = s["t"]
    tau = wp["lag_ms"] * 1e-3
    return dict(t=t, duty=s["duty_" + wheel], coast=s["coast_" + wheel],
                vbus=align(t, s["v_" + wheel], tau), i=align(t, s["i_" + wheel], tau),
                omega=w, alpha=a, valid=valid & ~s["read_error"])
