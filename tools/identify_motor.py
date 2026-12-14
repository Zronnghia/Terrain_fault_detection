#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime
import json
import sys

import numpy as np
from scipy.optimize import curve_fit

import motor_model as mm
import trnlog


def robust_lstsq(X, y, iters=25, k=1.5):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    for _ in range(iters):
        r = y - X @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        a = np.abs(r) / (k * s)
        w = np.where(a <= 1, 1.0, 1.0 / a)
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    r = y - X @ beta
    return beta, 1.4826 * np.median(np.abs(r - np.median(r)))


def estimate_lag(sessions, min_step=0.25, min_dI=0.05):
    fs, deltas = [], []
    for s in sessions:
        t = s.slow["t"]
        deltas.append(np.median(np.diff(t)))
        for w in ("l", "r"):
            d, c, I = s.slow["duty_" + w], s.slow["coast_" + w], s.slow["i_" + w]
            idx = np.nonzero((np.abs(np.diff(d)) >= min_step) & ~c[1:] & ~c[:-1])[0] + 1
            for k in idx:
                if k < 2 or k + 3 >= len(d):
                    continue
                if not (d[k + 1] == d[k] and d[k + 2] == d[k] and d[k - 1] == d[k - 2]):
                    continue
                dI = I[k + 1] - I[k - 1]
                if abs(dI) < min_dI:
                    continue
                fs.append(float(np.clip((I[k] - I[k - 1]) / dI, 0, 1)))
    if len(fs) < 12:
        return None
    fs = np.array(fs)
    delta = float(np.median(deltas))
    rng = np.random.default_rng(0)
    boots = [delta * (1 - fs[rng.integers(0, len(fs), len(fs))].mean()) for _ in range(500)]
    lo, hi = float(np.mean(fs < 0.2)), float(np.mean(fs > 0.8))
    return dict(tau_s=delta * (1 - fs.mean()), std_s=float(np.std(boots)), n=len(fs), frac_mean=float(fs.mean()), fs=fs,
                spread=float(np.std(fs)), frac_low=lo, frac_high=hi, reliable=(lo >= 0.10 and hi >= 0.10))


def gather_driven(sessions, wheel, cpr, sign, tau_s, min_duty=0.15, skip=2, drop_last=1):
    segs = []
    for si, s in enumerate(sessions):
        w, a, valid = mm.kinematics(s, wheel, cpr, sign)
        t = s.slow["t"]
        I = mm.align(t, s.slow["i_" + wheel], tau_s)
        V = mm.align(t, s.slow["v_" + wheel], tau_s)
        duty, coast = s.slow["duty_" + wheel], s.slow["coast_" + wheel]
        for i0, i1 in trnlog.constant_runs(s.slow["pwm_" + wheel], coast):
            if coast[i0] or abs(duty[i0]) < min_duty:
                continue
            sl = slice(i0 + skip, i1 - drop_last)
            m = valid[sl]
            if m.sum() < 8:
                continue
            ww = w[sl][m]
            segs.append(dict(duty=duty[sl][m], vbus=V[sl][m], w=ww, I=I[sl][m], alpha=a[sl][m], sess=si, n=len(ww),
                             w_end=float(np.mean(ww[-max(1, int(0.4 * len(ww))):]))))
    return segs


def _design(segs, brush):
    D = np.concatenate([g["duty"] for g in segs])
    V = np.concatenate([g["vbus"] for g in segs])
    W = np.concatenate([g["w"] for g in segs])
    y = np.concatenate([g["I"] for g in segs])
    cols = [D * D * V, -D * W] + ([-np.abs(D)] if brush else []) + [np.ones_like(D)]
    return np.stack(cols, 1), y


def _params_from_beta(beta, brush):
    a, c = beta[0], beta[1]
    g = beta[2] if brush else 0.0
    return dict(R=1 / a, Ke=c / a, Vbr=g / a, I0=float(beta[-1]))


def fit_steady(segs, brush):
    X, y = _design(segs, brush)
    beta, scale = robust_lstsq(X, y)
    p = _params_from_beta(beta, brush)
    cond = np.linalg.cond(X / np.linalg.norm(X, axis=0))
    rng = np.random.default_rng(1)
    boots = []
    for _ in range(200):
        pick = [segs[i] for i in rng.integers(0, len(segs), len(segs))]
        try:
            Xb, yb = _design(pick, brush)
            bb, _ = robust_lstsq(Xb, yb, iters=8)
            boots.append(_params_from_beta(bb, brush))
        except Exception:
            pass
    std = {k: float(np.std([b[k] for b in boots])) for k in p} if boots else {k: float("nan") for k in p}
    return p, std, float(scale), float(cond)


def fit_dynamics(sessions, wheel, cpr, sign, tau_s, p, min_duty=0.25, guard=3):
    rows_x, rows_y = [], []
    rows_xm = []
    for s in sessions:
        w, a, valid = mm.kinematics(s, wheel, cpr, sign)
        t = s.slow["t"]
        I = mm.align(t, s.slow["i_" + wheel], tau_s)
        V = mm.align(t, s.slow["v_" + wheel], tau_s)
        duty, coast, pwm = s.slow["duty_" + wheel], s.slow["coast_" + wheel], s.slow["pwm_" + wheel]
        near_change = np.zeros(len(t), dtype=bool)
        for k in np.nonzero(np.diff(pwm) != 0)[0] + 1:
            near_change[max(0, k - guard): k + guard + 1] = True
        m = valid & ~coast & (np.abs(duty) >= min_duty) & ~near_change
        im_meas = (I[m] - p["I0"]) / duty[m]
        im_mod = mm.motor_current(duty[m], V[m], w[m], p)
        rows_x.append(np.stack([im_meas, w[m], mm.smooth_sign(w[m])], 1))
        rows_xm.append(np.stack([im_mod, w[m], mm.smooth_sign(w[m])], 1))
        rows_y.append(a[m])
    if not rows_y:
        return None
    X, Xm, y = np.concatenate(rows_x), np.concatenate(rows_xm), np.concatenate(rows_y)
    if len(y) < 200:
        return None
    b1, sc = robust_lstsq(X, y)
    b2, _ = robust_lstsq(Xm, y)
    return dict(kt_over_j=float(b1[0]), b_over_j=float(-b1[1]), tc_over_j=float(-b1[2]),
                kt_over_j_model=float(b2[0]), b_over_j_model=float(-b2[1]), tc_over_j_model=float(-b2[2]),
                alpha_resid_rad_s2=float(sc), n=int(len(y)))


def _coast_curve(t, w0, beta, gamma):
    y = (w0 + gamma / beta) * np.exp(-beta * t) - gamma / beta
    return np.maximum(y, 0.0)


def fit_coast(sessions, wheel, cpr, sign, min_w0=5.0, min_len=40):
    fits, traces = [], []
    for s in sessions:
        w, _, valid = mm.kinematics(s, wheel, cpr, sign)
        t = s.slow["t"]
        coast, pwm = s.slow["coast_" + wheel], s.slow["pwm_" + wheel]
        for i0, i1 in trnlog.constant_runs(pwm, coast):
            if not coast[i0] or i0 < 6:
                continue
            w0 = float(np.median(w[i0 - 3: i0 + 1]))
            if abs(w0) < min_w0:
                continue
            sg = np.sign(w0)
            ww = w[i0:i1] * sg
            tt = t[i0:i1] - t[i0]
            end = np.nonzero(ww < 1.0)[0]
            end = int(end[0]) if len(end) else len(ww)
            if end < min_len or not valid[i0:i1][:end].all():
                continue
            try:
                popt, _ = curve_fit(_coast_curve, tt[:end], ww[:end], p0=(abs(w0), 1.0, 1.0),
                                    bounds=([0, 1e-3, 0], [100, 50, 200]))
            except Exception:
                continue
            fits.append(popt)
            traces.append((tt[:end], ww[:end], popt))
    if len(fits) < 2:
        return None, traces
    f = np.array(fits)
    return dict(b_over_j=float(np.median(f[:, 1])), tc_over_j=float(np.median(f[:, 2])),
                b_over_j_std=float(np.std(f[:, 1])), tc_over_j_std=float(np.std(f[:, 2])), n=len(f)), traces


def evaluate(sessions, wheel, params_w, cpr, tau_s, min_duty=0.1, guard=3):
    errs, ys, steady_errs = [], [], []
    for s in sessions:
        w, a, valid = mm.kinematics(s, wheel, cpr, params_w["enc_sign"])
        t = s.slow["t"]
        I = mm.align(t, s.slow["i_" + wheel], tau_s)
        V = mm.align(t, s.slow["v_" + wheel], tau_s)
        duty, coast, pwm = s.slow["duty_" + wheel], s.slow["coast_" + wheel], s.slow["pwm_" + wheel]
        near = np.zeros(len(t), dtype=bool)
        for k in np.nonzero(np.diff(pwm) != 0)[0] + 1:
            near[max(0, k - guard): k + guard + 1] = True
        m = valid & ~coast & (np.abs(duty) >= min_duty)
        e = I - mm.predict_supply_current(duty, V, w, params_w)
        errs.append(e[m & ~near])
        ys.append(I[m & ~near])
        steady_errs.append(e[m & ~near & (np.abs(a) < 2.0)])
    e, y, es = np.concatenate(errs), np.concatenate(ys), np.concatenate(steady_errs)
    ss_res, ss_tot = float(np.sum(e ** 2)), float(np.sum((y - y.mean()) ** 2))
    mad = lambda x: 1.4826 * float(np.median(np.abs(x - np.median(x))))
    return dict(r2=1 - ss_res / ss_tot, rmse_mA=1e3 * float(np.sqrt(np.mean(e ** 2))), bias_mA=1e3 * float(np.mean(e)),
                mad_mA=1e3 * mad(e), steady_mad_mA=1e3 * mad(es), n=int(len(e)))


def identify(paths, cpr, sign_l=None, sign_r=None, brush="auto", min_duty=0.15, log=print):
    sessions = [trnlog.load_session(p) for p in paths]
    warns = []
    for p, s in zip(paths, sessions):
        if s.duration_s < 30:
            warns.append(f"{p}: chỉ dài {s.duration_s:.0f} s, hồ sơ calib cần ~80 s")
        sat = max(np.abs(s.slow["i_l"]).max(), np.abs(s.slow["i_r"]).max()) / (32700 * s.meta["shunt_lsb_nv"] * 1e-9 / s.meta["shunt_ohm"])
        if sat >= 1.0:
            warns.append(f"{p}: INA226 bão hòa dải đo, số liệu dòng bị cắt: đổi điện trở shunt nhỏ hơn")

    LAG_PRIOR_S = 2.0e-3
    lag = estimate_lag(sessions)
    if lag is None:
        warns.append(f"không đủ bước nhảy PWM để ước lượng độ trễ: dùng giá trị lý thuyết {LAG_PRIOR_S*1e3:.1f} ms")
        tau = LAG_PRIOR_S
    elif not lag["reliable"]:
        warns.append(f"pha các bước nhảy PWM không ngẫu nhiên so với lưới 5 ms (tỉ lệ f<0,2 = {lag['frac_low']:.0%}, f>0,8 = {lag['frac_high']:.0%}, cần cả hai >= 10%): "
                     f"không ước lượng được độ trễ, dùng giá trị lý thuyết {LAG_PRIOR_S*1e3:.1f} ms. "
                     "Thu lại bằng run_protocol.py (có dither thời điểm lệnh)")
        tau = LAG_PRIOR_S
        lag = None
    else:
        tau = lag["tau_s"]
        log(f"[trễ] tau_eff = {tau*1e3:.2f} ± {lag['std_s']*1e3:.2f} ms  (n = {lag['n']} bước nhảy)")
        if tau > 4.5e-3 or tau < 0:
            warns.append(f"tau_eff = {tau*1e3:.1f} ms ngoài khoảng hợp lệ 0..5 ms của phương pháp: kiểm tra dữ liệu")

    out = dict(version=1, cpr=cpr, created=datetime.date.today().isoformat(),
               calibration_files=[dict(path=p, sha256=trnlog.sha256_of(p)) for p in paths], wheels={}, warnings=warns)
    traces_all = {}
    for wheel in ("l", "r"):
        sg = {"l": sign_l, "r": sign_r}[wheel]
        if sg is None:
            num = 0.0
            for s in sessions:
                w0 = trnlog.wheel_omega(s, wheel, cpr)
                m = ~s.slow["coast_" + wheel]
                num += float(np.sum(s.slow["duty_" + wheel][m] * w0[m]))
            sg = 1.0 if num >= 0 else -1.0
            log(f"[{wheel}] dấu encoder tự suy ra = {sg:+.0f}")
        segs = gather_driven(sessions, wheel, cpr, sg, tau, min_duty=min_duty)
        if len(segs) < 8:
            warns.append(f"[{wheel}] chỉ có {len(segs)} đoạn lệnh (< 8): thiếu dữ liệu, bỏ qua bánh này")
            continue
        wm = np.array([abs(g["w_end"]) for g in segs if g["n"] >= 100] or [0.0])
        p0, std0, sc0, cond0 = fit_steady(segs, brush=False)
        if brush == "auto":
            p1, std1, sc1, cond1 = fit_steady(segs, brush=True)
            use = (sc1 < 0.95 * sc0) and (p1["Vbr"] > 2 * std1["Vbr"]) and (0.05 < p1["Vbr"] < 3.0)
            p, std, sc, cond = (p1, std1, sc1, cond1) if use else (p0, std0, sc0, cond0)
            log(f"[{wheel}] sụt áp chổi than: {'giữ' if use else 'bỏ'} (sai số còn lại {sc0*1e3:.2f} -> {sc1*1e3:.2f} mA)")
        else:
            p, std, sc, cond = fit_steady(segs, brush == "on")
        v_nom = float(np.median(np.concatenate([g["vbus"] for g in segs])))
        w_noload = v_nom / p["Ke"] if p["Ke"] > 0 else float("nan")
        if wm.max() < 0.6 * w_noload:
            warns.append(f"[{wheel}] tốc độ dừng lớn nhất {wm.max():.1f} rad/s mới phủ {wm.max()/w_noload:.0%} tốc độ không tải")
        if cond > 300:
            warns.append(f"[{wheel}] ma trận thiết kế điều kiện xấu (cond = {cond:.0f}): R và Ke khó tách; "
                         "thêm khởi động từ trạng thái nghỉ, đảo chiều, hoặc thử tải/kẹt ngắn")
        if not (0.5 < p["R"] < 50 and 0 < p["Ke"] < 5):
            warns.append(f"[{wheel}] R_eff = {p['R']:.2f} ohm, Ke = {p['Ke']:.3f} nằm ngoài khoảng hợp lý: kiểm tra --cpr và SHUNT_OHM")
        wp = dict(enc_sign=sg, lag_ms=tau * 1e3, **p, std=std, steady_fit_scale_mA=sc * 1e3, design_cond=cond, n_segments=len(segs))

        dyn = fit_dynamics(sessions, wheel, cpr, sg, tau, p)
        if dyn:
            wp["dynamics"] = dyn
            wp["J"] = p["Ke"] / dyn["kt_over_j"] if dyn["kt_over_j"] > 0 else float("nan")
            wp["b"] = dyn["b_over_j"] * wp["J"]
            wp["tc"] = dyn["tc_over_j"] * wp["J"]
            wp["b_tc_source"] = "dynamics"
            wp["J_from_model_current"] = p["Ke"] / dyn["kt_over_j_model"] if dyn["kt_over_j_model"] > 0 else float("nan")
        else:
            warns.append(f"[{wheel}] không đủ dữ liệu cho bước động học")
        cs, traces = fit_coast(sessions, wheel, cpr, sg)
        traces_all[wheel] = traces
        if cs:
            wp["coast"] = cs
            if dyn and "J" in wp and wp["J"] == wp["J"]:
                wp["b"], wp["tc"] = cs["b_over_j"] * wp["J"], cs["tc_over_j"] * wp["J"]
                wp["b_tc_source"] = "coast_down"
            if dyn:
                rel = abs(cs["b_over_j"] - dyn["b_over_j"]) / max(cs["b_over_j"], 1e-9)
                relc = abs(cs["tc_over_j"] - dyn["tc_over_j"]) / max(cs["tc_over_j"], 1e-9)
                wp["coast_vs_dynamics_rel_diff"] = dict(b=rel, tc=relc)
                if rel > 0.5 or relc > 0.5:
                    warns.append(f"[{wheel}] ma sát từ thả trôi và từ động học lệch > 50% (b: {rel:.0%}, tc: {relc:.0%}): "
                                 "mô hình ma sát/điện chưa đủ, đừng tin J, b, tc")
        else:
            warns.append(f"[{wheel}] không đủ đoạn thả trôi để kiểm chứng chéo ma sát")
        out["wheels"][wheel] = wp

    if len(sessions) >= 2:
        out["validation_note"] = "kiểm định trên phiên cuối cùng, KHÔNG dùng để khớp tham số"
        fit_sessions, val_sessions = sessions[:-1], sessions[-1:]
        for wheel, wp in out["wheels"].items():
            segs = gather_driven(fit_sessions, wheel, cpr, wp["enc_sign"], tau)
            if len(segs) >= 8:
                pf, *_ = fit_steady(segs, brush=wp["Vbr"] != 0.0)
                pf = dict(enc_sign=wp["enc_sign"], **pf)
                wp["validation"] = evaluate(val_sessions, wheel, pf, cpr, tau)
    else:
        out["validation_note"] = "chỉ có 1 phiên: số liệu bên dưới là TRONG MẪU (lạc quan). Thu >= 2 phiên hiệu chuẩn khác ngày/pin"
    for wheel, wp in out["wheels"].items():
        wp["in_sample"] = evaluate(sessions, wheel, wp, cpr, tau)
    return out, sessions, traces_all, lag


def report(out, log=print):
    log("\n=== KẾT QUẢ NHẬN DẠNG ===")
    log(out["validation_note"])
    for wheel, wp in out["wheels"].items():
        s = wp["std"]
        log(f"\n[bánh {wheel.upper()}]  dấu encoder {wp['enc_sign']:+.0f}  ({wp['n_segments']} đoạn dừng)")
        log(f"  R_eff = {wp['R']:.3f} ± {s['R']:.3f} ohm   Ke = {wp['Ke']:.4f} ± {s['Ke']:.4f} V.s/rad   "
            f"Vbr = {wp['Vbr']:.3f} V   I0 = {wp['I0']*1e3:.1f} ± {s['I0']*1e3:.1f} mA")
        if "dynamics" in wp:
            d = wp["dynamics"]
            log(f"  Động học (n={d['n']}): Kt/J = {d['kt_over_j']:.1f}  b/J = {d['b_over_j']:.3f}  tc/J = {d['tc_over_j']:.2f}   "
                f"-> J = {wp['J']*1e3:.3f} g.m2 (từ dòng mô hình: {wp['J_from_model_current']*1e3:.3f})")
        if "coast" in wp:
            c = wp["coast"]
            log(f"  Thả trôi (n={c['n']}): b/J = {c['b_over_j']:.3f} ± {c['b_over_j_std']:.3f}  tc/J = {c['tc_over_j']:.2f} ± {c['tc_over_j_std']:.2f}")
        for key, lab in (("validation", "giữ lại"), ("in_sample", "trong mẫu")):
            if key in wp:
                v = wp[key]
                log(f"  Dòng nguồn ({lab}): R² = {v['r2']:.4f}  RMSE = {v['rmse_mA']:.2f} mA  bias = {v['bias_mA']:+.2f} mA  "
                    f"MAD = {v['mad_mA']:.2f} mA (dừng: {v['steady_mad_mA']:.2f})")
    if out["warnings"]:
        log("\nCẢNH BÁO:")
        for w in out["warnings"]:
            log("  - " + w)


def plot(out, sessions, traces_all, lag, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    if lag is not None:
        ax[0, 0].hist(lag["fs"], bins=12, range=(0, 1))
        ax[0, 0].set_title(f"phân số bước nhảy dòng ở mẫu đầu, tau_eff = {lag['tau_s']*1e3:.2f} ms")
    for r, wheel in enumerate(("l", "r")):
        if wheel not in out["wheels"]:
            continue
        wp = out["wheels"][wheel]
        s = sessions[0]
        sig = mm.wheel_signal_set(s, wheel, dict(cpr=out["cpr"], wheels=out["wheels"]))
        pred = mm.predict_supply_current(sig["duty"], sig["vbus"], sig["omega"], wp)
        m = ~sig["coast"]
        ax[r, 1].plot(sig["t"][m], sig["i"][m] * 1e3, lw=0.6, label="đo (đã căn trễ)")
        ax[r, 1].plot(sig["t"][m], pred[m] * 1e3, lw=0.6, label="mô hình")
        ax[r, 1].set_title(f"bánh {wheel.upper()}: dòng nguồn (mA)")
        ax[r, 1].legend()
        for tt, ww, popt in traces_all.get(wheel, []):
            ax[r, 2].plot(tt, ww, ".", ms=2)
            ax[r, 2].plot(tt, _coast_curve(tt, *popt), "k-", lw=0.7)
        ax[r, 2].set_title(f"bánh {wheel.upper()}: thả trôi, omega (rad/s)")
    ax[1, 0].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--cpr", type=float, required=True, help="số đếm encoder (x4) mỗi vòng trục ra, đo bằng bringup_check.py cpr")
    ap.add_argument("--sign-l", type=float, choices=(-1, 1), default=None)
    ap.add_argument("--sign-r", type=float, choices=(-1, 1), default=None)
    ap.add_argument("--brush", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--min-duty", type=float, default=0.15)
    ap.add_argument("--out", default="motor_params.json")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    out, sessions, traces, lag = identify(a.files, a.cpr, a.sign_l, a.sign_r, a.brush, a.min_duty)
    report(out)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"\nđã ghi {a.out}")
    if a.plot:
        png = a.out.rsplit(".", 1)[0] + "_identify.png"
        plot(out, sessions, traces, lag, png)
        print(f"đã ghi {png}")
    sys.exit(0 if out["wheels"] else 1)


if __name__ == "__main__":
    main()
