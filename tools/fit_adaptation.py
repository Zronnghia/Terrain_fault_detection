from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trnlog

MIN_RUN_S = 1.5
SKIP_S = 0.8
MIN_DUTY = 0.15
DEFAULTS = dict(k0=2.63, u0=0.31, rint=1.0, g_exp=0.95, g_tol=0.20)


def steady_points(sess, cpr_l, cpr_r):
    s = sess.slow
    t = s["t"]
    wl = trnlog.wheel_omega(sess, "l", cpr_l)
    wr = trnlog.wheel_omega(sess, "r", cpr_r)
    key = s["pwm_l"].astype(np.int64) * 100003 + s["pwm_r"].astype(np.int64)
    pts = []
    for i0, i1 in trnlog.constant_runs(key):
        if s["coast_l"][i0] or s["coast_r"][i0]:
            continue
        if t[i1 - 1] - t[i0] < MIN_RUN_S:
            continue
        a = int(np.searchsorted(t, t[i0] + SKIP_S))
        b = i1 - 2
        if b - a < 40 or s["read_error"][a:b].any():
            continue
        sl = slice(a, b)
        pts.append(dict(dl=float(s["duty_l"][i0]), dr=float(s["duty_r"][i0]), wl=float(wl[sl].mean()), wr=float(wr[sl].mean()),
                        vl=float(s["v_l"][sl].mean()), vr=float(s["v_r"][sl].mean()), il=float(s["i_l"][sl].mean()), ir=float(s["i_r"][sl].mean()),
                        sat=bool((np.abs(s["i_l"][sl]) > 0.81).any() or (np.abs(s["i_r"][sl]) > 0.81).any())))
    return pts


def fit_ff(points, wheel):
    d = np.array([abs(p["d" + wheel]) for p in points])
    v = np.array([p["v" + wheel] for p in points])
    w = np.array([p["w" + wheel] for p in points])
    sgn_ok = np.sign(w) == np.sign([p["d" + wheel] for p in points])
    m = (d >= MIN_DUTY) & sgn_ok
    if m.sum() < 4:
        return None
    x, y = d[m] * v[m], np.abs(w[m])
    k, b = np.polyfit(x, y, 1)
    res = y - (k * x + b)
    r2 = 1.0 - float(np.sum(res**2) / np.sum((y - y.mean()) ** 2))
    return dict(k0=float(k), u0=float(-b / k), r2=r2, rms=float(np.sqrt(np.mean(res**2))), n=int(m.sum()), n_wrong_sign=int((~sgn_ok & (d >= MIN_DUTY)).sum()))


def g_of(points, wheel, k0, u0):
    out = []
    for p in points:
        if np.sign(p["dl"]) != np.sign(p["dr"]):
            continue
        d, v, w = abs(p["d" + wheel]), p["v" + wheel], p["w" + wheel]
        pred = k0 * (d * v - u0)
        if d >= MIN_DUTY and pred > 1.0 and np.sign(w) == np.sign(p["d" + wheel]):
            out.append(abs(w) / pred)
    return out


def rint_of(points):
    pts = [(0.5 * (p["vl"] + p["vr"]), abs(p["il"]) + abs(p["ir"])) for p in points if not p["sat"]]
    if len(pts) < 4:
        return None
    v, i = np.array(pts).T
    if i.max() - i.min() < 0.1:
        return None
    return float(np.clip(-np.polyfit(i, v, 1)[0], 0.0, 6.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--cpr", type=float, default=897.6)
    ap.add_argument("--cpr-l", type=float, default=None)
    ap.add_argument("--cpr-r", type=float, default=None)
    ap.add_argument("--map", nargs="*", default=[], help="đổi tên nhãn cho khớp lớp của mô hình, ví dụ tile=smooth wood=smooth")
    ap.add_argument("--terrain-frac", action="append", default=[], help="name=hệ số (0.3..1) cho trần tốc độ và gia tốc của địa hình")
    ap.add_argument("--out-header", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "firmware", "src", "adapt_data.h"))
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    cpr_l = args.cpr_l or args.cpr
    cpr_r = args.cpr_r or args.cpr
    geo = json.load(open(args.geometry, encoding="utf-8"))
    rows = trnlog.read_manifest(args.manifest)
    mp = dict(kv.split("=") for kv in args.map)
    for r in rows:
        r["terrain"] = mp.get(r["terrain"], r["terrain"])
    warns = []

    calib = [r for r in rows if r["role"] == "calib" or r["terrain"] == "air"]
    healthy = [r for r in rows if r["role"] in ("train", "val") and r["fault"] == "none" and r["terrain"] != "air"]
    used_roles = sorted({r["role"] for r in calib + healthy})
    print(f"Phiên hiệu chuẩn: {len(calib)} | phiên khỏe train/val: {len(healthy)} | vai trò được đọc: {used_roles} (test và lỗi: không đọc)")

    cal_pts = []
    for r in calib:
        cal_pts += steady_points(trnlog.load_session(r["path"]), cpr_l, cpr_r)
    ff = {}
    for w, name in (("l", "trái"), ("r", "phải")):
        f = fit_ff(cal_pts, w)
        if f is None:
            warns.append(f"bánh {name}: không đủ điểm trạng thái dừng để khớp k0/u0, dùng mặc định {DEFAULTS['k0']}/{DEFAULTS['u0']}")
            ff[w] = dict(k0=DEFAULTS["k0"], u0=DEFAULTS["u0"], r2=None, rms=None, n=0, fitted=False)
            continue
        f["fitted"] = True
        ff[w] = f
        print(f"Feedforward bánh {name}: omega = {f['k0']:.3f} * (|duty|*Vbus - {f['u0']:.3f})   R2 = {f['r2']:.4f}  RMS = {f['rms']:.2f} rad/s  n = {f['n']} bậc")
        if f["r2"] < 0.99:
            warns.append(f"bánh {name}: R2 = {f['r2']:.3f} < 0.99: quan hệ omega-duty không tuyến tính tốt, kiểm tra cpr và dữ liệu hiệu chuẩn")
        if f["n_wrong_sign"]:
            warns.append(f"bánh {name}: {f['n_wrong_sign']} bậc có omega ngược dấu với duty: encoder đấu ngược hoặc cpr sai dấu. Lớp thích nghi sẽ khoá motor (cờ sensor_sign)")
    pairs = [(p["wl"], p["wr"]) for p in cal_pts if p["dl"] == p["dr"] and abs(p["dl"]) >= 0.5]
    if pairs:
        ratio = float(np.median([abs(a) / abs(b) for a, b in pairs if b]))
        print(f"Tham khảo: tỉ số omega_l/omega_r ở cùng duty (không tải) = {ratio:.3f}. Nếu hai motor giống nhau và cpr_r đúng thì cpr_l nên là {cpr_l * ratio:.1f} (đang dùng {cpr_l:.1f}); "
              "chỉ là gợi ý, kiểm bằng chạy một quãng đường biết trước.")

    per_terr = {}
    rints = []
    sess_used = []
    for r in healthy:
        pts = steady_points(trnlog.load_session(r["path"]), cpr_l, cpr_r)
        if not pts:
            continue
        sess_used.append(r["session_id"])
        gl, gr = g_of(pts, "l", ff["l"]["k0"], ff["l"]["u0"]), g_of(pts, "r", ff["r"]["k0"], ff["r"]["u0"])
        if gl and gr:
            per_terr.setdefault(r["terrain"], []).append((float(np.median(gl)), float(np.median(gr)), r["session_id"]))
        ri = rint_of(pts)
        if ri is not None:
            rints.append(ri)

    terr_rows, rel_all = [], []
    for name, lst in sorted(per_terr.items()):
        gl = np.array([a for a, _, _ in lst])
        gr = np.array([b for _, b, _ in lst])
        terr_rows.append(dict(name=name, g_l=float(np.median(gl)), g_r=float(np.median(gr)), n_sessions=len(lst), spread_l=float(gl.max() - gl.min()), spread_r=float(gr.max() - gr.min())))
        rel_all += list(gl / np.median(gl)) + list(gr / np.median(gr))
        if len(lst) < 3:
            warns.append(f"địa hình {name}: chỉ {len(lst)} phiên khỏe, g kỳ vọng chưa đáng tin (cần >= 3 phiên, nên >= 2 ngày)")
    if not terr_rows:
        warns.append("không có phiên khỏe train/val nào dùng được: bảng địa hình để trống, mọi g kỳ vọng = mặc định")

    g_default = float(np.median([x for t in terr_rows for x in (t["g_l"], t["g_r"])])) if terr_rows else DEFAULTS["g_exp"]
    if len(rel_all) >= 12:
        mad = float(np.median(np.abs(np.array(rel_all) - np.median(rel_all))))
        g_tol = float(np.clip(4.0 * 1.4826 * mad, 0.12, 0.35))
    else:
        g_tol = DEFAULTS["g_tol"]
        warns.append(f"ít hơn 12 điểm g khỏe: giữ dung sai g mặc định {g_tol}")
    rint = float(np.median(rints)) if rints else DEFAULTS["rint"]
    if not rints:
        warns.append("không ước lượng được điện trở trong từ log khỏe (cần >= 4 mức PWM khác nhau, dòng biến thiên >= 0,1 A): dùng mặc định 1,0 ohm")

    fr = {}
    for kv in args.terrain_frac:
        k, v = kv.split("=")
        fr[k] = float(np.clip(float(v), 0.3, 1.0))
    gmax = max([max(t["g_l"], t["g_r"]) for t in terr_rows], default=1.0)
    for t in terr_rows:
        rel = 0.5 * (t["g_l"] + t["g_r"]) / gmax
        t["speed_frac"] = fr.get(t["name"], float(np.clip(rel, 0.6, 1.0)))
        t["accel_frac"] = t["speed_frac"]
        t["kp_frac"] = 1.0
        print(f"  {t['name']:>16s}: g_l = {t['g_l']:.3f}  g_r = {t['g_r']:.3f}  ({t['n_sessions']} phiên, trải rộng {t['spread_l']:.3f}/{t['spread_r']:.3f})  trần tốc độ x {t['speed_frac']:.2f}")
    print(f"R_int nguồn = {rint:.2f} ohm ({len(rints)} phiên) | g kỳ vọng mặc định = {g_default:.3f} | dung sai g = {g_tol:.2f}")

    lines = [
        "#pragma once",
        "namespace adaptdata {",
        f"constexpr float CPR_L = {cpr_l:.4f}f, CPR_R = {cpr_r:.4f}f;",
        f"constexpr float K0[2] = {{{ff['l']['k0']:.5f}f, {ff['r']['k0']:.5f}f}};",
        f"constexpr float U0[2] = {{{ff['l']['u0']:.5f}f, {ff['r']['u0']:.5f}f}};",
        f"constexpr float WHEEL_RADIUS = {float(geo['wheel_radius_m']):.5f}f, TRACK = {float(geo['track_m']):.5f}f, GZ_SIGN = {float(geo.get('gz_sign', 1.0)):.1f}f;",
        f"constexpr float RINT_REF = {rint:.4f}f, G_EXP_DEFAULT = {g_default:.4f}f, G_TOL = {g_tol:.4f}f;",
        "struct Row { const char *name; float speed_frac, accel_frac, kp_frac, g_exp_l, g_exp_r; };",
        f"constexpr int N_ROWS = {len(terr_rows)};",
        "static const Row ROWS[] = {",
    ]
    for t in terr_rows:
        lines.append(f'  {{"{t["name"]}", {t["speed_frac"]:.3f}f, {t["accel_frac"]:.3f}f, {t["kp_frac"]:.3f}f, {t["g_l"]:.4f}f, {t["g_r"]:.4f}f}},')
    if not terr_rows:
        lines.append('  {"", 1.0f, 1.0f, 1.0f, 0.95f, 0.95f},')
    lines += ["};", "}", ""]
    out = os.path.abspath(args.out_header)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print(f"Đã ghi {out}")
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(dict(feedforward=ff, terrains=terr_rows, rint_ref=rint, g_exp_default=g_default, g_tol=g_tol, sessions_used=sess_used, warnings=warns), f, indent=1, ensure_ascii=False)
    for w in warns:
        print("CẢNH BÁO:", w)


if __name__ == "__main__":
    main()
