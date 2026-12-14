#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import trnlog

SHUNT_OHM_ASSUMED = 0.01


def _load(path):
    s = trnlog.load_session(path)
    if not len(s.slow.get("t", [])):
        sys.exit(f"{path}: không có bản ghi SLOW")
    return s


def _save(out, key, val):
    d = {}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            d = json.load(f)
    d[key] = val
    with open(out, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)


def _verdict(name, ok, info, results):
    print(("ĐẠT   " if ok else "TRƯỢT ") + f"{name}: {info}")
    results.append(dict(name=name, ok=bool(ok), info=info))


def _runs_with(s, pred):
    sl = s.slow
    key = sl["pwm_l"].astype(np.int64) * 100003 + sl["pwm_r"].astype(np.int64)
    out = []
    for i0, i1 in trnlog.constant_runs(key):
        if sl["coast_l"][i0] or sl["coast_r"][i0]:
            continue
        if pred(int(sl["pwm_l"][i0]), int(sl["pwm_r"][i0])) and sl["t"][i1 - 1] - sl["t"][i0] >= 0.8:
            a = i0 + int(round(0.3 / 0.005))
            if i1 - a >= 40:
                out.append((a, i1))
    return out


def _rate(s, wheel, a, b):
    t = s.slow["t"][a:b]
    e = s.slow["enc_" + wheel][a:b].astype(float)
    return float(np.polyfit(t - t[0], e, 1)[0])


def cmd_static(a):
    s = trnlog.load_session(a.log)
    res = []
    if not len(s.imu.get("t", [])):
        sys.exit("log không có IMU")
    acc, gyro = s.imu["acc"], s.imu["gyro"]
    m = acc.mean(0)
    norm = float(np.linalg.norm(m))
    vert = int(np.argmax(np.abs(m)))
    _verdict("độ lớn gia tốc ≈ 1 g", abs(norm - 1) < 0.06, f"|a| = {norm:.3f} g (a = {m.round(3).tolist()})", res)
    _verdict("trục z thẳng đứng và hướng lên (gia tốc z ≈ +1 g)", vert == 2 and m[2] > 0.9,
             f"trục lớn nhất = {'xyz'[vert]}, giá trị {m[vert]:+.3f} g. Các đặc trưng (features.py) giả định IMU nằm phẳng, z hướng lên", res)
    tilt = float(np.degrees(np.arccos(np.clip(abs(m[2]) / max(norm, 1e-9), -1, 1))))
    _verdict("độ nghiêng IMU < 5°", tilt < 5, f"{tilt:.1f}° (dùng cho phát hiện lệch tải: nghiêng nền sẽ bị đọc thành lỗi)", res)
    bias = np.abs(gyro.mean(0))
    _verdict("độ lệch con quay < 3 °/s", bool((bias < 3).all()), f"{gyro.mean(0).round(2).tolist()} °/s", res)
    sd = acc.std(0)
    _verdict("nhiễu gia tốc khi đứng yên < 0,02 g", bool((sd < 0.02).all()), f"độ lệch chuẩn {sd.round(4).tolist()} g (xe đang đứng yên, motor tắt)", res)
    _save(a.out, "static", dict(results=res, acc_mean_g=m.tolist(), gyro_bias_dps=gyro.mean(0).tolist(), acc_std_g=sd.tolist()))


def cmd_cpr(a):
    s = _load(a.log)
    res = []
    e = s.slow["enc_" + a.wheel].astype(float)
    d = float(e[-1] - e[0])
    cpr = abs(d) / a.turns
    steps = np.diff(e)
    backtrack = float(-steps[steps < 0].sum()) if d > 0 else float(steps[steps > 0].sum())
    _verdict("encoder có đếm", abs(d) > 100, f"tổng thay đổi {d:+.0f} số đếm", res)
    _verdict("cpr hợp lý (50–20000)", 50 <= cpr <= 20000, f"cpr = {cpr:.1f} số đếm/vòng trục ra (chia cho {a.turns:g} vòng)", res)
    _verdict("tay quay không lùi nhiều", backtrack < 0.1 * abs(d), f"tổng đếm ngược chiều {backtrack:.0f} ({100 * backtrack / max(abs(d), 1):.1f}% tổng)", res)
    frac = cpr - round(cpr)
    print(f"  gợi ý: nếu động cơ có encoder 11 xung/vòng trục động cơ x4 và hộp số 1:N thì cpr = 44·N. cpr đo được = {cpr:.1f}"
          f"{'  (không gần số nguyên, kiểm tra lại số vòng đã quay)' if abs(frac) > 0.15 * 1 and cpr < 2000 else ''}")
    print("  LƯU Ý: sai 1 vòng trong 10 vòng là sai 10% cpr, và Ke sai đúng tỉ lệ đó. Nên lặp 2–3 lần và lấy trung bình.")
    _save(a.out, f"cpr_{a.wheel}", dict(results=res, cpr=cpr, sign_if_forward_rotation=(1.0 if d > 0 else -1.0)))


def cmd_drive(a):
    s = _load(a.log)
    res = []
    sl = s.slow
    fwd = _runs_with(s, lambda l, r: l > 30 and r > 30)
    _verdict("log có đoạn chạy tiến cả hai bánh (PWM > 30)", bool(fwd), f"{len(fwd)} đoạn đủ dài", res)
    out = dict(results=res)
    if fwd:
        for w in ("l", "r"):
            rates = [_rate(s, w, i0, i1) for i0, i1 in fwd]
            r_ = float(np.median(rates))
            _verdict(f"bánh {w.upper()}: encoder đếm khi chạy", abs(r_) > 20, f"{r_:+.0f} số đếm/s ở PWM dương", res)
            out["enc_sign_" + w] = 1.0 if r_ > 0 else -1.0
            if abs(r_) > 20:
                print(f"  bánh {w.upper()}: chạy tiến làm số đếm {'TĂNG' if r_ > 0 else 'GIẢM'} => dấu encoder = {out['enc_sign_' + w]:+.0f}"
                      f" (truyền --sign-{w} vào identify_motor.py, hoặc đảo dây A/B)")
            i_run = float(np.median([np.mean(sl["i_" + w][i0:i1]) for i0, i1 in fwd]))
            idle = sl["i_" + w][: int(0.3 / 0.005)]
            _verdict(f"bánh {w.upper()}: dòng nguồn tăng khi chạy", i_run - float(np.mean(idle)) > 0.015 and i_run > 1.5 * abs(float(np.mean(idle))),
                     f"dòng nguồn trung bình khi chạy {i_run * 1e3:.0f} mA, lúc nghỉ {np.mean(idle) * 1e3:.0f} mA", res)
            out["i_run_a_" + w] = i_run
        rl = np.median([_rate(s, "l", i0, i1) for i0, i1 in fwd]); rr = np.median([_rate(s, "r", i0, i1) for i0, i1 in fwd])
        if abs(rl) > 20 and abs(rr) > 20:
            ratio = abs(rl) / abs(rr)
            _verdict("hai bánh cùng tốc độ (cùng PWM) trong 25%", 0.75 < ratio < 1.33,
                     f"tỉ số tốc độ trái/phải = {ratio:.2f}. Lệch lớn: cpr hai bánh khác nhau, hoặc một động cơ/driver lạ", res)
    nerr = int(sl["read_error"].sum())
    _verdict("INA226 không lỗi đọc", nerr == 0, f"{nerr} lỗi trên {len(sl['t'])} mẫu", res)
    if len(s.status.get("t", [])):
        qd, im, late = (int(s.status[k][-1]) for k in ("q_dropped", "imu_missed", "slow_late"))
        _verdict("firmware không báo mất dữ liệu", qd == 0 and im == 0, f"q_dropped={qd} imu_missed={im} slow_late={late} sd_write_max={int(s.status['sd_write_max_us'].max())} us", res)
    _save(a.out, "drive", out)


def cmd_spin(a):
    s = _load(a.log)
    res = []
    runs = _runs_with(s, lambda l, r: l * r < 0 and abs(l) > 30 and abs(r) > 30)
    _verdict("log có đoạn quay tại chỗ (PWM hai bánh ngược dấu)", bool(runs), f"{len(runs)} đoạn", res)
    out = dict(results=res)
    if runs and len(s.imu.get("t", [])):
        d = json.load(open(a.out, encoding="utf-8")) if os.path.exists(a.out) else {}
        sg = {w: d.get("drive", {}).get("enc_sign_" + w, 1.0) for w in ("l", "r")}
        if "drive" not in d:
            print("  (chưa chạy `drive`: giả định dấu encoder +1 cho cả hai bánh)")
        dw, gz = [], []
        for i0, i1 in runs:
            rl, rr = _rate(s, "l", i0, i1) * sg["l"], _rate(s, "r", i0, i1) * sg["r"]
            t0, t1 = s.slow["t"][i0], s.slow["t"][i1 - 1]
            m = (s.imu["t"] >= t0) & (s.imu["t"] <= t1)
            dw.append(rr - rl)
            gz.append(float(s.imu["gyro"][m, 2].mean()))
        dw, gz = np.array(dw), np.array(gz)
        agree = np.sign(dw) == np.sign(gz)
        ok = bool(np.abs(gz).min() > 10 and (agree.all() or (~agree).all()))
        _verdict("con quay z phản ứng khi quay tại chỗ (> 10 °/s)", bool(np.abs(gz).min() > 10), f"gz trung bình mỗi đoạn {gz.round(1).tolist()} °/s", res)
        _verdict("dấu gz nhất quán giữa các đoạn", ok, f"chênh tốc độ (phải − trái) {dw.round(0).tolist()} số đếm/s", res)
        out["gz_sign"] = 1.0 if agree.all() else -1.0
        print(f"  gz_sign = {out['gz_sign']:+.0f} (gz dương khi bánh phải nhanh hơn bánh trái). Đặt vào hình học trong `export_model.py --gz-sign`.")
    _save(a.out, "spin", out)


def cmd_shunt(a):
    s = _load(a.log)
    res = []
    runs = _runs_with(s, lambda l, r: abs(l) > 30 or abs(r) > 30)
    shunt = s.meta["shunt_ohm"]
    out = dict(results=res, shunt_ohm_in_log=shunt)
    for w, ref_a, ref_v in (("l", a.ref_a_l, a.ref_v_l), ("r", a.ref_a_r, a.ref_v_r)):
        if not runs:
            break
        if ref_a:
            i_m = float(np.median([np.mean(s.slow["i_" + w][i0:i1]) for i0, i1 in runs]))
            ratio = i_m / ref_a
            _verdict(f"shunt {w.upper()}: INA226 so với đồng hồ trong 10%", abs(ratio - 1) < 0.10,
                     f"INA226 = {i_m * 1e3:.0f} mA, đồng hồ = {ref_a * 1e3:.0f} mA, tỉ số {ratio:.3f}. "
                     f"Nếu lệch: SHUNT_OHM thực ≈ {shunt * ratio:.4f} Ω (đọc ký hiệu trên điện trở shunt để xác nhận)", res)
            out["shunt_ohm_suggested_" + w] = shunt * ratio
        if ref_v:
            v_m = float(np.median([np.mean(s.slow["v_" + w][i0:i1]) for i0, i1 in runs]))
            _verdict(f"Vbus {w.upper()} khớp đồng hồ trong 0,15 V", abs(v_m - ref_v) < 0.15, f"INA226 = {v_m:.3f} V, đồng hồ = {ref_v:.3f} V", res)
    if not res:
        print("không có gì để so: cần --ref-a-l/--ref-a-r (dòng đo bằng đồng hồ nối tiếp lúc chạy) hoặc --ref-v-l/--ref-v-r")
    print("  LƯU Ý: INA226 đo dòng NGUỒN trung bình = duty × dòng động cơ. Đồng hồ nối tiếp ở dây + của VM cũng đo đúng đại lượng này.")
    _save(a.out, "shunt", out)


def cmd_summary(a):
    if not os.path.exists(a.out):
        sys.exit(f"chưa có {a.out}")
    d = json.load(open(a.out, encoding="utf-8"))
    need = ["static", "cpr_l", "cpr_r", "drive", "spin"]
    allok = True
    for k in need + [k for k in d if k not in need]:
        if k not in d:
            print(f"CHƯA LÀM  {k}")
            allok = False
            continue
        bad = [r for r in d[k].get("results", []) if not r["ok"]]
        allok &= not bad
        print(("ĐẠT   " if not bad else "TRƯỢT ") + f"{k}" + ("" if not bad else ":  " + "; ".join(r["name"] for r in bad)))
    print("\nKẾT LUẬN:", "ĐẠT, sang hiệu chuẩn động cơ" if allok else "CHƯA ĐẠT")
    cl, cr = d.get("cpr_l", {}).get("cpr"), d.get("cpr_r", {}).get("cpr")
    if cl and cr:
        print(f"\ncpr trái = {cl:.1f}, phải = {cr:.1f}  (chênh {100 * abs(cl - cr) / ((cl + cr) / 2):.1f}%; hai bánh cùng loại nên nên < 2%)")
        print("lệnh hiệu chuẩn (identify_motor.py nhận MỘT cpr; dùng trung bình nếu chênh < 2%, ngược lại kiểm tra lại số vòng):")
        sl, sr = d.get("drive", {}).get("enc_sign_l"), d.get("drive", {}).get("enc_sign_r")
        extra = (f" --sign-l {sl:+.0f}" if sl else "") + (f" --sign-r {sr:+.0f}" if sr else "")
        print(f"  python identify_motor.py run_C01.bin run_C02.bin --cpr {(cl + cr) / 2:.1f}{extra} --out motor_params.json")
    sh = d.get("shunt", {})
    for w in ("l", "r"):
        if "shunt_ohm_suggested_" + w in sh:
            print(f"shunt {w.upper()}: giá trị gợi ý {sh['shunt_ohm_suggested_' + w]:.4f} Ω (đang dùng {sh['shunt_ohm_in_log']:.4f} Ω)")
    sys.exit(0 if allok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bringup.json")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("static"); p.add_argument("log"); p.set_defaults(f=cmd_static)
    p = sp.add_parser("cpr"); p.add_argument("log"); p.add_argument("--wheel", choices=("l", "r"), required=True)
    p.add_argument("--turns", type=float, required=True); p.set_defaults(f=cmd_cpr)
    p = sp.add_parser("drive"); p.add_argument("log"); p.set_defaults(f=cmd_drive)
    p = sp.add_parser("spin"); p.add_argument("log"); p.set_defaults(f=cmd_spin)
    p = sp.add_parser("shunt"); p.add_argument("log")
    for k in ("ref-a-l", "ref-a-r", "ref-v-l", "ref-v-r"):
        p.add_argument("--" + k, type=float, default=None)
    p.set_defaults(f=cmd_shunt)
    p = sp.add_parser("summary"); p.set_defaults(f=cmd_summary)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
