#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import features as F

MAIN_CPP = os.path.join(HERE, "..", "firmware", "src", "main.cpp")


def f32(x):
    t = "%.9g" % np.float32(x)
    if not any(c in t for c in ".eE"):
        t += ".0"
    return t + "f"


def f64(x):
    return "%.17g" % float(x)


def arr(name, ctype, vals, fmt, per_line=8):
    vals = list(vals)
    lines = []
    for i in range(0, len(vals), per_line):
        lines.append("  " + ", ".join(fmt(v) for v in vals[i:i + per_line]) + ",")
    return f"static const {ctype} {name}[{len(vals)}] = {{\n" + "\n".join(lines) + "\n};\n"


def floor_f32(t):
    t32 = np.float32(t)
    if float(t32) > float(t):
        t32 = np.nextafter(t32, np.float32(-np.inf))
    return t32


def sensor_constants(from_log=None, shunt_ohm=None):
    src = open(MAIN_CPP, encoding="utf-8").read()
    def g(name):
        m = re.search(rf"\b{name}\s*=\s*([0-9.eE+-]+)f?", src)
        if not m:
            sys.exit(f"không đọc được {name} từ {MAIN_CPP}")
        return float(m.group(1))
    c = dict(accel=g("ACCEL_LSB_PER_G"), gyro=g("GYRO_LSB_PER_DPS"), shunt_ohm=g("SHUNT_OHM"), shunt_nv=int(g("INA_SHUNT_LSB_NV")), bus_uv=int(g("INA_BUS_LSB_UV")))
    if from_log:
        h = open(from_log, "rb").read(32)
        magic, ver, rs, a_lsb, g_lsb, sh, t0, ihz, shz, nv, uv = struct.unpack("<4sHHfffIHHHH", h)
        c = dict(accel=a_lsb, gyro=g_lsb, shunt_ohm=sh, shunt_nv=nv, bus_uv=uv)
    if shunt_ohm:
        c["shunt_ohm"] = float(np.float32(shunt_ohm))
    return c


def export(bundle, params, out, geometry=None, sensors=None, log=print):
    rf = bundle["t3"]
    classes = [str(c) for c in rf.classes_]
    K = len(classes)
    if K > 8:
        sys.exit("tối đa 8 lớp địa hình (MAX_CLASSES trong trn_engine.h)")
    cols = list(bundle["t3_cols"])
    feat, thr, left, right, leaf, root = [], [], [], [], [], []
    n_leaf = 0
    for est in rf.estimators_:
        t = est.tree_
        off = len(feat)
        root.append(off)
        for i in range(t.node_count):
            if t.children_left[i] == -1:
                v = t.value[i, 0, :].astype(np.float64)
                v = v / v.sum()
                feat.append(-1); thr.append(0.0); left.append(n_leaf); right.append(-1)
                leaf.extend(v.tolist())
                n_leaf += 1
            else:
                feat.append(int(cols[int(t.feature[i])])); thr.append(float(floor_f32(t.threshold[i])))
                left.append(off + int(t.children_left[i])); right.append(off + int(t.children_right[i]))
    nodes = len(feat)
    cond = bundle["cond"]
    cf = [F.IDX[n] for n in cond["feats"]]
    NF = len(cf)
    cond_beta, cond_sig = [], []
    for c in classes:
        m = cond["model"].get(c, cond["model"]["*"])
        b = np.array(m["beta"])
        cond_beta.extend(b.T.reshape(-1).tolist())
        cond_sig.extend(m["sigma"])
    missing = [c for c in classes if c not in cond["model"]]
    if missing:
        log(f"CẢNH BÁO: lớp {missing} không có đủ dữ liệu huấn luyện z có điều kiện, dùng tham số gộp")
    a0 = bundle["a0"]
    wheels = [params["wheels"]["l"], params["wheels"]["r"]]
    geom = {**F.DEFAULT_GEOMETRY, **(geometry or params.get("geometry", {}))}
    sg1, sg2 = F.sg_coeffs()
    sc = sensors or sensor_constants()
    digest = hashlib.sha256(pickle.dumps(bundle["thr"]) + str(len(feat)).encode()).hexdigest()[:12]
    h = []
    h.append("#pragma once\n#include <stdint.h>\n")
    h.append(f"namespace trnmodel {{\nconstexpr int GEOMETRY_MEASURED = {1 if geom.get('measured') else 0};\n")
    h.append(f'static const char *const MODEL_ID = "{digest}";\n')
    h.append(f"constexpr int N_CLASS = {K}, N_TREES = {len(root)}, N_NODES = {nodes}, N_LEAVES = {n_leaf}, N_COND_FEAT = {NF};\n")
    h.append("static const char *const CLASS_NAME[N_CLASS] = {" + ", ".join(f'"{c}"' for c in classes) + "};\n")
    h.append(arr("RF_FEAT", "int16_t", feat, str, 16)); h.append(arr("RF_THR", "float", thr, f32)); h.append(arr("RF_LEFT", "int32_t", left, str))
    h.append(arr("RF_RIGHT", "int32_t", right, str)); h.append(arr("RF_ROOT", "int32_t", root, str)); h.append(arr("RF_LEAF", "float", leaf, f32))
    h.append(arr("COND_FEAT_IDX", "int16_t", cf, str, 16)); h.append(arr("COND_BETA", "double", cond_beta, f64, 4)); h.append(arr("COND_SIGMA", "double", cond_sig, f64, 4))
    h.append(arr("A0_MU", "double", a0["mu"], f64, 6)); h.append(arr("A0_SIG", "double", a0["sigma"], f64, 6))
    h.append(f"constexpr double THR_A3 = {f64(bundle['thr']['A3'])}, THR_A0 = {f64(bundle['thr']['A0'])}, THR_A4 = {f64(bundle['thr']['A4'])};\n")
    cu = bundle["cusum"]
    h.append(f"constexpr double CUSUM_K = {f64(cu['k'])}, CUSUM_H = {f64(cu['h'])}, CUSUM_HW = {f64(cu['hw'])}, CUSUM_UCAP = {f64(cu['ucap'])};\n")
    h.append(f"constexpr double FA_TARGET_PER_HOUR = {f64(bundle['fa_target'])}, CALIB_HOURS = {f64(bundle.get('calib_hours', bundle['val_hours']))};\n")
    h.append("struct Wheel { double R, Ke, Vbr, I0, J, b, tc, enc_sign; };\nstatic const Wheel WHEEL[2] = {\n")
    for w in wheels:
        h.append("  {" + ", ".join(f64(w[k]) for k in ("R", "Ke", "Vbr", "I0", "J", "b", "tc", "enc_sign")) + "},\n")
    h.append("};\n")
    h.append(f"constexpr double CPR = {f64(params['cpr'])}, WHEEL_RADIUS = {f64(geom['wheel_radius_m'])}, TRACK = {f64(geom['track_m'])}, GZ_SIGN = {f64(geom['gz_sign'])};\n")
    h.append(arr("SG1", "double", sg1, f64, 4)); h.append(arr("SG2", "double", sg2, f64, 4))
    h.append(f"constexpr float ACCEL_LSB_PER_G = {f32(sc['accel'])}, GYRO_LSB_PER_DPS = {f32(sc['gyro'])}, SHUNT_OHM = {f32(sc['shunt_ohm'])};\n")
    h.append(f"constexpr int SHUNT_LSB_NV = {sc['shunt_nv']}, BUS_LSB_UV = {sc['bus_uv']};\n}}\n")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(h))
    log(f"đã ghi {out}: {len(root)} cây, {nodes} nút, {n_leaf} lá, {K} lớp {classes}, {NF} đặc trưng cho điểm bất thường, ID {digest}")
    return dict(nodes=nodes, leaves=n_leaf, trees=len(root), classes=classes, id=digest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--geometry", default=None)
    ap.add_argument("--shunt-ohm", type=float, default=None)
    ap.add_argument("--from-log", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "inference", "lib", "model_data.h"))
    a = ap.parse_args()
    bundle = pickle.load(open(a.bundle, "rb"))
    params = json.load(open(a.params, encoding="utf-8"))
    geom = json.load(open(a.geometry, encoding="utf-8")) if a.geometry else None
    export(bundle, params, a.out, geom, sensor_constants(a.from_log, a.shunt_ohm))


if __name__ == "__main__":
    main()
