#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import features as F

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#cfe2f8", "#8fbcef", "#4a94e4", "#257de0", "#174f8f"])
DIV = LinearSegmentedColormap.from_list("div", ["#257de0", "#9cc3ef", "#efefef", "#f5ad85", "#f47230"])
TERRAIN_COLOR = {"bumpy": SERIES[0], "rough_concrete": SERIES[1], "smooth": SERIES[2], "tile": SERIES[2], "wood": SERIES[3]}
FAULTS = ["none", "bumpy_wheel", "load_imbalance", "weak_battery", "wheel_block"]
FAULT_COLOR = dict(zip(FAULTS, [SERIES[0], SERIES[1], SERIES[2], SERIES[3], SERIES[4]]))
MODEL_COLOR = dict(zip(["A0", "A0c", "A1", "A2", "A3", "A4"], SERIES[:6]))

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "text.color": TXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2.0, "figure.facecolor": SURF, "axes.facecolor": SURF,
})


def _load(out, name):
    p = os.path.join(out, name)
    if not os.path.isfile(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def _save(fig, out, name, made):
    d = os.path.join(out, "figures")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    fig.savefig(p, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    made.append(p)


def _bar_round(ax, x, h, w, color, **kw):
    return ax.bar(x, h, w, color=color, edgecolor=SURF, linewidth=2, **kw)


def fig_pipeline(out, made):
    fig, ax = plt.subplots(figsize=(14, 6.4))
    ax.set_xlim(0, 14); ax.set_ylim(0, 6.4); ax.axis("off"); ax.grid(False)

    def box(x, y, w, h, title, body, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=c + "22", ec=c, lw=1.6))
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=TXT)
        ax.text(x + w / 2, y + h - 0.58, body, ha="center", va="top", fontsize=8.6, color=TXT2, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color="#8a8a8a", lw=1.4))

    ax.text(0.1, 6.25, "Sơ đồ hệ thống & quy trình huấn luyện", fontsize=14, fontweight="bold", va="top")
    box(0.1, 3.6, 2.5, 2.1, "Xe ESP32-S3", "MPU-6050 1 kHz\n2× INA226 + encoder 200 Hz\nDRV8871 PWM\nlog .bin (SD/Flash)", SERIES[0])
    box(3.0, 3.6, 2.5, 2.1, "Trích đặc trưng", "features.py  (= trn_engine.cpp)\ncửa sổ 1 s, bước 0,5 s\n42 đặc trưng: IMU thời gian/tần số,\nmô-men cản, dòng, yaw_slip", SERIES[0])
    box(5.9, 3.6, 2.3, 2.1, "dataset.csv", "543 phiên, 22 565 cửa sổ\ntrain/val: chỉ KHỎE\ntest: khỏe + 4 loại lỗi\nchia theo PHIÊN", SERIES[0])
    box(8.6, 4.15, 2.5, 1.55, "Địa hình T0–T3", "RF 40 cây (T3)\nCV theo phiên, hoán vị nhãn\nsmooth / rough_concrete / bumpy", SERIES[1])
    box(8.6, 2.2, 2.5, 1.65, "Bất thường A0–A4", "z có điều kiện theo LỆNH\n+ địa hình dự đoán (A3)\nngưỡng: val + LOSO train\nmục tiêu 6 báo động giả/h", SERIES[2])
    box(8.6, 0.25, 2.5, 1.65, "Theo thời gian + A0b", "P2 / CUSUM / EWMA\nđiện trở trong theo phiên\n(pin yếu)", SERIES[3])
    box(11.5, 3.0, 2.35, 2.7, "Triển khai ESP32", "export_model.py\n→ model_data.h\nverify_export.py:\nC++ ≡ Python\ntrn_engine + trn_adapt", SERIES[6])
    box(11.5, 0.25, 2.35, 2.35, "Đánh giá 1 lần trên test", "PR-AUC, AUROC, FA/h\nTPR theo lỗi, độ trễ\nbenchmark 11 + 15 thuật toán\ntrôi, địa hình lạ", SERIES[7])
    arrow(2.6, 4.65, 3.0, 4.65); arrow(5.5, 4.65, 5.9, 4.65)
    arrow(8.2, 4.9, 8.6, 4.9); arrow(8.2, 4.2, 8.6, 3.2); arrow(8.2, 3.9, 8.6, 1.1)
    arrow(9.85, 4.15, 9.85, 3.85)
    arrow(11.1, 4.9, 11.5, 4.6); arrow(11.1, 3.0, 11.5, 3.6); arrow(11.1, 1.1, 11.5, 1.3); arrow(11.1, 2.8, 11.5, 2.0)
    _save(fig, out, "01_so_do_quy_trinh.png", made)


def fig_dataset(out, data, made):
    X, M = F.load_dataset(data)
    roles = ["train", "val", "test"]
    terr = sorted({m["terrain"] for m in M})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    cnt = {(r, t): len({m["session"] for m in M if m["role"] == r and m["terrain"] == t and m["fault"] == "none"}) for r in roles for t in terr}
    x = np.arange(len(roles)); w = 0.26
    for j, t in enumerate(terr):
        v = [cnt[(r, t)] for r in roles]
        bars = _bar_round(ax, x + (j - 1) * w, v, w, TERRAIN_COLOR[t], label=t)
        ax.bar_label(bars, padding=2, fontsize=8, color=TXT2)
    ax.set_xticks(x, ["train (khỏe)", "val (khỏe)", "test (khỏe)"]); ax.set_ylabel("số phiên")
    ax.set_title("Phiên KHỎE theo vai trò và địa hình"); ax.legend(title="địa hình")
    ax = axes[1]
    fl = FAULTS
    bottom = np.zeros(len(terr))
    for f in fl:
        v = np.array([sum(1 for m in M if m["role"] == "test" and m["terrain"] == t and m["fault"] == f) for t in terr])
        ax.bar(terr, v, 0.55, bottom=bottom, color=FAULT_COLOR[f], edgecolor=SURF, linewidth=2, label=f)
        bottom += v
    ax.set_ylabel("số cửa sổ (1 s)"); ax.set_title("Tập TEST: cửa sổ theo địa hình và loại lỗi"); ax.legend(ncol=1, fontsize=8, loc="upper left")
    fig.suptitle(f"Dataset: {len({m['session'] for m in M})} phiên, {len(M)} cửa sổ × {X.shape[1]} đặc trưng", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, out, "02_du_lieu.png", made)


def fig_terrain(out, made, rows):
    r3, r4 = _load(out, "terrain_report.json"), _load(out, "terrain_report_4class.json")
    if not r3:
        return
    names = list(r3["models"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axes[0]
    x = np.arange(len(names)); w = 0.36
    for k, (rep, lab, c) in enumerate(((r3, "3 lớp (tile+wood → smooth)", SERIES[0]), (r4, "4 lớp gốc", SERIES[1]))):
        if not rep:
            continue
        v = [rep["models"][n]["macro_f1_loso"] for n in names]
        lo = [rep["models"][n]["macro_f1_loso"] - rep["models"][n]["ci95"][0] for n in names]
        hi = [rep["models"][n]["ci95"][1] - rep["models"][n]["macro_f1_loso"] for n in names]
        b = _bar_round(ax, x + (k - 0.5) * w, v, w, c, label=lab, yerr=[lo, hi], error_kw=dict(ecolor=TXT2, capsize=3, lw=1))
        ax.bar_label(b, labels=[f"{t:.3f}" for t in v], padding=6, fontsize=8, color=TXT2)
    lab = [f"{n}\n{r3['models'][n]['kind']} · {'+'.join(g.replace('IMU_', '') for g in r3['models'][n]['groups'] if g != 'CTX')}" for n in names]
    ax.set_xticks(x, lab, fontsize=8.5); ax.set_ylim(0, 1.08); ax.set_ylabel("macro-F1 (cửa sổ, ngoài mẫu theo phiên)")
    ax.set_title(f"Nhận dạng địa hình: {r3.get('cv', 'LOSO')}")
    if "permutation" in r3:
        for k, (n, d) in enumerate(r3["permutation"].items()):
            i = names.index(n)
            ax.plot([i - 0.45, i + 0.45], [d["mean"]] * 2, color=SERIES[7], lw=1.8, ls="--",
                    label="đối chứng hoán vị nhãn (3 lớp)" if k == 0 else None)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.5)
    ax = axes[1]
    if "ablation_grid_macro_f1" in r3:
        g = r3["ablation_grid_macro_f1"]
        groups = ["IMU_TIME", "IMU_TIME+FREQ", "MOTOR", "TẤT CẢ"]
        A = np.array([[g[f"{k} | {gr}"] for gr in groups] for k in ("LR", "RF")])
        lo = float(np.floor((A.min() - 0.03) * 20) / 20)
        im = ax.imshow(A, cmap=SEQ, vmin=lo, vmax=1, aspect="auto")
        ax.set_xticks(range(4), ["IMU thời gian", "IMU t+f", "cơ-điện", "tất cả"]); ax.set_yticks([0, 1], ["LR", "RF"])
        for i in range(2):
            for j in range(4):
                ax.text(j, i, f"{A[i, j]:.3f}", ha="center", va="center", color="white" if A[i, j] > lo + 0.6 * (1 - lo) else TXT, fontsize=10)
        ax.grid(False); ax.set_title("Ablation: mô hình × nhóm đặc trưng")
        fig.colorbar(im, ax=ax, fraction=0.04, label="macro-F1")
    fig.tight_layout()
    _save(fig, out, "03_dia_hinh_mo_hinh.png", made)
    for rep, tag in ((r3, "3 lớp"), (r4, "4 lớp")):
        if rep:
            for n, d in rep["models"].items():
                rows.setdefault("dia_hinh", []).append(dict(nhan=tag, mo_hinh=n, loai=d["kind"], so_dac_trung=d["n_features"],
                                                          macro_f1=round(d["macro_f1_loso"], 4), ci95_thap=round(d["ci95"][0], 4), ci95_cao=round(d["ci95"][1], 4),
                                                          acc_cua_so=round(d["acc"], 4), dung_theo_phien=round(d["session_vote_acc"], 4),
                                                          **{f"dung_dia_hinh_khi_{k}": round(v, 3) for k, v in d.get("fault_robustness", {}).items()}))


def fig_confusion(out, made):
    r3, r4 = _load(out, "terrain_report.json"), _load(out, "terrain_report_4class.json")
    if not r3:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, rep, title in ((axes[0], r3, "T3 – 3 lớp"), (axes[1], r4, "T3 – 4 lớp gốc")):
        if not rep:
            ax.axis("off"); continue
        c = rep["models"]["T3"]["confusion"]
        A = np.array(c["matrix"], float); lab = [str(s) for s in c["labels"]]
        N = A / A.sum(1, keepdims=True)
        ax.imshow(N, cmap=SEQ, vmin=0, vmax=1); ax.grid(False)
        for i in range(len(lab)):
            for j in range(len(lab)):
                ax.text(j, i, f"{N[i, j]:.1%}\n({int(A[i, j])})", ha="center", va="center", fontsize=9, color="white" if N[i, j] > 0.6 else TXT)
        ax.set_xticks(range(len(lab)), lab, rotation=20); ax.set_yticks(range(len(lab)), lab)
        ax.set_xlabel("dự đoán"); ax.set_ylabel("thật"); ax.set_title(f"Ma trận nhầm lẫn {title} (chuẩn hoá theo hàng)")
    fig.tight_layout()
    _save(fig, out, "04_ma_tran_nham_lan_dia_hinh.png", made)


def fig_importance(out, made, rows):
    p = os.path.join(out, "bundle.pkl")
    if not os.path.isfile(p):
        return
    b = pickle.load(open(p, "rb"))
    rf, cols = b["t3"], b["t3_cols"]
    imp = rf.feature_importances_
    names = [F.NAMES[c] for c in cols]
    o = np.argsort(imp)[::-1][:20][::-1]
    grp_of = {n: g for g, ns in F.GROUPS.items() for n in ns}
    gc = {"IMU_TIME": SERIES[0], "IMU_FREQ": SERIES[2], "MOTOR": SERIES[1], "FUSION": SERIES[6], "CTX": SERIES[3], "NUISANCE": SERIES[7]}
    fig, ax = plt.subplots(figsize=(8.5, 6.4))
    ax.barh(range(len(o)), imp[o], color=[gc[grp_of[names[i]]] for i in o], edgecolor=SURF, linewidth=1.5, height=0.75)
    ax.set_yticks(range(len(o)), [names[i] for i in o]); ax.set_xlabel("độ quan trọng (giảm Gini trung bình)")
    ax.set_title("T3: 20 đặc trưng quan trọng nhất cho nhận dạng địa hình")
    from matplotlib.patches import Patch
    used = sorted({grp_of[names[i]] for i in o})
    ax.legend(handles=[Patch(color=gc[g], label=g) for g in used], loc="lower right", title="nhóm")
    ax.grid(axis="y", visible=False)
    _save(fig, out, "05_dac_trung_quan_trong.png", made)
    rows["dac_trung_quan_trong_T3"] = [dict(dac_trung=names[i], nhom=grp_of[names[i]], do_quan_trong=round(float(imp[i]), 5)) for i in np.argsort(imp)[::-1]]


def fig_bench_terrain(out, made, rows):
    r = _load(out, "terrain_benchmark.json")
    if not r:
        return
    res = r["results"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    models = [k.split("|")[0] for k in res if k.endswith("|ALL")]
    models = sorted(models, key=lambda m: res[f"{m}|ALL"]["macro_f1"])
    sets = [s for s in ("ALL", "IMU", "MOTOR") if f"{models[0]}|{s}" in res]
    y = np.arange(len(models)); h = 0.8 / len(sets)
    lab = {"ALL": "tất cả", "IMU": "chỉ IMU", "MOTOR": "chỉ cơ-điện"}
    for j, s in enumerate(sets):
        v = [res[f"{m}|{s}"]["macro_f1"] for m in models]
        ax.barh(y + (j - (len(sets) - 1) / 2) * h, v, h, color=SERIES[j], edgecolor=SURF, linewidth=1.2, label=lab[s])
    ax.set_yticks(y, models); ax.set_xlabel("macro-F1 (nếp theo hạng phiên)"); ax.set_xlim(0, 1.0)
    ax.set_title("So sánh 11 thuật toán nhận dạng địa hình"); ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
    ax = axes[1]
    pts = sorted((max(res[f"{m}|ALL"]["flash_kb_est"], 0.01), res[f"{m}|ALL"]["macro_f1"], m) for m in models if m != "DUMMY")
    for k, (kb, f1, m) in enumerate(pts):
        ax.scatter(kb, f1, s=70, color=SERIES[0] if m != "RF" else SERIES[7], edgecolor=SURF, linewidth=1.5, zorder=3)
        ax.annotate(m + (" (ESP32)" if m == "RF" else ""), (kb, f1), xytext=(6, 8 if k % 2 == 0 else -14), textcoords="offset points", fontsize=8.5, color=TXT)
    ax.set_xscale("log"); ax.set_xlabel("kích thước mô hình ước tính (kB, thang log)"); ax.set_ylabel("macro-F1 (tất cả đặc trưng)")
    ax.set_ylim(min(p[1] for p in pts) - 0.03, 1.01)
    ax.set_title("Chất lượng so với kích thước (DUMMY bị bỏ khỏi hình này)")
    fig.tight_layout()
    _save(fig, out, "06_so_sanh_thuat_toan_dia_hinh.png", made)
    rows["benchmark_dia_hinh"] = [dict(mo_hinh=k.split("|")[0], dac_trung=k.split("|")[1], macro_f1=round(d["macro_f1"], 4), ci95=f"[{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]",
                                       dung_theo_phien=round(d["session_vote_acc"], 3), log_loss=round(d["log_loss"], 4), tham_so=d["n_params"],
                                       flash_kb=round(d["flash_kb_est"], 1), huan_luyen_s=round(d["train_s"], 2), du_doan_ms_may_chu=round(d["predict_ms_host"], 3), esp32=d["engine"])
                                  for k, d in sorted(res.items(), key=lambda kv: -kv[1]["macro_f1"])]


def _scores(out):
    p = os.path.join(out, "window_scores.csv")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        rr = list(csv.DictReader(f))
    S = {k: np.array([r[k] for r in rr]) for k in ("session", "role", "terrain", "fault", "pred_terrain")}
    for k in ("A0", "A0c", "A1", "A2", "A3", "A4"):
        S[k] = np.array([float(r[k]) for r in rr]); S["thr_" + k] = float(rr[0]["thr_" + k])
    S["run"] = np.array([int(r["run"]) for r in rr]); S["rint"] = np.array([float(r["rint"]) for r in rr])
    return S


def fig_anomaly(out, made, rows):
    r, S = _load(out, "anomaly_report.json"), _scores(out)
    if not r or S is None:
        return
    from sklearn.metrics import precision_recall_curve, roc_curve
    te = S["role"] == "test"
    y = S["fault"][te] != "none"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for k in ("A0", "A0c", "A1", "A2", "A3", "A4"):
        s = S[k][te]
        fpr, tpr, _ = roc_curve(y, s)
        pr, rc, _ = precision_recall_curve(y, s)
        d = r["models"][k]
        ls = "--" if k == "A2" else "-"
        axes[0].plot(fpr, tpr, color=MODEL_COLOR[k], ls=ls, label=f"{k}  AUROC {d['auroc']:.3f}")
        axes[1].plot(rc, pr, color=MODEL_COLOR[k], ls=ls, label=f"{k}  PR-AUC {d['pr_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], color="#bdbdbd", lw=1, ls=":")
    axes[0].set_xlabel("tỉ lệ dương tính giả (cửa sổ)"); axes[0].set_ylabel("tỉ lệ phát hiện (cửa sổ)"); axes[0].set_title("ROC – mọi lỗi vs khỏe, tập test")
    axes[1].axhline(r["prevalence_test_windows"], color="#bdbdbd", lw=1, ls=":")
    axes[1].text(0.02, r["prevalence_test_windows"] - 0.03, f"ngẫu nhiên = {r['prevalence_test_windows']:.2f}", fontsize=8, color=TXT2, va="top")
    axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision"); axes[1].set_title("Precision–Recall (A2 nét đứt = cận trên, dùng địa hình thật)")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[1].legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    _save(fig, out, "07_bat_thuong_roc_pr.png", made)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    data, lab = [], []
    for f in FAULTS:
        v = S["A3"][te & (S["fault"] == f)]
        data.append(np.log10(np.maximum(v, 1e-3))); lab.append(f"{f}\n(n={len(v)})")
    vp = ax.violinplot(data, showmedians=True, widths=0.8)
    for i, b in enumerate(vp["bodies"]):
        b.set_facecolor(FAULT_COLOR[FAULTS[i]]); b.set_alpha(0.55); b.set_edgecolor(FAULT_COLOR[FAULTS[i]])
    for key in ("cbars", "cmins", "cmaxes", "cmedians"):
        vp[key].set_color(TXT2); vp[key].set_linewidth(1)
    t = np.log10(S["thr_A3"])
    ax.axhline(t, color=SERIES[7], lw=1.5, ls="--")
    ax.text(5.45, t, f" ngưỡng A3 = {S['thr_A3']:.1f}\n ({r['target_fa_per_hour']:g} báo giả/h)", va="center", fontsize=8.5, color=TXT)
    ax.set_xticks(range(1, 6), lab); ax.set_ylabel("log10(điểm A3)")
    ax.set_title("Phân bố điểm bất thường A3 trên tập test: phần lớn lỗi nằm DƯỚI ngưỡng")
    _save(fig, out, "08_phan_bo_diem_A3.png", made)

    models = list(r["models"]); faults = list(r["models"]["A3"]["per_fault"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, key, title in ((axes[0], "tpr_window", "TPR theo cửa sổ"), (axes[1], "session_recall", "tỉ lệ PHIÊN lỗi bị báo (P2)"), (axes[2], "auroc", "AUROC lỗi đó vs khỏe")):
        A = np.array([[r["models"][m]["per_fault"][f][key] for f in faults] for m in models])
        ax.imshow(A, cmap=SEQ, vmin=0 if key != "auroc" else 0.4, vmax=1, aspect="auto"); ax.grid(False)
        for i in range(len(models)):
            for j in range(len(faults)):
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=9, color="white" if A[i, j] > 0.75 else TXT)
        ax.set_xticks(range(len(faults)), [f.replace("_", "\n") for f in faults], fontsize=8.5); ax.set_yticks(range(len(models)), models)
        ax.set_title(title)
    fig.suptitle(f"Phát hiện theo loại lỗi tại ngưỡng {r['target_fa_per_hour']:g} báo động giả/giờ", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, out, "09_phat_hien_theo_loai_loi.png", made)

    rows["bat_thuong"] = [dict(mo_hinh=m, nguong=round(d["threshold"], 4), pr_auc=round(d["pr_auc"], 4), auroc=round(d["auroc"], 4),
                               bao_gia_moi_gio=round(d["fa_per_hour"], 2), bao_gia_ci95=f"[{d['fa_per_hour_ci95'][0]:.1f}, {d['fa_per_hour_ci95'][1]:.1f}]",
                               **{f"tpr_{f}": round(v["tpr_window"], 3) for f, v in d["per_fault"].items()},
                               **{f"phien_{f}": round(v["session_recall"], 3) for f, v in d["per_fault"].items()}) for m, d in r["models"].items()]
    if r.get("ablation"):
        rows["bat_thuong_ablation"] = [dict(cau_hinh=k, pr_auc=round(d["pr_auc"], 4) if d.get("pr_auc") is not None else None,
                                            bao_gia_moi_gio=round(d["fa_per_hour"], 2), **{f"tpr_{f}": round(v["tpr_window"], 3) for f, v in d["per_fault"].items()})
                                       for k, d in r["ablation"].items()]
    if r.get("A0b"):
        rows["A0b_dien_tro_trong"] = [dict(loi=f, ti_le_phien_bi_bao=round(v["flag_rate"], 3), so_phien=v["n_sessions"]) for f, v in r["A0b"]["per_fault"].items()]

    sess = {}
    for i in np.nonzero(S["role"] != "")[0]:
        sess.setdefault(S["session"][i], (S["role"][i], S["fault"][i], S["rint"][i]))
    if r.get("A0b"):
        fig, ax = plt.subplots(figsize=(10, 4.2))
        groups = [("train", "none")] + [("test", f) for f in FAULTS]
        for j, (ro, f) in enumerate(groups):
            v = np.array([x[2] for x in sess.values() if x[0] == ro and x[1] == f])
            jit = (np.random.default_rng(j).random(len(v)) - 0.5) * 0.5
            ax.scatter(j + jit, v, s=14, color=FAULT_COLOR[f], alpha=0.75, edgecolor="none")
        a0b = r["A0b"]
        hi = a0b["mu_ohm"] + a0b["z_threshold"] * a0b["sigma_ohm"]
        ax.axhline(hi, color=SERIES[7], ls="--", lw=1.5); ax.text(len(groups) - 0.6, hi, " ngưỡng A0b", va="bottom", fontsize=8.5)
        ax.set_xticks(range(len(groups)), [f"{ro}\n{f}" for ro, f in groups], fontsize=8.5); ax.set_ylabel("điện trở trong nguồn (Ω)")
        ax.set_title("A0b: điện trở trong theo PHIÊN tách pin yếu (đặc trưng cửa sổ thì không)")
        _save(fig, out, "10_A0b_dien_tro_trong.png", made)


def fig_bench_anomaly(out, made, rows):
    r = _load(out, "anomaly_benchmark.json")
    if not r:
        return
    rep = r["report"]["models"]
    dets = sorted(rep, key=lambda k: rep[k]["pr_auc"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axes[0]
    y = np.arange(len(dets))
    ax.barh(y - 0.2, [rep[d]["auroc"] for d in dets], 0.4, color=SERIES[0], edgecolor=SURF, label="AUROC")
    ax.barh(y + 0.2, [rep[d]["pr_auc"] for d in dets], 0.4, color=SERIES[1], edgecolor=SURF, label="PR-AUC")
    ax.axvline(r["report"]["prevalence_test_windows"], color=TXT2, ls=":", lw=1)
    ax.set_yticks(y, dets); ax.set_xlim(0.4, 1.0); ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
    ax.set_title("15 bộ phát hiện bất thường (huấn luyện chỉ trên khỏe)")
    ax = axes[1]
    faults = list(rep[dets[0]]["per_fault"])
    A = np.array([[rep[d]["per_fault"][f]["auroc"] for f in faults] for d in dets])
    ax.imshow(A, cmap=SEQ, vmin=0.4, vmax=1, aspect="auto"); ax.grid(False)
    for i in range(len(dets)):
        for j in range(len(faults)):
            ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if A[i, j] > 0.8 else TXT)
    ax.set_xticks(range(len(faults)), faults, fontsize=8.5); ax.set_yticks(range(len(dets)), dets)
    ax.set_title("AUROC theo loại lỗi")
    fig.tight_layout()
    _save(fig, out, "11_so_sanh_bo_phat_hien.png", made)
    rows["benchmark_bat_thuong"] = [dict(bo_phat_hien=d, pr_auc=round(rep[d]["pr_auc"], 4), auroc=round(rep[d]["auroc"], 4), bao_gia_moi_gio=round(rep[d]["fa_per_hour"], 2),
                                         ms_may_chu=round(r["report"]["score_ms_host"][d], 3), **{f"auroc_{f}": round(rep[d]["per_fault"][f]["auroc"], 3) for f in faults})
                                    for d in dets[::-1]]
    os_ = r.get("open_set")
    if os_:
        fig, ax = plt.subplots(figsize=(9.5, 4))
        ks = [k for k, v in os_.items() if v]
        x = np.arange(len(ks))
        nov = [np.mean([q["fa_per_hour_novel"] for q in os_[k]]) for k in ks]
        kn = [np.mean([q["fa_per_hour_known"] for q in os_[k]]) for k in ks]
        _bar_round(ax, x - 0.2, kn, 0.4, SERIES[0], label="địa hình đã biết")
        b = _bar_round(ax, x + 0.2, nov, 0.4, SERIES[7], label="địa hình LẠ (chưa từng học)")
        ax.bar_label(b, labels=[f"{v:.0f}" for v in nov], padding=2, fontsize=8)
        ax.set_yscale("symlog", linthresh=10); ax.set_ylim(0, max(nov) * 3); ax.set_xticks(x, ks); ax.set_ylabel("báo động giả / giờ (symlog)")
        ax.set_title("Địa hình lạ: hệ 'học khỏe, báo lạ' báo động khi đổi nền"); ax.legend()
        _save(fig, out, "12_dia_hinh_la.png", made)
        rows["dia_hinh_la"] = [dict(bo_phat_hien=k, dia_hinh_giu_lai=q["terrain"], bao_gia_la=round(q["fa_per_hour_novel"], 1), bao_gia_quen=round(q["fa_per_hour_known"], 1))
                               for k in ks for q in os_[k]]


def fig_temporal(out, made, rows):
    r = _load(out, "temporal.json")
    S = _scores(out)
    if not r:
        return
    rules = ["P2", "P3", "P4", "CUSUM", "EWMA"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    ax = axes[0]
    sw = r["A3"]["SWEEP_recall_by_fa_target"]
    tg = [float(k) for k in sw]
    for i, n in enumerate(rules):
        if n not in next(iter(sw.values())):
            continue
        ax.plot(tg, [sw[k][n] for k in sw], marker="o", ms=6, color=SERIES[i], label=n)
    ax.set_xscale("log"); ax.set_xticks(tg, [f"{t:g}" for t in tg]); ax.set_xlabel("mục tiêu báo động giả / giờ (hiệu chuẩn)")
    ax.set_ylabel("tỉ lệ phiên lỗi được phát hiện"); ax.set_title("A3: quy tắc theo thời gian – đánh đổi báo giả/phát hiện")
    ax.set_ylim(-0.02, 1.0); ax.legend(loc="upper left", ncol=3)
    ax = axes[1]
    cz = os.path.join(out, "cusum_A3.npz")
    if os.path.isfile(cz) and S is not None:
        z = np.load(cz)
        Sx, h = z["S"], float(z["h"])
        pick = []
        for f in ("none", "wheel_block", "load_imbalance"):
            ss = sorted({s for s, ro, ff in zip(S["session"], S["role"], S["fault"]) if ro == "test" and ff == f})
            if ss:
                pick.append((f, ss[len(ss) // 2]))
        for f, s in pick:
            m = S["session"] == s
            t = np.arange(m.sum()) * 0.5
            ax.plot(t, Sx[m], color=FAULT_COLOR[f], label=f"{s} ({f})")
        ax.axhline(h, color=SERIES[7], ls="--", lw=1.5); ax.text(0.5, h, f"ngưỡng báo động h = {h:.1f}", va="bottom", fontsize=8.5)
        ax.set_xlabel("thời gian trong phiên (s, chỉ tính cửa sổ hợp lệ)"); ax.set_ylabel("thống kê CUSUM của A3")
        ax.set_title("Ví dụ CUSUM trên 3 phiên test"); ax.legend(fontsize=8.5)
    fig.tight_layout()
    _save(fig, out, "13_quy_tac_theo_thoi_gian.png", made)
    rows["theo_thoi_gian"] = [dict(bo_phat_hien=d, quy_tac=n, nguong=round(v[n]["threshold"], 4), bao_gia_moi_gio=round(v[n]["fa_per_hour"], 2),
                                   ti_le_phien_loi_phat_hien=round(v[n]["session_recall"], 3),
                                   tre_trung_vi_s=None if v[n]["median_delay_s"] is None else round(v[n]["median_delay_s"], 1),
                                   **{f"phat_hien_{f}": round(x, 3) for f, x in v[n]["recall_by_fault"].items()})
                              if v[n].get("applicable", True) else dict(bo_phat_hien=d, quy_tac=n, ghi_chu=v[n]["note"])
                              for d, v in r.items() for n in rules]


def fig_drift(out, made, rows):
    r = _load(out, "drift.json")
    if not r:
        return
    sc = list(r["scenarios"])
    fig, axes = plt.subplots(1, len(sc), figsize=(5 * len(sc), 4.2), sharey=True)
    lab = {"friction": "ma sát hộp số (cả 2 bánh)", "battery": "pin xuống (vbus, ω giảm)", "imu_bias": "lệch không gia tốc kế"}
    for ax, s in zip(np.atleast_1d(axes), sc):
        for i, (d, v) in enumerate(r["scenarios"][s].items()):
            ax.plot(r["deltas"], np.maximum(v["fa_per_hour"], 0.1), marker="o", ms=5, color=SERIES[i], label=d)
        ax.set_yscale("log"); ax.set_xlabel("độ trôi (đơn vị σ của train)"); ax.set_title(lab.get(s, s))
    np.atleast_1d(axes)[0].set_ylabel("báo động giả / giờ trên test khỏe (log)"); np.atleast_1d(axes)[0].legend()
    fig.suptitle("Độ bền trước trôi chậm (mô phỏng cộng tính trên dữ liệu khỏe)", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, out, "14_do_ben_troi.png", made)
    rows["troi"] = [dict(kich_ban=s, bo_phat_hien=d, **{f"bao_gia_delta_{x:g}": round(y, 1) for x, y in zip(r["deltas"], v["fa_per_hour"])})
                    for s in sc for d, v in r["scenarios"][s].items()]


def fig_ceiling(out, made, rows):
    r, a = _load(out, "fault_ceiling.json"), _load(out, "anomaly_report.json")
    if not r:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axes[0]
    faults = list(r["per_fault"])
    x = np.arange(len(faults))
    sup = [r["per_fault"][f]["auroc_vs_healthy"] for f in faults]
    uns = [a["models"]["A3"]["per_fault"][f]["auroc"] for f in faults] if a else None
    _bar_round(ax, x - 0.2, sup, 0.4, SERIES[6], label="trần CÓ giám sát (RF học từ lỗi)")
    if uns:
        _bar_round(ax, x + 0.2, uns, 0.4, SERIES[0], label="A3 (chỉ học khỏe – hệ thống thật)")
    ax.axhline(0.5, color=TXT2, ls=":", lw=1); ax.set_ylim(0.3, 1.05)
    ax.set_xticks(x, [f.replace("_", "\n") for f in faults]); ax.set_ylabel("AUROC lỗi vs khỏe (cửa sổ)")
    ax.set_title("Đặc trưng có chứa tín hiệu lỗi không?")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=8.5)
    ax = axes[1]
    es = r["effect_size"]
    feats = sorted({n for f in es for n, _ in sorted(es[f].items(), key=lambda kv: -abs(kv[1]))[:6]}, key=F.IDX.get)
    A = np.array([[es[f][n] for n in feats] for f in faults])
    lim = max(1.0, np.abs(A).max())
    im = ax.imshow(A, cmap=DIV, vmin=-lim, vmax=lim, aspect="auto"); ax.grid(False)
    for i in range(len(faults)):
        for j in range(len(feats)):
            ax.text(j, i, f"{A[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(feats)), feats, rotation=45, ha="right", fontsize=8.5); ax.set_yticks(range(len(faults)), faults)
    ax.set_title("Kích thước hiệu ứng Cohen d (lỗi − khỏe, cùng địa hình)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    _save(fig, out, "15_tran_co_giam_sat.png", made)
    rows["tran_co_giam_sat"] = [dict(loi=f, auroc_co_giam_sat=round(d["auroc_vs_healthy"], 3), recall_co_giam_sat=round(d["recall_window"], 3),
                                     auroc_khong_vbus=round(r["without_vbus"]["per_fault"][f]["auroc_vs_healthy"], 3),
                                     auroc_A3=round(a["models"]["A3"]["per_fault"][f]["auroc"], 3) if a else None) for f, d in r["per_fault"].items()]


def fig_pca(out, data, made):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    X, M = F.load_dataset(data)
    h = np.array([m["fault"] == "none" for m in M])
    ter = np.array([m["terrain_orig"] for m in M])
    cols = F.cols("IMU_TIME", "IMU_FREQ", "MOTOR", "FUSION")
    Z = PCA(2, random_state=0).fit_transform(StandardScaler().fit_transform(X[h][:, cols]))
    fig, ax = plt.subplots(figsize=(8, 6))
    rng = np.random.default_rng(0)
    for t in ("tile", "wood", "rough_concrete", "bumpy"):
        m = ter[h] == t
        idx = np.nonzero(m)[0]
        idx = rng.choice(idx, min(1500, len(idx)), replace=False)
        ax.scatter(Z[idx, 0], Z[idx, 1], s=6, alpha=0.45, color=TERRAIN_COLOR[t], label=t, edgecolor="none")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("PCA cửa sổ khỏe (đặc trưng chuẩn hoá): tile và wood chồng nhau")
    ax.legend(markerscale=3)
    _save(fig, out, "16_pca_dia_hinh.png", made)


def write_tables(out, rows, log):
    d = os.path.join(out, "tables")
    os.makedirs(d, exist_ok=True)
    for name, rs in rows.items():
        if not rs:
            continue
        keys = list(dict.fromkeys(k for r in rs for k in r))
        with open(os.path.join(d, name + ".csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(rs)
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        log("không có openpyxl: chỉ ghi CSV")
        return
    wb = Workbook()
    wb.remove(wb.active)
    head_fill = PatternFill("solid", fgColor="257DE0")
    for name, rs in rows.items():
        if not rs:
            continue
        ws = wb.create_sheet(name[:31])
        keys = list(dict.fromkeys(k for r in rs for k in r))
        ws.append(keys)
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF"); c.fill = head_fill; c.alignment = Alignment(wrap_text=True, vertical="center")
        for r in rs:
            ws.append([r.get(k) for k in keys])
        for j, k in enumerate(keys, 1):
            width = max(len(str(k)), *(len(str(r.get(k, ""))) for r in rs)) + 2
            ws.column_dimensions[get_column_letter(j)].width = min(max(width, 9), 46)
        ws.freeze_panes = "B2"
    wb.save(os.path.join(out, "metrics.xlsx"))


def write_report(out, made, log):
    t3, t4 = _load(out, "terrain_report.json"), _load(out, "terrain_report_4class.json")
    a, bt, ba = _load(out, "anomaly_report.json"), _load(out, "terrain_benchmark.json"), _load(out, "anomaly_benchmark.json")
    td, dr, fc = _load(out, "temporal.json"), _load(out, "drift.json"), _load(out, "fault_ceiling.json")
    ex, au, ri = _load(out, "export_check.json"), _load(out, "dataset_audit.json"), _load(out, "run_info.json")
    L = ["# Báo cáo huấn luyện – nhận dạng địa hình & phát hiện sự cố cơ khí", ""]
    if au:
        s = au["summary"]
        L += [f"**Dữ liệu:** {s['n_sessions']} phiên, {s['n_windows']} cửa sổ 1 s × {s['n_features']} đặc trưng. "
              "train/val chỉ chứa phiên khỏe; lỗi chỉ ở test; chia theo PHIÊN.", ""]
    if ri:
        L += [f"Thời gian chạy toàn bộ: {ri['total_s'] / 60:.1f} phút.", ""]
    if t3:
        L += ["## 1. Nhận dạng địa hình", "", f"Đánh giá: {t3.get('cv')}, chỉ huấn luyện trên phiên khỏe.", "",
              "| Mô hình | Nhãn | macro-F1 | CI 95% | acc | đúng theo phiên |", "|---|---|---|---|---|---|"]
        for rep, tag in ((t3, "3 lớp"), (t4, "4 lớp")):
            if rep:
                for n, d in rep["models"].items():
                    L.append(f"| {n} ({d['kind']}) | {tag} | {d['macro_f1_loso']:.3f} | [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}] | {d['acc']:.3f} | {d['session_vote_acc']:.2f} |")
        if "permutation" in t3:
            p = t3["permutation"]["T3"]
            L += ["", f"Đối chứng hoán vị nhãn (T3): macro-F1 trung bình {p['mean']:.3f}, lớn nhất {p['max']:.3f} so với nhãn đúng {p['observed']:.3f} → không có dấu hiệu rò rỉ phiên."]
        L.append("")
    if a:
        L += ["## 2. Phát hiện bất thường (mô hình triển khai: A3/A4)", "",
              f"Ngưỡng chọn trên {a['calib_hours']:.2f} h dữ liệu khỏe (val + ngoài mẫu train), mục tiêu {a['target_fa_per_hour']:g} báo động giả/giờ; "
              f"test khỏe {a['test_hours_healthy']:.2f} h; tỉ lệ cửa sổ lỗi trên test {a['prevalence_test_windows']:.2f}.", "",
              "| Mô hình | PR-AUC | AUROC | FA/h test [CI95] | " + " | ".join(f"TPR/phiên {f}" for f in a["models"]["A3"]["per_fault"]) + " |",
              "|---|---|---|---|" + "---|" * len(a["models"]["A3"]["per_fault"])]
        for m, d in a["models"].items():
            L.append(f"| {m} | {d['pr_auc']:.3f} | {d['auroc']:.3f} | {d['fa_per_hour']:.1f} [{d['fa_per_hour_ci95'][0]:.1f}, {d['fa_per_hour_ci95'][1]:.1f}] | "
                     + " | ".join(f"{v['tpr_window']:.2f} / {v['session_recall']:.2f}" for v in d["per_fault"].values()) + " |")
        if a.get("A0b"):
            L += ["", "A0b (điện trở trong theo phiên): " + ", ".join(f"{f} {v['flag_rate']:.2f}" for f, v in a["A0b"]["per_fault"].items()) + " (tỉ lệ phiên bị báo)."]
        L.append("")
    if fc:
        L += ["## 3. Chẩn đoán: đặc trưng có chứa tín hiệu lỗi không? (trần có giám sát, KHÔNG triển khai)", "",
              "| Lỗi | AUROC có giám sát | AUROC A3 (chỉ học khỏe) |", "|---|---|---|"]
        for f, d in fc["per_fault"].items():
            L.append(f"| {f} | {d['auroc_vs_healthy']:.3f} | {a['models']['A3']['per_fault'][f]['auroc']:.3f} |" if a else f"| {f} | {d['auroc_vs_healthy']:.3f} | – |")
        L.append("")
    if td:
        L += ["## 4. Quy tắc theo thời gian (A3)", "", "| Quy tắc | FA/h test | phiên lỗi phát hiện | trễ trung vị (s) |", "|---|---|---|---|"]
        for n in ("P2", "P3", "P4", "CUSUM", "EWMA"):
            x = td["A3"][n]
            if not x.get("applicable", True):
                L.append(f"| {n} | không áp dụng: {x['note']} | | |")
                continue
            dl = "-" if x["median_delay_s"] is None else f"{x['median_delay_s']:.1f}"
            L.append(f"| {n} | {x['fa_per_hour']:.1f} | {x['session_recall']:.2f} | {dl} |")
        L.append("")
    if dr:
        L += ["## 4b. Trôi chậm (mô phỏng)", "", "Báo động giả/giờ trên test khỏe khi cộng độ trôi δ·σ vào đặc trưng:", "",
              "| Kịch bản | Bộ | " + " | ".join(f"δ={x:g}" for x in dr["deltas"]) + " |", "|---|---|" + "---|" * len(dr["deltas"])]
        for s_, v in dr["scenarios"].items():
            for d_, q in v.items():
                L.append(f"| {s_} | {d_} | " + " | ".join(f"{x:.1f}" for x in q["fa_per_hour"]) + " |")
        L.append("")
    if bt:
        best = max(bt["results"].items(), key=lambda kv: kv[1]["macro_f1"])
        L += ["## 5. So sánh thuật toán", "", f"Địa hình: tốt nhất {best[0]} macro-F1 {best[1]['macro_f1']:.3f}; RF|ALL (bản trên ESP32) {bt['results'].get('RF|ALL', {}).get('macro_f1', float('nan')):.3f}."]
        if ba:
            rb = ba["report"]["models"]
            b2 = max(rb.items(), key=lambda kv: kv[1]["pr_auc"])
            L.append(f"Bất thường: PR-AUC cao nhất {b2[0]} = {b2[1]['pr_auc']:.3f} (A3 = {rb['A3']['pr_auc']:.3f}).")
        L.append("")
    if ex:
        v = ex.get("verify", {})
        L += ["## 6. Xuất mô hình cho ESP32", "", f"model_data.h: {ex['trees']} cây, {ex['nodes']} nút, {ex['leaves']} lá, lớp {ex['classes']}, ID `{ex['id']}`."]
        if "class_agreement" in v:
            L.append(f"Khớp C++/Python trên {v['n']} cửa sổ: địa hình {v['class_agreement']:.2%}, quyết định vượt ngưỡng A3 {v['over_a3_agreement']:.2%}, A4 {v['over_a4_agreement']:.2%}"
                     + (f", cờ báo động CUSUM {v['alarm_cusum_agreement']:.2%}" if "alarm_cusum_agreement" in v else "") + f" → {'ĐẠT' if v['pass'] else 'KHÔNG ĐẠT'}.")
        d = v.get("cusum_deployed_test")
        if d:
            L += ["", "**Báo động chính trên chip = CUSUM của A3** (`trn::Result::alarm_cusum`, cũng là cờ `anomaly` đưa vào lớp thích nghi). "
                  "Hiệu năng của đúng tham số đã xuất, trên tập test:", "",
                  "| Mức | ngưỡng h | báo động giả/giờ (test khỏe) [CI95] | phiên lỗi được báo | " + " | ".join(d["alarm"]["recall_by_fault"]) + " | trễ trung vị (s) |",
                  "|---|---|---|---|" + "---|" * len(d["alarm"]["recall_by_fault"]) + "---|"]
            for name, lab in (("alarm", "báo động (chính)"), ("warn", "cảnh báo sớm (chỉ hiển thị)")):
                x = d[name]
                L.append(f"| {lab} | {x['h']:.2f} | {x['fa_per_hour']:.1f} [{x['fa_ci95'][0]:.1f}; {x['fa_ci95'][1]:.1f}] | {x['session_recall']:.2f} | "
                         + " | ".join(f"{q:.2f}" for q in x["recall_by_fault"].values()) + f" | {x['median_delay_s']} |")
        L.append("")
    L += ["## Hình", ""] + [f"- `figures/{os.path.basename(p)}`" for p in made] + ["", "Bảng số liệu: `tables/*.csv`, `metrics.xlsx`. Nhật ký: `train_log.txt`.", ""]
    open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8").write("\n".join(L))


def make_all(out, data, log=print):
    made, rows = [], {}
    fig_pipeline(out, made)
    for fn in (lambda: fig_dataset(out, data, made), lambda: fig_terrain(out, made, rows), lambda: fig_confusion(out, made),
               lambda: fig_importance(out, made, rows), lambda: fig_bench_terrain(out, made, rows), lambda: fig_anomaly(out, made, rows),
               lambda: fig_bench_anomaly(out, made, rows), lambda: fig_temporal(out, made, rows), lambda: fig_drift(out, made, rows),
               lambda: fig_ceiling(out, made, rows), lambda: fig_pca(out, data, made)):
        fn()
    write_tables(out, rows, log)
    write_report(out, made, log)
    log(f"đã ghi {len(made)} hình vào {os.path.join(out, 'figures')}, {len(rows)} bảng vào {os.path.join(out, 'tables')} + metrics.xlsx, REPORT.md")
    return made


def main():
    ap = argparse.ArgumentParser()
    root = os.path.abspath(os.path.join(HERE, ".."))
    ap.add_argument("--out", default=os.path.join(root, "out"))
    ap.add_argument("--data", default=os.path.join(root, "data"))
    a = ap.parse_args()
    make_all(a.out, a.data)


if __name__ == "__main__":
    main()
