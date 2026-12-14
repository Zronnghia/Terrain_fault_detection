#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import random
import re
import sys
import threading
import time

import profiles as P

MARGIN_MS = 100
DITHER_MS = 5.0
FAULTS = ("none", "wheel_block", "load_imbalance", "weak_battery", "bumpy_wheel")


def build_schedule(cmds, rng, dither_ms=DITHER_MS):
    out, t = [], 0.0
    for l, r, ms, end in cmds:
        verb = "n" if end == "coast" else "m"
        out.append((t + rng.uniform(0, dither_ms) / 1000.0, f"{verb} {l} {r} {ms + MARGIN_MS}"))
        t += ms / 1000.0
    return out, t


def precise_wait_until(t_abs):
    while True:
        d = t_abs - time.perf_counter()
        if d <= 0:
            return
        time.sleep(d - 0.002 if d > 0.004 else 0)


class Link:
    def __init__(self, ser):
        self.ser, self.lines, self._stop = ser, [], False
        self.th = threading.Thread(target=self._rd, daemon=True)
        self.th.start()

    def _rd(self):
        buf = b""
        while not self._stop:
            try:
                chunk = self.ser.read(256)
            except Exception:
                return
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self.lines.append(line.decode("utf-8", "replace").strip())

    def send(self, text):
        self.ser.write((text + "\n").encode())
        self.ser.flush()

    def wait_for(self, pattern, timeout, start=0):
        t0 = time.time()
        rx = re.compile(pattern)
        while time.time() - t0 < timeout:
            for ln in self.lines[start:]:
                m = rx.search(ln)
                if m:
                    return m
            time.sleep(0.02)
        return None

    def close(self):
        self._stop = True


def append_manifest(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "session_id", "terrain", "fault", "role", "battery_v_start", "date", "notes"])
        if new:
            w.writeheader()
        w.writerow(row)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--profile", required=True, choices=sorted(P.PROFILES))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="không hỏi xác nhận trước khi chạy")
    ap.add_argument("--seed", type=int, default=None, help="hạt giống cho dither/ hồ sơ calib (mặc định: ngẫu nhiên)")
    ap.add_argument("--manifest")
    ap.add_argument("--session-id")
    ap.add_argument("--terrain", default="")
    ap.add_argument("--fault", default="none")
    ap.add_argument("--role", default="", choices=("", "calib", "train", "val", "test"))
    ap.add_argument("--battery-v", default="", help="điện áp pin trước khi chạy (đo bằng đồng hồ)")
    ap.add_argument("--notes", default="")
    a = ap.parse_args(argv)

    rng = random.Random(a.seed)
    cmds = P.PROFILES[a.profile](a.seed or 0) if a.profile.startswith("calib") else P.PROFILES[a.profile]()
    sched, total_s = build_schedule(cmds, rng)
    print(f"hồ sơ '{a.profile}': {len(sched)} lệnh, ~{total_s:.0f} s")
    if a.dry_run:
        for t, txt in sched:
            print(f"  t = {t:8.3f} s  {txt}")
        return 0
    if not a.port:
        sys.exit("thiếu --port (hoặc dùng --dry-run)")
    if a.role in ("train", "val") and a.fault != "none":
        sys.exit("tập train/val chỉ được chứa phiên khỏe (--fault none)")
    if a.manifest and not (a.session_id and a.role):
        sys.exit("--manifest cần --session-id và --role")
    if a.profile.startswith("terrain") and a.manifest and not a.terrain:
        sys.exit("hồ sơ terrain cần --terrain khi ghi manifest")
    if a.profile.startswith("calib"):
        print("HIỆU CHUẨN: NHẤC BÁNH KHỎI MẶT ĐẤT (đặt xe lên khối đỡ), hai bánh quay tự do tới ~100% tốc độ.")
    else:
        min_len = ">= 1,0 m" if a.profile == "terrain_short" else ">= 3 m"
        print(f"Đặt xe trên '{a.terrain or '?'}' với khoảng chạy thẳng {min_len}. Hồ sơ chạy ~{total_s:.0f} s, xe đi quãng đường {'ngắn' if a.profile == 'terrain_short' else 'dài'}.")
    if not a.yes:
        input("Enter để bắt đầu, Ctrl+C để huỷ... ")

    import serial
    ser = serial.Serial()
    ser.port = a.port
    ser.baudrate = a.baud
    ser.timeout = 0.05
    ser.dtr = False
    ser.rts = False
    ser.open()
    ser.reset_input_buffer()
    time.sleep(0.3)
    link = Link(ser)
    mark = len(link.lines)
    rc = 1
    try:
        link.send("r")
        m = link.wait_for(r"\[REC\] bat dau ghi (\S+)", 4.0, mark)
        if not m:
            print("Không thấy '[REC] bat dau ghi': kiểm tra thẻ SD (xem dòng [SD] khi khởi động). Dừng.")
            return 2
        sdname = m.group(1).lstrip("/")
        print(f"đang ghi {sdname}")
        time.sleep(1.0)
        t0 = time.perf_counter()
        for t, txt in sched:
            precise_wait_until(t0 + t)
            for ln in link.lines[mark:]:
                if "[REC] LOI" in ln:
                    print(f"Dừng sớm tại t={t:.2f}s (trước lệnh '{txt}'): {ln}")
                    return 5
            link.send(txt)
        precise_wait_until(t0 + total_s)
        time.sleep(1.0)
        mark2 = len(link.lines)
        link.send("s")
        m = link.wait_for(r"\[REC\] dung\. q_dropped=(\d+) imu_missed=(\d+) slow_late=(\d+) sd_write_max=(\d+)", 5.0, mark2)
        time.sleep(0.1)
        rec_msgs = [ln for ln in link.lines[mark:] if any(tag in ln for tag in ("[REC] LOI", "[REC] CANH BAO", "[REC] dung."))]
        if not m:
            for ln in rec_msgs:
                print(ln)
            print("Không thấy dòng '[REC] dung': file có thể chưa đóng đúng. Kiểm tra lại rồi chạy analyze_log.py")
            return 3
        qd, im, sl, sdm = (int(x) for x in m.groups())
        print(f"kết thúc: q_dropped={qd} imu_missed={im} slow_late={sl} sd_write_max={sdm} us")
        for ln in rec_msgs:
            print(ln)
        im_tol = int(0.001 * 1000 * total_s)
        rc = 0 if (qd == 0 and im <= im_tol) else 4
        if rc:
            print(f"CÓ MẤT MẪU: q_dropped={qd}, imu_missed={im} (cho phép <= {im_tol}, tức 0,1%): đừng đưa vào dữ liệu chính thức.")
        if a.manifest:
            append_manifest(a.manifest, dict(file=sdname, session_id=a.session_id, terrain=a.terrain, fault=a.fault, role=a.role,
                                            battery_v_start=a.battery_v, date=time.strftime("%Y-%m-%d"),
                                            notes=(a.notes + (" | MẤT MẪU" if rc else "")).strip(" |")))
            print(f"đã ghi manifest {a.manifest}. Chép {sdname} từ thẻ SD vào cùng thư mục với manifest.")
        return rc
    except KeyboardInterrupt:
        print("\nHuỷ: dừng xe và đóng file.")
        return 130
    finally:
        try:
            link.send("s")
            time.sleep(0.3)
            link.send("n 32767 32767 0")
            time.sleep(0.05)
        except Exception:
            pass
        link.close()
        ser.close()


if __name__ == "__main__":
    sys.exit(main())
