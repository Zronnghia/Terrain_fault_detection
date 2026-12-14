#!/usr/bin/env python3
import os
import re
import shutil
import subprocess
from PIL import Image, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "firmware", "src", "main.cpp")
OUT_SVG = os.path.join(HERE, "so_do_noi_day.svg")
OUT_PNG = os.path.join(HERE, "so_do_noi_day.png")

code = open(SRC, encoding="utf-8").read()
P = {m.group(1): int(m.group(2)) for m in re.finditer(r"PIN_([A-Z0-9_]+)\s*=\s*(\d+)", code)}
for m in re.finditer(r"constexpr int ((?:PIN_[A-Z0-9_]+\s*=\s*\d+,?\s*)+);", code):
    for n, v in re.findall(r"PIN_([A-Z0-9_]+)\s*=\s*(\d+)", m.group(0)):
        P[n] = int(v)
ADDR = {k: int(v, 16) for k, v in re.findall(r"\b(MPU_ADDR|INA_L|INA_R)\s*=\s*(0x[0-9A-Fa-f]+)", code)}

W, H = 3000, 1800
FONT = "DejaVu Sans, Segoe UI, Arial, sans-serif"
out = []
def add(s): out.append(s)
def esc(t): return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def text(x, y, t, size=20, anchor="start", bold=False, fill="#111827"):
    add(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{"bold" if bold else "normal"}" fill="{fill}">{esc(t)}</text>')
def rect(x, y, w, h, fill="#ffffff", stroke="#374151", sw=2.5, rx=12):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def poly(pts, color, sw=4, dash=None):
    d = " ".join(f"{x},{y}" for x, y in pts)
    add(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
def dot(x, y, color, r=6): add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

C = dict(bat="#d62828", v5="#ca8a04", pwm="#ea580c", enc="#0e7490", i2c0="#1d4ed8", int0="#0284c7",
         i2c1="#7c3aed", i2c2="#a21caf", spi="#15803d", motor="#7c2d12", gnd="#374151")
TAG = {"+BAT": ("#fde2e2", C["bat"]), "GND": ("#e5e7eb", C["gnd"]), "3V3": ("#fce7f3", "#be185d"),
       "5V": ("#fef3c7", "#b45309"), "3V3/5V": ("#fef9c3", "#a16207")}
def tag(cx, cy, label, w=96, h=32):
    f, s = TAG[label]
    rect(cx - w / 2, cy - h / 2, w, h, f, s, 2.5, 8)
    text(cx, cy + 7, label, 20, "middle", True, s)
def edge_tag(px, py, label, side):
    s = TAG[label][1]; w = 96
    if side == "L": poly([(px, py), (px - 18, py)], s, 3); tag(px - 18 - w / 2, py, label)
    else: poly([(px, py), (px + 18, py)], s, 3); tag(px + 18 + w / 2, py, label)
def vtag(px, py, label, up=False):
    s = TAG[label][1]
    if up: poly([(px, py), (px, py - 22)], s, 3); tag(px, py - 22 - 16, label)
    else: poly([(px, py), (px, py + 22)], s, 3); tag(px, py + 22 + 16, label)

text(60, 62, "Sơ đồ nối dây xe vi sai ESP32-S3: thu dữ liệu IMU, dòng/áp động cơ và encoder", 36, "start", True)
text(60, 100, "Bản đồng bộ phần cứng thực tế (ESP32-S3 N16R8 XMC). Các nhãn cùng tên (3V3, 5V, +BAT, GND) được nối chung với nhau.", 22, "start", False, "#4b5563")

EX, EY, EW, EH = 830, 480, 400, 900
rect(EX, EY, EW, EH, "#f8fafc", "#111827", 3.5, 14)
text(EX + EW / 2, 712, "ESP32-S3", 30, "middle", True)
text(EX + EW / 2, 748, "DevKitC-1 N16R8", 22, "middle")
text(EX + EW / 2, 780, "(flash XMC 0x207018)", 18, "middle", False, "#4b5563")
def esp_left(y, gpio, color):
    text(EX + 14, y + 7, f"GPIO{gpio}", 20, "start", True); return (EX, y)
def esp_right(y, gpio):
    text(EX + EW - 14, y + 7, f"GPIO{gpio}", 20, "end", True); return (EX + EW, y)

Y_IN1, Y_IN2, Y_EA, Y_EB = 580, 616, 910, 946
Y_M = [1190, 1226, 1262, 1298]

CW = 460
def chain(x0, side, name, ina_addr_txt, pins):
    sig = x0 + CW if side == "L" else x0
    tg = x0 if side == "L" else x0 + CW
    tgside = "L" if side == "L" else "R"
    tx = x0 + 70
    def pin_label(y, t):
        if side == "L": text(sig - 12, y + 7, t, 19, "end", True)
        else: text(sig + 12, y + 7, t, 19, "start", True)
    def tag_label(y, t):
        if side == "L": text(tg + 12, y + 7, t, 19, "start", True)
        else: text(tg - 12, y + 7, t, 19, "end", True)
    iy = 250
    rect(x0, iy, CW, 230, "#ffffff", "#1f2937")
    text(tx, iy + 30, f"INA226 {name} · 0x{ina_addr_txt[0]:02X}", 22, "start", True)
    text(tx, iy + 128, f"Đo dòng nguồn driver {name}", 19)
    text(tx, iy + 154, ina_addr_txt[1], 19)
    text(tx, iy + 180, "Shunt R100 (0,1 Ω, ±819 mA)", 19)
    text(tx, iy + 206, "Nối VBS với IN− (đã xác nhận)", 19)
    pin_label(300, "SCL"); pin_label(340, "SDA")
    tag_label(300, "VCC"); tag_label(340, "GND")
    edge_tag(tg, 300, "3V3", tgside); edge_tag(tg, 340, "GND", tgside)
    text(x0 + 400, iy + 22, "IN+", 19, "middle", True); text(x0 + 400, iy + 222, "IN−", 19, "middle", True)
    vtag(x0 + 400, iy, "+BAT", up=True)
    dy = 540
    rect(x0, dy, CW, 240, "#ffffff", "#1f2937")
    text(tx, dy + 30, f"DRV8871 {name}", 22, "start", True)
    text(tx, dy + 110, "PWM 20 kHz, 8 bit", 19)
    text(tx, dy + 136, "Slow decay:", 19)
    text(tx, dy + 162, "tiến IN1=1, IN2=PWM đảo", 19)
    text(tx, dy + 188, "ILIM: R theo dòng kẹt", 19)
    pin_label(Y_IN1, "IN1"); pin_label(Y_IN2, "IN2")
    tag_label(700, "GND"); edge_tag(tg, 700, "GND", tgside)
    text(x0 + 400, dy + 22, "VM", 19, "middle", True)
    text(x0 + 140, dy + 230, "OUT1", 19, "middle", True); text(x0 + 260, dy + 230, "OUT2", 19, "middle", True)
    poly([(x0 + 400, iy + 230), (x0 + 400, dy)], C["bat"], 6)
    my = 840
    rect(x0, my, CW, 230, "#ffffff", "#1f2937")
    text(tx, my + 62, f"Động cơ {name} + encoder", 22, "start", True)
    text(tx, my + 100, "JGA25-370 12 V, encoder AB", 19)
    text(tx, my + 126, "Cấp encoder 3,3 V,", 19)
    text(tx, my + 152, "không cấp 5 V", 19)
    text(x0 + 140, my + 22, "M1", 19, "middle", True); text(x0 + 260, my + 22, "M2", 19, "middle", True)
    pin_label(Y_EA, "A"); pin_label(Y_EB, "B")
    tag_label(Y_EA, "VCC"); tag_label(Y_EB, "GND")
    edge_tag(tg, Y_EA, "3V3", tgside); edge_tag(tg, Y_EB, "GND", tgside)
    poly([(x0 + 140, dy + 240), (x0 + 140, my)], C["motor"], 6)
    poly([(x0 + 260, dy + 240), (x0 + 260, my)], C["motor"], 6)
    cy = 810
    poly([(x0 + 140, cy), (x0 + 188, cy)], C["motor"], 3); poly([(x0 + 212, cy), (x0 + 260, cy)], C["motor"], 3)
    poly([(x0 + 188, cy - 16), (x0 + 188, cy + 16)], C["motor"], 4); poly([(x0 + 212, cy - 16), (x0 + 212, cy + 16)], C["motor"], 4)
    dot(x0 + 140, cy, C["motor"], 5); dot(x0 + 260, cy, C["motor"], 5)
    text(x0 + 282, cy + 6, "tụ gốm 0,1 µF", 18, "start", False, C["motor"])
    ex = EX if side == "L" else EX + EW
    def wire(y, color): poly([(sig, y), (ex, y)], color, 4)
    wire(Y_IN1, C["pwm"]); wire(Y_IN2, C["pwm"]); wire(Y_EA, C["enc"]); wire(Y_EB, C["enc"])

XL, XR = 150, 1450
chain(XL, "L", "trái", (ADDR["INA_L"], "A0 = A1 = GND · Wire1"), None)
chain(XR, "R", "phải", (ADDR["INA_R"], "A0 = A1 = GND · I2C mềm"), None)
gp = {"IN1_L": P["ML_A"], "IN2_L": P["ML_B"], "IN1_R": P["MR_A"], "IN2_R": P["MR_B"],
      "EA_L": P["ENC_L_A"], "EB_L": P["ENC_L_B"], "EA_R": P["ENC_R_A"], "EB_R": P["ENC_R_B"]}
esp_left(Y_IN1, gp["IN1_L"], 0); esp_left(Y_IN2, gp["IN2_L"], 0); esp_left(Y_EA, gp["EA_L"], 0); esp_left(Y_EB, gp["EB_L"], 0)
esp_right(Y_IN1, gp["IN1_R"]); esp_right(Y_IN2, gp["IN2_R"]); esp_right(Y_EA, gp["EA_R"]); esp_right(Y_EB, gp["EB_R"])

l_sda_x, l_scl_x, r_scl_x, r_sda_x = 880, 970, 1090, 1180
for x, gpio, sig_name in (
    (l_sda_x, P["INA_L_SDA"], "SDA"),
    (l_scl_x, P["INA_L_SCL"], "SCL"),
    (r_scl_x, P["INA_R_SCL"], "SCL"),
    (r_sda_x, P["INA_R_SDA"], "SDA"),
):
    text(x, EY + 26, f"GPIO{gpio}", 18, "middle", True)
    text(x, EY + 48, sig_name, 18, "middle", True)

poly([(l_sda_x, EY), (l_sda_x, 340), (XL + CW, 340)], C["i2c1"], 4)
poly([(l_scl_x, EY), (l_scl_x, 300), (XL + CW, 300)], C["i2c1"], 4)
text(685, 290, "I2C bus 1 · SCL", 18, "start", True, C["i2c1"])
text(685, 366, "I2C bus 1 · SDA", 18, "start", True, C["i2c1"])

poly([(r_scl_x, EY), (r_scl_x, 300), (XR, 300)], C["i2c2"], 4)
poly([(r_sda_x, EY), (r_sda_x, 340), (XR, 340)], C["i2c2"], 4)
text(1245, 290, "I2C mềm · SCL", 18, "start", True, C["i2c2"])
text(1245, 366, "I2C mềm · SDA", 18, "start", True, C["i2c2"])

mx, my0 = XL, 1140
rect(mx, my0, CW, 230, "#ffffff", "#1f2937")
text(mx + 70, my0 + 30, "MPU6050 (GY-521)", 22, "start", True)
text(mx + 70, my0 + 128, f"I2C bus 0 · 0x{ADDR['MPU_ADDR']:02X}", 19)
text(mx + 70, my0 + 154, "AD0 nối GND", 19)
text(mx + 70, my0 + 180, "INT bắt buộc nối", 19)
for y, lab, col in ((Y_M[0], "SDA", C["i2c0"]), (Y_M[1], "SCL", C["i2c0"]), (Y_M[2], "INT", C["int0"])):
    text(mx + CW - 12, y + 7, lab, 19, "end", True)
    poly([(mx + CW, y), (EX, y)], col, 4)
for y, lab, tg in ((Y_M[0], "VCC", "3V3"), (Y_M[1], "GND", "GND"), (Y_M[2], "AD0", "GND")):
    text(mx + 12, y + 7, lab, 19, "start", True); edge_tag(mx, y, tg, "L")
esp_left(Y_M[0], P["IMU_SDA"], 0); esp_left(Y_M[1], P["IMU_SCL"], 0); esp_left(Y_M[2], P["IMU_INT"], 0)
text(660, Y_M[0] - 12, "I2C bus 0", 18, "start", True, C["i2c0"])

sx, sy = XR, 1140
rect(sx, sy, CW, 280, "#ffffff", "#1f2937")
text(sx + 95, sy + 30, "Module thẻ microSD", 22, "start", True)
text(sx + 95, sy + 128, "SPI · thẻ FAT32 (đã thử 64 GB)", 18)
text(sx + 95, sy + 154, "VCC 5 V (IC đổi mức), logic 3,3 V", 18)
text(sx + 95, sy + 180, "SdFat 10 MHz + 160 xung mồi", 18)
sd = [(Y_M[0], "CS", P["SD_CS"]), (Y_M[1], "MOSI", P["SD_MOSI"]), (Y_M[2], "SCK", P["SD_SCK"]), (Y_M[3], "MISO", P["SD_MISO"])]
for y, lab, g in sd:
    text(sx + 12, y + 7, lab, 19, "start", True)
    poly([(sx, y), (EX + EW, y)], C["spi"], 4); esp_right(y, g)
text(1275, Y_M[0] - 12, "SPI", 18, "start", True, C["spi"])
text(sx + CW - 12, Y_M[0] + 7, "VCC", 19, "end", True); edge_tag(sx + CW, Y_M[0], "5V", "R")
text(sx + CW - 12, Y_M[1] + 7, "GND", 19, "end", True); edge_tag(sx + CW, Y_M[1], "GND", "R")

by = EY + EH
V5X, GX, TX3, BX = 900, 960, 1030, 1180
for x, lab in ((V5X, "5V"), (GX, "GND"), (TX3, "3V3"), (BX, f"GPIO{P['BTN']}")):
    text(x, by - 12, lab, 19, "middle", True)
poly([(GX, by), (GX, by + 40)], C["gnd"], 3); tag(GX, by + 56, "GND")
poly([(TX3, by), (TX3, by + 90)], "#be185d", 3); tag(TX3, by + 106, "3V3")
TOP = 1540
bx = 860
rect(bx, TOP, 290, 230, "#ffffff", "#1f2937")
text(V5X, TOP + 24, "OUT+", 19, "middle", True)
text(bx + 70, TOP + 62, "Buck MP1584", 22, "start", True)
text(bx + 70, TOP + 88, "đầu ra 5 V", 19)
text(bx + 70, TOP + 150, "Chỉnh đúng 5 V bằng", 19); text(bx + 70, TOP + 176, "đồng hồ trước khi", 19); text(bx + 70, TOP + 202, "nối vào chân 5V", 19)
poly([(V5X, by), (V5X, TOP)], C["v5"], 5)
text(bx + 12, TOP + 107, "IN+", 19, "start", True); edge_tag(bx, TOP + 100, "+BAT", "L")
text(bx + 12, TOP + 143, "IN−", 19, "start", True); edge_tag(bx, TOP + 136, "GND", "L")
nx = 1230
poly([(BX, by), (BX, 1500), (nx + 100, 1500), (nx + 100, TOP)], C["gnd"], 4)
rect(nx, TOP, 300, 130, "#ffffff", "#1f2937")
text(nx + 20, TOP + 40, "Nút bấm bật/tắt ghi", 21, "start", True)
text(nx + 20, TOP + 74, "nối GPIO21 xuống GND", 19)
text(nx + 20, TOP + 100, "Bấm: bắt đầu / dừng ghi", 19)
edge_tag(nx + 300, TOP + 65, "GND", "R")
rect(XL, TOP, 410, 230, "#ffffff", "#1f2937")
text(XL + 20, TOP + 40, "Pin 3S + BMS", 22, "start", True)
text(XL + 20, TOP + 140, "→ công tắc nguồn → cầu chì", 19)
text(XL + 20, TOP + 168, "Tụ lọc 470–1000 µF trên +BAT", 19)
text(XL + 20, TOP + 196, "Mass chung một điểm", 19)
text(XL + 410 - 12, TOP + 107, "+", 24, "end", True); edge_tag(XL + 410, TOP + 100, "+BAT", "R")
text(XL + 410 - 12, TOP + 143, "−", 24, "end", True); edge_tag(XL + 410, TOP + 136, "GND", "R")

lx, ly = 1660, 1480
text(lx, ly, "Chú giải màu dây", 22, "start", True)
leg = [("Công suất +BAT", C["bat"]), ("5 V cấp ESP32", C["v5"]), ("PWM → DRV8871", C["pwm"]), ("Encoder A/B", C["enc"]),
       ("I2C bus 0 (MPU6050)", C["i2c0"]), ("I2C bus 1 (INA226 trái)", C["i2c1"]),
       ("I2C mềm (INA226 phải)", C["i2c2"]), ("SPI (thẻ SD)", C["spi"]), ("Dây động cơ", C["motor"])]
for i, (lab, col) in enumerate(leg):
    cyy = ly + 34 + i * 28
    poly([(lx, cyy), (lx + 40, cyy)], col, 6); text(lx + 52, cyy + 7, lab, 18)

PX, PW = 2100, 840
add('<line x1="2060" y1="40" x2="2060" y2="1760" stroke="#d1d5db" stroke-width="2"/>')
text(PX, 62, "Giải thích sơ đồ", 34, "start", True)
FS, LH = 21, 30
font = None
for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", r"C:\Windows\Fonts\arial.ttf"):
    if os.path.exists(fp):
        font = ImageFont.truetype(fp, FS)
        break
if font is None:
    font = ImageFont.load_default()
def wrap(t, width):
    words, lines, cur = t.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if font.getlength(trial) <= width: cur = trial
        else: lines.append(cur); cur = w
    lines.append(cur); return lines
secs = [
 (C["bat"], "Đường công suất (đỏ)", "Pin 3S + BMS → công tắc, cầu chì → IN+ của INA226 → IN− → VM của DRV8871 → OUT1, OUT2 → động cơ. INA226 mắc nối tiếp trên dây +, nên đo dòng NGUỒN (xấp xỉ duty × dòng động cơ), không phải dòng động cơ."),
 (C["v5"], "Nguồn logic", "Buck MP1584 hạ xuống 5 V cấp chân 5V của ESP32; phải chỉnh bằng đồng hồ trước khi nối. Chân 3V3 của ESP32 cấp MPU6050, hai INA226 và hai encoder. Không cắm USB cùng lúc với buck nếu chưa kiểm tra board có diode chống ngược."),
 (C["i2c0"], "I2C bus 0 (xanh dương)", f"MPU6050: SDA GPIO{P['IMU_SDA']}, SCL GPIO{P['IMU_SCL']}, INT GPIO{P['IMU_INT']}, AD0 nối GND (địa chỉ 0x{ADDR['MPU_ADDR']:02X}). Chân INT bắt buộc nối vì ngắt DATA_READY đồng bộ việc lấy mẫu 1 kHz."),
 (C["i2c1"], "Hai bus INA226 (tím / hồng tím)", f"Hai INA226 giữ nguyên 0x{ADDR['INA_L']:02X} (A0 = A1 = GND, không cần hàn) và tách 2 bus riêng: trái dùng Wire1 (SDA GPIO{P['INA_L_SDA']}, SCL GPIO{P['INA_L_SCL']}); phải dùng I2C mềm open-drain (SDA GPIO{P['INA_R_SDA']}, SCL GPIO{P['INA_R_SCL']}, tránh chân PSRAM 35–37). Cả hai nối VBS với IN−."),
 (C["pwm"], "Điều khiển động cơ (cam)", f"DRV8871 trái: IN1 GPIO{P['ML_A']}, IN2 GPIO{P['ML_B']}. Phải: IN1 GPIO{P['MR_A']}, IN2 GPIO{P['MR_B']}. PWM 20 kHz, 8 bit, slow decay (tiến: IN1 = 1, IN2 = PWM đảo). Chọn R_ILIM theo dòng kẹt."),
 (C["enc"], "Encoder (xanh ngọc)", f"Trái: A GPIO{P['ENC_L_A']}, B GPIO{P['ENC_L_B']}. Phải: A GPIO{P['ENC_R_A']}, B GPIO{P['ENC_R_B']}. Cấp 3,3 V, không cấp 5 V. Đã xác nhận quay tiến đếm dương trên xe thật."),
 (C["spi"], "Thẻ SD (xanh lá, SPI)", f"CS GPIO{P['SD_CS']}, MOSI GPIO{P['SD_MOSI']}, SCK GPIO{P['SD_SCK']}, MISO GPIO{P['SD_MISO']}. VCC 5 V (IC đổi mức). Dùng SdFat + mồi 160 xung clock, SPI 2 MHz, ghi thẳng hàng 512 B, SD_WRITE_TIMEOUT = 5000 ms (đã chạy trên thẻ SDXC 64 GB FAT32)."),
 (C["gnd"], "Nút bấm, mass, chống nhiễu", f"Nút bấm nối GPIO{P['BTN']} xuống GND, bấm để bắt đầu hoặc dừng ghi. Mass của pin, driver và ESP32 nối chung một điểm. Tụ gốm 0,1 µF ở hai đầu mỗi động cơ."),
 ("#b91c1c", "Trạng thái thực tế & việc cần đo", "Đã chạy OK trên ESP32-S3 N16R8 (bootloader XMC 0x207018, KHÔNG dùng pio run -t upload): wheel_radius_m = 32,5 mm, track_m = 183 mm, gz_sign = +1, cpr_r = 897,6, log 60–78 s q_dropped=0, enc L đã chuyển sang GPIO5/4 hết bad. Đã chốt dấu tiến dương trên GPIO5/4 và xong Bước 3 (motor_params.json)."),
]
y = 115
for col, head, body in secs:
    rect(PX, y - 16, 20, 20, col, col, 0, 4)
    text(PX + 34, y, head, 24, "start", True)
    y += LH
    for ln in wrap(body, PW - 10):
        text(PX, y, ln, FS); y += LH
    y += 16
panel_bottom = y

svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}"><rect width="{W}" height="{H}" fill="#ffffff"/>' + "".join(out) + "</svg>"
open(OUT_SVG, "w", encoding="utf-8").write(svg)

def render_png():
    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        subprocess.check_call([rsvg, "-w", str(W), "-o", OUT_PNG, OUT_SVG])
        return "rsvg-convert"
    edge_paths = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    browser = next((p for p in edge_paths if p and os.path.exists(p)), None)
    if browser:
        html_path = os.path.join(HERE, "_tmp_wiring_render.html")
        try:
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(
                    '<!DOCTYPE html><html><head><meta charset="utf-8"></head>'
                    f'<body style="margin:0;padding:0;overflow:hidden;background:#fff">'
                    f'<img src="so_do_noi_day.svg" width="{W}" height="{H}" style="display:block"></body></html>'
                )
            url = "file:///" + html_path.replace("\\", "/")
            subprocess.check_call([
                browser, "--headless", "--disable-gpu", "--no-sandbox",
                f"--window-size={W},{H}", "--force-device-scale-factor=1",
                "--hide-scrollbars", f"--screenshot={OUT_PNG}", url,
            ])
            im = Image.open(OUT_PNG)
            if im.size != (W, H):
                im = im.crop((0, 0, min(im.width, W), min(im.height, H)))
                if im.size != (W, H):
                    im = im.resize((W, H), Image.Resampling.LANCZOS)
                im.save(OUT_PNG)
            else:
                im.close()
            return browser
        finally:
            if os.path.exists(html_path):
                os.remove(html_path)
    import fitz
    doc = fitz.open(OUT_SVG)
    pix = doc[0].get_pixmap(dpi=72)
    pix.save(OUT_PNG)
    return "fitz"

renderer = render_png()
print(f"panel bottom y = {panel_bottom} (phải < 1760), renderer = {renderer}")
