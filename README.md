# terrain-fault-detection

Nhận dạng địa hình và phát hiện sự cố cơ khí cho xe hai bánh vi sai dùng ESP32-S3, từ IMU MPU-6050 (1 kHz), hai INA226 đo dòng/áp nguồn driver (200 Hz), encoder hai bánh và lệnh PWM.

- Địa hình (có giám sát, chỉ học trên phiên khỏe): `smooth` (gộp `tile` và `wood`), `rough_concrete`, `bumpy`.
- Sự cố (không giám sát, chỉ xuất hiện ở tập test): `wheel_block`, `load_imbalance`, `weak_battery`, `bumpy_wheel`.
- Mô hình trên chip: rừng ngẫu nhiên 40 cây, điểm bất thường có điều kiện theo lệnh và địa hình dự đoán, CUSUM. Báo động chính là `alarm_cusum`.

Dữ liệu: `data/dataset.csv`, 22 565 cửa sổ 1 s từ 543 phiên, 42 đặc trưng mỗi cửa sổ. Phiên là đơn vị chia dữ liệu; `train` và `val` chỉ gồm phiên khỏe.

## Cài đặt

```bash
python -m pip install -r requirements.txt
```

Python ≥ 3.9. Cần `g++` để kiểm khớp C++/Python, PlatformIO để build firmware.

## Sử dụng

```bash
python tools/run_pipeline.py            # data/ -> out/
python tools/run_pipeline.py --quick    # bỏ các benchmark nặng
python -m pytest tests -q
```

Pipeline kiểm dataset, huấn luyện mô hình địa hình và bất thường, xuất `out/model_data.h`, kiểm khớp C++ với Python, chạy benchmark, sinh hình và bảng trong `out/`. Header chỉ được chép vào `inference/lib/model_data.h` khi kiểm khớp đạt.

## Thu dữ liệu

```bash
python tools/plan_sessions.py --days 2 --out data/plan.csv
python tools/run_protocol.py --profile terrain --terrain tile --fault none --role train --session-id S001 --manifest data/manifest.csv
python tools/analyze_log.py data/run_0001.bin --plot
python tools/check_manifest.py data/manifest.csv --strict
python tools/run_pipeline.py --manifest data/manifest.csv
```

Quy tắc:
- Một phiên chỉ thuộc một tập; lỗi chỉ có trong `test`.
- Mỗi địa hình cần ít nhất 2 ngày hoặc 2 mức pin, để mô hình không học nhầm ngày hoặc mức pin thay cho địa hình.
- Ghi nhãn trước khi chạy. Đo `battery_v_start` bằng đồng hồ. Thứ tự phiên giữa các địa hình phải xáo trộn. Nghỉ 3–5 phút giữa các phiên.
- Bỏ phiên có mất mẫu hoặc INA226 bão hòa (`ina_sat > 0`). Shunt R100 chỉ đo được ±0,82 A, nên với `wheel_block` chỉ ép bánh trong vài giây.

| Lỗi | Cách tạo |
|---|---|
| `wheel_block` | ép miếng nỉ hoặc cao su vào vành một bánh |
| `load_imbalance` | đặt tạ ~200 g lệch tâm ~5 cm |
| `weak_battery` | mắc điện trở ~0,5 Ω nối tiếp nguồn |
| `bumpy_wheel` | quấn băng keo ~1 mm quanh vành một bánh |

Ghi mức nghiêm trọng và mọi bề mặt hoặc lỗi thay thế vào cột `notes`.

## Firmware

Nạp bằng `firmware/bootloader_xmc/nap.bat [thư_mục] [env] [COM]`. Không dùng `pio run -t upload`: lệnh này ghi đè bootloader đã vá cho flash XMC 0x207018. Với module 8 MB, xóa các dòng `board_upload.*` trong `platformio.ini`.

| Env | Chức năng |
|---|---|
| `esp32s3`, `esp32s3_uart` | ghi log ra thẻ SD (Serial qua USB hoặc UART0) |
| `esp32s3_infer` | ghi log ra thẻ SD và suy luận trên chip |
| `esp32s3_flash`, `esp32s3_flash_adapt` | ghi log vào PSRAM/Flash, tải qua Wi-Fi; bản `_adapt` có thêm lớp thích nghi |
| `esp32s3_flash_infer_adapt` | Flash + suy luận + thích nghi |

## Kiểm thử trên xe (SHADOW)

Nạp env `esp32s3_flash_infer_adapt`. Kiểm tra ID mô hình in lúc khởi động khớp với `out/export_check.json`. Chạy các phiên theo `templates/plan_shadow.csv`, gồm 9 kịch bản K1–K9 từ xe khỏe, pin thấp, các loại lỗi, địa hình chưa học đến xe đã nóng máy. Sau đó tải log và chấm:

```bash
python tools/pull_logs.py --shadow --assign SH07,SH08 --clear
python tools/check_shadow.py
```

Kết quả ghi vào `out/shadow/`. Lô 2026-12-14 gồm 10 phiên: địa hình đúng 10/10, nhưng cả 7/7 phiên khỏe đều bị CUSUM báo động nhầm sau 23–50 s. CUSUM vẫn đặt lại đúng khi bắt đầu phiên mới.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `tools/` | trích đặc trưng, huấn luyện, đánh giá, xuất mô hình, thu và kiểm log |
| `inference/lib/` | engine suy luận C++ (đặc trưng, rừng ngẫu nhiên, điểm bất thường, CUSUM) |
| `inference/adapt/` | lớp thích nghi điều khiển tốc độ bánh |
| `inference/bench/` | đo thời gian suy luận trên ESP32-S3 |
| `firmware/` | firmware ghi log và suy luận (PlatformIO); nạp bằng `bootloader_xmc/nap.bat` |
| `tests/` | kiểm thử Python và kiểm khớp C++ |
| `templates/` | mẫu manifest và kế hoạch phiên kiểm thử |
| `wiring/` | sơ đồ nối dây |

## Giới hạn

- Dòng đo được là dòng nguồn của driver, không phải dòng động cơ.
- `tile` và `wood` được gộp vì nhầm lẫn nhiều.
- Bộ phát hiện bất thường coi địa hình chưa từng thấy là sự cố.
- Ngưỡng CUSUM hiện tại chưa dùng được trên xe: mức nền điểm A3 đã dịch lên so với lúc huấn luyện. Cần hiệu chỉnh lại bằng phiên khỏe mới, và tách riêng phiên dùng để hiệu chỉnh với phiên dùng để kiểm.
- Kết quả chỉ áp dụng cho một xe. Ma sát hộp số thay đổi theo nhiệt độ và có thể lớn hơn tín hiệu của lỗi nhẹ (`tools/drift_robustness.py`).
"# Terrain_fault_detection" 
