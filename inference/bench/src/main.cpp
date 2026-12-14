#include <Arduino.h>
#include "esp_timer.h"
#include "trn_engine.h"
#include "model_data.h"

extern "C" uint32_t trn_micros(void) { return (uint32_t)esp_timer_get_time(); }

static trn::Engine g_eng;

static uint32_t rng_state = 12345;
static int16_t noise(int amp) {
  rng_state = rng_state * 1664525u + 1013904223u;
  return (int16_t)((int32_t)((rng_state >> 16) % (2 * amp + 1)) - amp);
}

struct Stat {
  uint32_t n = 0, mn = 0xFFFFFFFF, mx = 0;
  uint64_t sum = 0;
  void add(uint32_t v) { n++; sum += v; if (v < mn) mn = v; if (v > mx) mx = v; }
  void print(const char *name) const {
    if (n) Serial.printf("  %-22s min %6lu  mean %6lu  max %6lu us  (n=%lu)\n", name, (unsigned long)mn, (unsigned long)(sum / n), (unsigned long)mx, (unsigned long)n);
  }
};

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n== Đo suy luận trên ESP32-S3 ==");
  Serial.printf("CPU %u MHz, sizeof(Engine) = %u byte, heap trống = %u byte, PSRAM = %u byte\n", (unsigned)getCpuFrequencyMhz(), (unsigned)sizeof(trn::Engine),
                (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getPsramSize());
  Serial.printf("mô hình: %d cây, %d nút, %d lá, %d lớp, ID %s\n", trnmodel::N_TREES, trnmodel::N_NODES, trnmodel::N_LEAVES, trnmodel::N_CLASS, trnmodel::MODEL_ID);

  g_eng.reset();
  uint32_t t = 1000000;
  int32_t enc = 0;
  trn::Result r;
  Stat sw, sf, sr, ss, st;
  uint32_t evals = 0;
  for (int k = 0; k < 40 * 200; k++) {
    for (int j = 0; j < 5; j++) {
      g_eng.pushImu(t, noise(300), noise(300), (int16_t)(8192 + noise(600)), noise(80), noise(80), noise(80));
      t += 1000;
    }
    enc += 8;
    g_eng.pushSlow(t, enc, enc, (int16_t)(2000 + noise(40)), (int16_t)(2000 + noise(40)), (uint16_t)9800, (uint16_t)9800, 160, 160, 2);
    if (g_eng.pending()) {
      const uint32_t t0 = (uint32_t)esp_timer_get_time();
      const bool ok = g_eng.evaluate(r);
      const uint32_t dt = (uint32_t)esp_timer_get_time() - t0;
      if (ok) {
        evals++;
        st.add(dt); sf.add(r.us_features); sr.add(r.us_forest); ss.add(r.us_score);
      }
    }
  }
  Serial.printf("đã đánh giá %lu cửa sổ (bị loại: %lu hỏng/%lu IMU), ngăn xếp setup còn lại tối thiểu = %u byte\n", (unsigned long)evals,
                (unsigned long)g_eng.rejected(trn::REJ_BAD_SLOW), (unsigned long)g_eng.rejected(trn::REJ_IMU_COUNT), (unsigned)uxTaskGetStackHighWaterMark(nullptr));
  st.print("tổng một cửa sổ"); sf.print("đặc trưng (FFT, SG...)"); sr.print("rừng ngẫu nhiên"); ss.print("điểm bất thường");
  Serial.printf("so với chu kỳ cửa sổ 500 ms: trung bình %.2f%% thời gian CPU của một lõi\n", st.n ? 100.0 * (double)(st.sum / st.n) / 500000.0 : 0.0);
  Serial.printf("heap trống sau = %u byte\n", (unsigned)ESP.getFreeHeap());
  Serial.println("XONG. Chép các số này vào báo cáo; nhớ ghi rõ mô hình là mô phỏng hay thật.");
}

void loop() { delay(1000); }
