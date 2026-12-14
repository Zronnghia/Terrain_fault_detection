#include <Arduino.h>
#ifdef USE_FLASH_LOGSTORE
#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include "esp_partition.h"
#else
#include <SdFat.h>
#include <SPI.h>
#endif
#include <Wire.h>

#include "esp_timer.h"
#include "soc/gpio_reg.h"
#include "soc/soc.h"
#include "records.h"
#ifdef ENABLE_ONLINE_INFERENCE
#include "trn_engine.h"
#include "model_data.h"
extern "C" uint32_t trn_micros(void) { return (uint32_t)esp_timer_get_time(); }
static trn::Engine g_eng;
#endif
#ifdef ENABLE_ADAPTATION
#include "adapt_glue.h"
#endif

constexpr int PIN_IMU_SDA = 8, PIN_IMU_SCL = 9, PIN_IMU_INT = 14;
constexpr int PIN_INA_L_SDA = 1, PIN_INA_L_SCL = 2;
constexpr int PIN_INA_R_SDA = 39, PIN_INA_R_SCL = 38;
constexpr int PIN_SD_CS = 10, PIN_SD_MOSI = 11, PIN_SD_SCK = 12, PIN_SD_MISO = 13;
constexpr int PIN_ML_A = 41, PIN_ML_B = 42;
constexpr int PIN_MR_A = 40, PIN_MR_B = 47;
constexpr int PIN_ENC_L_A = 5, PIN_ENC_L_B = 4;
constexpr int PIN_ENC_R_A = 17, PIN_ENC_R_B = 18;
constexpr int PIN_BTN = 21;
constexpr int PIN_BTN_BOOT = 0;
constexpr int PIN_LED = 48;

constexpr uint8_t MPU_ADDR = 0x68;
constexpr uint8_t INA_L = 0x40, INA_R = 0x40;
constexpr uint8_t MPU_DLPF_CFG = 1;
constexpr uint8_t MPU_ACCEL_FS = 0x08;
constexpr uint8_t MPU_GYRO_FS = 0x08;
constexpr float ACCEL_LSB_PER_G = 8192.0f;
constexpr float GYRO_LSB_PER_DPS = 65.5f;
constexpr float SHUNT_OHM = 0.1f;
constexpr uint16_t INA_SHUNT_LSB_NV = 2500;
constexpr uint16_t INA_BUS_LSB_UV = 1250;
constexpr uint16_t IMU_HZ = 1000;
constexpr uint16_t SLOW_HZ = 200;
constexpr uint16_t INA_CONFIG = 0x4127;

constexpr int PWM_FREQ = 20000, PWM_BITS = 8;
constexpr int16_t PWM_COAST = 32767;

enum Cmd : int { CMD_NONE = 0, CMD_START, CMD_STOP };
enum AutoState : uint8_t {
  AUTO_IDLE = 0,
  AUTO_COUNTDOWN,
  AUTO_WAIT_REC,
  AUTO_PRE_IDLE,
  AUTO_RUN,
  AUTO_POST_IDLE,
  AUTO_STOPPING
};

static QueueHandle_t g_q;
static TaskHandle_t g_imuTask;
static volatile uint32_t g_isr_t_us = 0;
static volatile uint32_t g_isr_seq = 0;
static volatile bool g_rec = false;
static volatile int g_cmd = CMD_NONE;
static float g_shunt_ohm = SHUNT_OHM;
static volatile uint32_t g_ina_sat = 0;
static volatile uint32_t g_q_dropped_imu = 0, g_q_dropped_slow = 0, g_imu_missed = 0, g_slow_late = 0, g_sd_max_us = 0;
static inline uint32_t qDropped() { return g_q_dropped_imu + g_q_dropped_slow; }
static volatile int16_t g_pwmL = 0, g_pwmR = 0;
static uint32_t g_motorUntil_ms = 0;
static bool g_endCoast = false;
static ImuPayload g_lastImu{};
#ifdef ENABLE_ADAPTATION
struct AdCmd {
  uint8_t kind;
  float a, b, c;
};
static trn_adapt::Adapter g_ad;
static adaptglue::OmegaEst g_om;
static QueueHandle_t g_adCmdQ = nullptr, g_adProbeQ = nullptr;
static volatile uint32_t g_adSeq = 0;
static trn_adapt::Report g_adRep = {};
static volatile uint32_t g_manualUntil_ms = 0;
static void adaptPost(uint8_t kind, float a = 0, float b = 0, float c = 0) {
  if (!g_adCmdQ) return;
  AdCmd m = {kind, a, b, c};
  xQueueSend(g_adCmdQ, &m, 0);
}
static void adaptManualOverride(uint32_t until_ms) {
  g_manualUntil_ms = until_ms;
  adaptPost(2);
}
#endif
static SlowPayload g_lastSlow{};
static volatile bool g_sdOk = false;
static volatile bool g_sdErr = false, g_autoRun = false, g_autoFinished = false, g_stopDone = true, g_autoErr = false;
static char g_curFile[24] = "";
static uint32_t g_recBadL0 = 0, g_recBadR0 = 0;
static float g_recVbusStart = 0.0f;
static AutoState g_autoState = AUTO_IDLE;
static uint32_t g_autoPhaseMs = 0;
static int g_autoIdx = 0;

struct Quad {
  int pa, pb;
  volatile int32_t count;
  volatile uint32_t bad;
  uint8_t state;
};
static Quad g_encL = {PIN_ENC_L_A, PIN_ENC_L_B, 0, 0, 0};
static Quad g_encR = {PIN_ENC_R_A, PIN_ENC_R_B, 0, 0, 0};
static DRAM_ATTR const int8_t QDEC[16] = {0, +1, -1, 2, -1, 0, 2, +1, +1, 2, 0, -1, 2, -1, +1, 0};

static void IRAM_ATTR quadIsr(void *arg) {
  Quad *q = (Quad *)arg;
  uint32_t in = REG_READ(GPIO_IN_REG);
  uint8_t cur = (uint8_t)((((in >> q->pa) & 1) << 1) | ((in >> q->pb) & 1));
  int8_t d = QDEC[(q->state << 2) | cur];
  q->state = cur;
  if (d == 2) q->bad = q->bad + 1;
  else q->count = q->count + d;
}

static SemaphoreHandle_t g_i2cMtx[3];
static inline SemaphoreHandle_t mtxOf(TwoWire &w) {
  if (&w == &Wire) return g_i2cMtx[0];
  if (&w == &Wire1) return g_i2cMtx[1];
  return g_i2cMtx[2];
}

static bool i2cRead(TwoWire &w, uint8_t addr, uint8_t reg, uint8_t *buf, size_t len) {
  xSemaphoreTake(mtxOf(w), portMAX_DELAY);
  bool ok = false;
  w.beginTransmission(addr);
  w.write(reg);
  if (w.endTransmission(false) == 0 && w.requestFrom((uint16_t)addr, (uint8_t)len, (bool)true) == len) {
    for (size_t i = 0; i < len; i++) buf[i] = w.read();
    ok = true;
  }
  xSemaphoreGive(mtxOf(w));
  return ok;
}
static bool i2cWrite8(TwoWire &w, uint8_t addr, uint8_t reg, uint8_t v) {
  xSemaphoreTake(mtxOf(w), portMAX_DELAY);
  w.beginTransmission(addr);
  w.write(reg);
  w.write(v);
  bool ok = w.endTransmission() == 0;
  xSemaphoreGive(mtxOf(w));
  return ok;
}
static bool i2cWrite16(TwoWire &w, uint8_t addr, uint8_t reg, uint16_t v) {
  xSemaphoreTake(mtxOf(w), portMAX_DELAY);
  w.beginTransmission(addr);
  w.write(reg);
  w.write((uint8_t)(v >> 8));
  w.write((uint8_t)(v & 0xFF));
  bool ok = w.endTransmission() == 0;
  xSemaphoreGive(mtxOf(w));
  return ok;
}

static inline void softDelay() { delayMicroseconds(3); }
static bool softSclHigh() {
  digitalWrite(PIN_INA_R_SCL, HIGH);
  for (int i = 0; i < 40; i++) {
    if (digitalRead(PIN_INA_R_SCL) == HIGH) return true;
    delayMicroseconds(5);
  }
  return false;
}
static bool softStart() {
  digitalWrite(PIN_INA_R_SDA, HIGH);
  if (!softSclHigh()) return false;
  softDelay();
  digitalWrite(PIN_INA_R_SDA, LOW);
  softDelay();
  digitalWrite(PIN_INA_R_SCL, LOW);
  softDelay();
  return true;
}
static void softStop() {
  digitalWrite(PIN_INA_R_SDA, LOW);
  softDelay();
  softSclHigh();
  softDelay();
  digitalWrite(PIN_INA_R_SDA, HIGH);
  softDelay();
}
static bool softWriteByte(uint8_t data) {
  for (int i = 7; i >= 0; i--) {
    digitalWrite(PIN_INA_R_SDA, (data >> i) & 1);
    softDelay();
    if (!softSclHigh()) return false;
    softDelay();
    digitalWrite(PIN_INA_R_SCL, LOW);
    softDelay();
  }
  digitalWrite(PIN_INA_R_SDA, HIGH);
  softDelay();
  if (!softSclHigh()) return false;
  softDelay();
  bool ack = (digitalRead(PIN_INA_R_SDA) == LOW);
  digitalWrite(PIN_INA_R_SCL, LOW);
  softDelay();
  return ack;
}
static bool softReadByte(uint8_t &out, bool sendAck) {
  uint8_t val = 0;
  digitalWrite(PIN_INA_R_SDA, HIGH);
  for (int i = 7; i >= 0; i--) {
    softDelay();
    if (!softSclHigh()) return false;
    if (digitalRead(PIN_INA_R_SDA)) val |= (1U << i);
    softDelay();
    digitalWrite(PIN_INA_R_SCL, LOW);
  }
  digitalWrite(PIN_INA_R_SDA, sendAck ? LOW : HIGH);
  softDelay();
  if (!softSclHigh()) return false;
  softDelay();
  digitalWrite(PIN_INA_R_SCL, LOW);
  digitalWrite(PIN_INA_R_SDA, HIGH);
  softDelay();
  out = val;
  return true;
}
static void hwI2cRecover(int sda, int scl) {
  pinMode(sda, OUTPUT_OPEN_DRAIN | PULLUP);
  pinMode(scl, OUTPUT_OPEN_DRAIN | PULLUP);
  digitalWrite(sda, HIGH);
  digitalWrite(scl, HIGH);
  delayMicroseconds(5);
  if (digitalRead(sda) == LOW) {
    for (int i = 0; i < 9; i++) {
      digitalWrite(scl, LOW);
      delayMicroseconds(5);
      digitalWrite(scl, HIGH);
      delayMicroseconds(5);
    }
  }
  digitalWrite(sda, LOW);
  delayMicroseconds(5);
  digitalWrite(scl, HIGH);
  delayMicroseconds(5);
  digitalWrite(sda, HIGH);
  delayMicroseconds(5);
}

static void softI2cInit() {
  pinMode(PIN_INA_R_SDA, OUTPUT_OPEN_DRAIN | PULLUP);
  pinMode(PIN_INA_R_SCL, OUTPUT_OPEN_DRAIN | PULLUP);
  digitalWrite(PIN_INA_R_SDA, HIGH);
  digitalWrite(PIN_INA_R_SCL, HIGH);
  softDelay();
  if (digitalRead(PIN_INA_R_SDA) == LOW) {
    for (int i = 0; i < 9; i++) {
      digitalWrite(PIN_INA_R_SCL, LOW);
      softDelay();
      digitalWrite(PIN_INA_R_SCL, HIGH);
      softDelay();
    }
  }
  softStop();
}
static bool softI2cRead(uint8_t addr, uint8_t reg, uint8_t *buf, size_t len) {
  xSemaphoreTake(g_i2cMtx[2], portMAX_DELAY);
  bool ok = softStart() && softWriteByte((uint8_t)(addr << 1)) && softWriteByte(reg) &&
            softStart() && softWriteByte((uint8_t)((addr << 1) | 1));
  for (size_t i = 0; ok && i < len; i++) {
    ok = softReadByte(buf[i], i + 1 < len);
  }
  softStop();
  xSemaphoreGive(g_i2cMtx[2]);
  return ok;
}
static bool softI2cWrite16(uint8_t addr, uint8_t reg, uint16_t v) {
  xSemaphoreTake(g_i2cMtx[2], portMAX_DELAY);
  bool ok = softStart() && softWriteByte((uint8_t)(addr << 1)) && softWriteByte(reg) &&
            softWriteByte((uint8_t)(v >> 8)) && softWriteByte((uint8_t)(v & 0xFF));
  softStop();
  xSemaphoreGive(g_i2cMtx[2]);
  return ok;
}
static void softI2cScan(const char *name, int sda, int scl) {
  xSemaphoreTake(g_i2cMtx[2], portMAX_DELAY);
  Serial.printf("[I2C %s SDA=GPIO%d SCL=GPIO%d] co phan hoi tai:", name, sda, scl);
  int n = 0;
  for (uint8_t a = 0x08; a < 0x78; a++) {
    bool ack = softStart() && softWriteByte((uint8_t)(a << 1));
    softStop();
    if (ack) {
      Serial.printf(" 0x%02X", a);
      n++;
    }
  }
  xSemaphoreGive(g_i2cMtx[2]);
  Serial.println(n ? "" : " (KHONG co thiet bi nao: kiem tra nguon, GND chung, day SDA/SCL, dien tro keo len)");
}
static inline bool inaReadReg(bool useSoft, uint8_t addr, uint8_t reg, uint8_t *buf, size_t len) {
  return useSoft ? softI2cRead(addr, reg, buf, len) : i2cRead(Wire1, addr, reg, buf, len);
}
static inline bool inaWriteReg16(bool useSoft, uint8_t addr, uint8_t reg, uint16_t v) {
  return useSoft ? softI2cWrite16(addr, reg, v) : i2cWrite16(Wire1, addr, reg, v);
}

static const int MOTOR_PINS[4] = {PIN_ML_A, PIN_ML_B, PIN_MR_A, PIN_MR_B};
static void pwmInit(int ch) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(MOTOR_PINS[ch], PWM_FREQ, PWM_BITS);
  ledcWrite(MOTOR_PINS[ch], 0);
#else
  ledcSetup(ch, PWM_FREQ, PWM_BITS);
  ledcAttachPin(MOTOR_PINS[ch], ch);
  ledcWrite(ch, 0);
#endif
}
static void pwmWrite(int ch, int duty) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(MOTOR_PINS[ch], duty);
#else
  ledcWrite(ch, duty);
#endif
}
static void setMotor(int chA, int chB, int v) {
  if (v == PWM_COAST) {
    pwmWrite(chA, 0);
    pwmWrite(chB, 0);
  } else if (v >= 0) {
    pwmWrite(chA, 255);
    pwmWrite(chB, 255 - v);
  } else {
    pwmWrite(chA, 255 + v);
    pwmWrite(chB, 255);
  }
}
static void setMotors(int l, int r) {
  if (l != PWM_COAST) l = constrain(l, -255, 255);
  if (r != PWM_COAST) r = constrain(r, -255, 255);
  g_pwmL = l;
  g_pwmR = r;
  setMotor(0, 1, l);
  setMotor(2, 3, r);
}
static void motorsEnd() {
  if (g_endCoast) setMotors(PWM_COAST, PWM_COAST);
  else setMotors(0, 0);
  g_motorUntil_ms = 0;
}

static bool mpuInit() {
  uint8_t who = 0;
  if (!i2cRead(Wire, MPU_ADDR, 0x75, &who, 1)) {
    Serial.println("[MPU] KHONG DOC DUOC (kiem tra SDA/SCL/nguon/dia chi 0x68)");
    return false;
  }
  Serial.printf("[MPU] WHO_AM_I = 0x%02X %s\n", who, who == 0x68 ? "(dung MPU6050)" : "(KHAC 0x68: co the la module nhai/MPU6500)");
  bool ok = i2cWrite8(Wire, MPU_ADDR, 0x6B, 0x80);
  delay(100);
  ok &= i2cWrite8(Wire, MPU_ADDR, 0x6B, 0x01);
  delay(10);
  ok &= i2cWrite8(Wire, MPU_ADDR, 0x1A, MPU_DLPF_CFG);
  ok &= i2cWrite8(Wire, MPU_ADDR, 0x19, 0x00);
  ok &= i2cWrite8(Wire, MPU_ADDR, 0x1B, MPU_GYRO_FS);
  ok &= i2cWrite8(Wire, MPU_ADDR, 0x1C, MPU_ACCEL_FS);
  ok &= i2cWrite8(Wire, MPU_ADDR, 0x37, 0x10);
  ok &= i2cWrite8(Wire, MPU_ADDR, 0x38, 0x01);
  uint8_t dummy[14];
  i2cRead(Wire, MPU_ADDR, 0x3B, dummy, 14);
  Serial.printf("[MPU] cau hinh %s\n", ok ? "OK" : "LOI");
  return ok;
}

static bool inaInit(bool useSoft, uint8_t addr, const char *name) {
  uint8_t b[2];
  uint16_t man = 0, die = 0, rb = 0;
  if (inaReadReg(useSoft, addr, 0xFE, b, 2)) man = (b[0] << 8) | b[1];
  if (inaReadReg(useSoft, addr, 0xFF, b, 2)) die = (b[0] << 8) | b[1];
  bool ok = (man == 0x5449) && inaWriteReg16(useSoft, addr, 0x00, INA_CONFIG);
  if (ok && inaReadReg(useSoft, addr, 0x00, b, 2)) rb = (b[0] << 8) | b[1];
  bool match = ok && rb == INA_CONFIG;
  Serial.printf("[INA226 %s @0x%02X] %s (manufacturer=0x%04X die=0x%04X config=0x%04X)\n", name, addr, match ? "OK" : "LOI", man, die, rb);
  return match;
}

static bool readIna(bool useSoft, uint8_t addr, int16_t &shunt, uint16_t &vbus) {
  uint8_t b[2];
  if (!inaReadReg(useSoft, addr, 0x01, b, 2)) return false;
  shunt = (int16_t)((b[0] << 8) | b[1]);
  if (!inaReadReg(useSoft, addr, 0x02, b, 2)) return false;
  vbus = (uint16_t)((b[0] << 8) | b[1]);
  return true;
}

static void IRAM_ATTR imuIsr() {
  g_isr_t_us = (uint32_t)esp_timer_get_time();
  g_isr_seq = g_isr_seq + 1;
  BaseType_t hp = pdFALSE;
  vTaskNotifyGiveFromISR(g_imuTask, &hp);
  if (hp) portYIELD_FROM_ISR();
}

static void imuTask(void *) {
  uint32_t lastSeq = 0;
  for (;;) {
    uint32_t n = ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(100));
    if (n == 0) continue;
    uint32_t t, seq;
    do {
      seq = g_isr_seq;
      t = g_isr_t_us;
    } while (seq != g_isr_seq);
    if (seq == lastSeq) continue;
    uint32_t missed = seq - lastSeq - 1;
    uint8_t b[14];
    if (!i2cRead(Wire, MPU_ADDR, 0x3B, b, 14)) continue;
    lastSeq = seq;
    ImuPayload p;
    p.ax = (int16_t)((b[0] << 8) | b[1]);
    p.ay = (int16_t)((b[2] << 8) | b[3]);
    p.az = (int16_t)((b[4] << 8) | b[5]);
    p.temp = (int16_t)((b[6] << 8) | b[7]);
    p.gx = (int16_t)((b[8] << 8) | b[9]);
    p.gy = (int16_t)((b[10] << 8) | b[11]);
    p.gz = (int16_t)((b[12] << 8) | b[13]);
    g_lastImu = p;
#ifdef ENABLE_ONLINE_INFERENCE
    g_eng.pushImu(t, p.ax, p.ay, p.az, p.gx, p.gy, p.gz);
#endif
    if (missed) g_imu_missed = g_imu_missed + missed;
    if (g_rec) {
      Rec r;
      memset(&r, 0, sizeof(r));
      r.type = REC_IMU;
      r.flags = missed ? 1 : 0;
      r.t_us = t;
      r.imu = p;
      if (xQueueSend(g_q, &r, 0) != pdTRUE) g_q_dropped_imu = g_q_dropped_imu + 1;
    }
  }
}

#ifdef ENABLE_ADAPTATION
static void adaptStep(uint32_t t, const SlowPayload &s, bool ok) {
  static uint32_t prev_t = 0, tick = 0, last_dec = 0;
  static uint16_t last_faults = 0;
  static bool driving = false;
  AdCmd m;
  while (g_adCmdQ && xQueueReceive(g_adCmdQ, &m, 0) == pdTRUE) {
    if (m.kind == 0) {
      g_ad.setMode((trn_adapt::Mode)(int)m.a);
      if ((int)m.a != trn_adapt::MODE_ACTIVE) g_ad.clearRef();
    } else if (m.kind == 1) {
      g_ad.setRef(m.a, m.b, m.c);
    } else if (m.kind == 2) {
      g_ad.clearRef();
    } else if (m.kind == 3) {
      trn_adapt::Mode cur = g_ad.mode();
      g_ad.reset();
      g_ad.setMode(cur);
      trn_adapt::ProbeResult drop;
      while (g_adProbeQ && xQueueReceive(g_adProbeQ, &drop, 0) == pdTRUE) {}
      last_dec = 0;
      last_faults = 0;
      tick = 0;
    }
  }
  trn_adapt::ProbeResult pr;
  while (g_adProbeQ && xQueueReceive(g_adProbeQ, &pr, 0) == pdTRUE) g_ad.onProbeResult(pr);

  float wl, wr;
  g_om.push(t, s.enc_l, s.enc_r, wl, wr);
  float dt = prev_t ? (float)(uint32_t)(t - prev_t) * 1e-6f : 0.005f;
  prev_t = t;
  if (dt < 0.002f || dt > 0.02f) dt = 0.005f;

  trn_adapt::Inputs in;
  memset(&in, 0, sizeof(in));
  in.dt = dt;
  in.omega[0] = wl;
  in.omega[1] = wr;
  in.duty_applied[0] = (s.pwm_l == PWM_COAST) ? 0.0f : s.pwm_l / 255.0f;
  in.duty_applied[1] = (s.pwm_r == PWM_COAST) ? 0.0f : s.pwm_r / 255.0f;
  const float k_i = INA_SHUNT_LSB_NV * 1e-9f / g_shunt_ohm;
  in.i_src[0] = fabsf(s.shunt_l * k_i);
  in.i_src[1] = fabsf(s.shunt_r * k_i);
  in.vbus[0] = s.vbus_l * INA_BUS_LSB_UV * 1e-6f;
  in.vbus[1] = s.vbus_r * INA_BUS_LSB_UV * 1e-6f;
  in.gz_rps = g_lastImu.gz / GYRO_LSB_PER_DPS * (3.14159265f / 180.0f);
  in.az_g = g_lastImu.az / ACCEL_LSB_PER_G;
  in.valid = ok && g_om.n >= 5 && in.vbus[0] > 5.0f && in.vbus[1] > 5.0f;

  trn_adapt::Outputs out;
  memset(&out, 0, sizeof(out));
  g_ad.step(in, out);

  const bool manual = (g_manualUntil_ms && (int32_t)(millis() - g_manualUntil_ms) < 0) || g_autoState != AUTO_IDLE;
  if (out.drive && !manual) {
    if (out.coast) {
      setMotors(PWM_COAST, PWM_COAST);
    } else {
      setMotors((int)lroundf(out.duty[0] * 255.0f), (int)lroundf(out.duty[1] * 255.0f));
    }
    driving = true;
  } else if (driving && !manual) {
    if (g_ad.mode() == trn_adapt::MODE_ACTIVE) setMotors(0, 0);
    driving = false;
  } else if (manual) {
    driving = false;
  }

  const trn_adapt::Report &rp = g_ad.report();
  g_adSeq = g_adSeq + 1;
  g_adRep = rp;
  g_adSeq = g_adSeq + 1;

  if (g_rec && rp.mode != trn_adapt::MODE_OFF && (++tick % 40 == 0 || rp.decisions != last_dec || rp.faults != last_faults)) {
    last_dec = rp.decisions;
    last_faults = rp.faults;
    Rec r;
    memset(&r, 0, sizeof(r));
    r.type = REC_ADAPT;
    r.t_us = t;
    r.ad.mode = rp.mode;
    r.ad.state = rp.state;
    r.ad.terrain = rp.terrain;
    r.ad.conf_pct = rp.conf_pct;
    r.ad.faults = rp.faults;
    r.ad.g_l_milli = (int16_t)lroundf(rp.g[0] * 1000.0f);
    r.ad.g_r_milli = (int16_t)lroundf(rp.g[1] * 1000.0f);
    r.ad.rint_mohm = (int16_t)constrain(lroundf(rp.rint * 1000.0f), -32768L, 32767L);
    r.ad.voc_cv = (int16_t)constrain(lroundf(rp.voc * 100.0f), -32768L, 32767L);
    r.ad.trim_milli = (int16_t)constrain(lroundf(rp.yaw_trim * 1000.0f), -32768L, 32767L);
    r.ad.cap_cent = (int16_t)constrain(lroundf(rp.speed_cap * 100.0f), -32768L, 32767L);
    r.ad.duty_l_milli = (int16_t)lroundf(in.duty_applied[0] * 1000.0f);
    r.ad.duty_r_milli = (int16_t)lroundf(in.duty_applied[1] * 1000.0f);
    r.ad.decisions = (uint16_t)rp.decisions;
    if (xQueueSend(g_q, &r, 0) != pdTRUE) g_q_dropped_slow = g_q_dropped_slow + 1;
  }
}
#endif

static void slowTask(void *) {
  const TickType_t period = pdMS_TO_TICKS(1000 / SLOW_HZ);
  const uint32_t period_us = (1000000UL / SLOW_HZ);
  TickType_t last = xTaskGetTickCount();
  uint32_t prev = 0;
  for (;;) {
    vTaskDelayUntil(&last, period);
    uint32_t t = (uint32_t)esp_timer_get_time();
    SlowPayload s;
    memset(&s, 0, sizeof(s));
    s.pwm_l = g_pwmL;
    s.pwm_r = g_pwmR;
    s.enc_l = g_encL.count;
    s.enc_r = g_encR.count;
    bool ok = readIna(false, INA_L, s.shunt_l, s.vbus_l);
    ok &= readIna(true, INA_R, s.shunt_r, s.vbus_r);
    if (abs((int)s.shunt_l) >= 32700 || abs((int)s.shunt_r) >= 32700) g_ina_sat = g_ina_sat + 1;
    g_lastSlow = s;
#ifdef ENABLE_ADAPTATION
    adaptStep(t, s, ok);
#endif
#ifdef ENABLE_ONLINE_INFERENCE
    g_eng.pushSlow(t, s.enc_l, s.enc_r, s.shunt_l, s.shunt_r, s.vbus_l, s.vbus_r, s.pwm_l, s.pwm_r, ok ? 0 : 1);
#endif
    if (prev && (t - prev) > period_us + period_us / 2) g_slow_late = g_slow_late + 1;
    prev = t;
    if (g_rec) {
      Rec r;
      memset(&r, 0, sizeof(r));
      r.type = REC_SLOW;
      r.flags = (ok ? 0 : 1) | 2;
      r.t_us = t;
      r.slow = s;
      if (xQueueSend(g_q, &r, 0) != pdTRUE) g_q_dropped_slow = g_q_dropped_slow + 1;
    }
  }
}

#ifdef ENABLE_ONLINE_INFERENCE
static void inferTask(void *) {
  trn::Result r;
  for (;;) {
    if (g_eng.pending() && g_eng.evaluate(r)) {
#ifdef ENABLE_ADAPTATION
      if (g_adProbeQ) {
        trn_adapt::ProbeResult pr;
        pr.terrain = r.terrain;
        pr.conf = r.prob[r.terrain];
        pr.anomaly = r.alarm_cusum;
        pr.z_tilt = r.z_tilt;
        pr.z_rot_l = r.z_rot_l;
        pr.z_rot_r = r.z_rot_r;
        xQueueSend(g_adProbeQ, &pr, 0);
      }
#endif
      Serial.printf("[INF] %s dia hinh=%s (p=%.2f) | CUSUM=%.1f/%.1f | A3=%.2f/%.2f A0=%.2f A4=%.2f%s%s | %lu us\n",
                    r.alarm_cusum ? "BAO-DONG" : (r.warn_cusum ? "canh-bao" : "binh-thuong"), trn::Engine::terrainName(r.terrain), r.prob[r.terrain],
                    r.cusum, (float)trnmodel::CUSUM_H, r.score_a3, (float)trnmodel::THR_A3, r.score_a0, r.score_a4,
                    r.alarm_a3 ? " (A3-P2)" : "", r.alarm_a4 ? " (A4-P2)" : "", (unsigned long)(r.us_features + r.us_forest + r.us_score));
    }
    vTaskDelay(pdMS_TO_TICKS(20));
  }
}
#endif

#ifdef USE_FLASH_LOGSTORE
constexpr int FLASH_SLOTS = 6;
constexpr uint32_t SLOT_STRIDE = 0x240000;
constexpr uint32_t SLOT_META_BYTES = 4096;
constexpr uint32_t MAX_LOG_BYTES = SLOT_STRIDE - SLOT_META_BYTES;
static const char *WIFI_SSID = "ROBOT-LOG";
static const char *WIFI_PASS = "12345678";
static const char *STA_SSID = "lol";
static const char *STA_PASS = "88888888";
static bool g_staLogged = false;

struct __attribute__((packed)) SlotMeta {
  char magic[4];
  uint32_t size_bytes;
  uint32_t crc32;
  uint32_t dur_ms;
  uint32_t q_dropped;
  uint32_t imu_missed;
  uint32_t slow_late;
  uint32_t ina_sat;
  uint32_t bad_l;
  uint32_t bad_r;
  float vbus_start_v;
  uint8_t is_auto;
  uint8_t ok_flag;
  uint16_t reserved;
};

static const esp_partition_t *g_part = nullptr;
static uint8_t *g_psramBuf = nullptr;
static size_t g_psramLen = 0;
static WebServer g_http(80);
static bool g_wifiOn = false;
static uint32_t g_recStartMs = 0;

static uint32_t crc32Calc(const uint8_t *buf, size_t len) {
  uint32_t crc = 0xFFFFFFFFUL;
  for (size_t i = 0; i < len; i++) {
    crc ^= buf[i];
    for (int k = 0; k < 8; k++) {
      crc = (crc & 1U) ? ((crc >> 1) ^ 0xEDB88320UL) : (crc >> 1);
    }
    if ((i & 0xFFFFU) == 0xFFFFU) vTaskDelay(1);
  }
  return crc ^ 0xFFFFFFFFUL;
}

static bool flashReadMeta(int slot, SlotMeta &m) {
  if (!g_part || slot < 0 || slot >= FLASH_SLOTS) return false;
  if (esp_partition_read(g_part, (size_t)slot * SLOT_STRIDE, &m, sizeof(m)) != ESP_OK) return false;
  return memcmp(m.magic, "LOG1", 4) == 0 && m.size_bytes >= sizeof(FileHeader) && m.size_bytes <= MAX_LOG_BYTES;
}

static int flashFreeSlots() {
  int freeCnt = 0;
  SlotMeta m;
  for (int i = 0; i < FLASH_SLOTS; i++) {
    if (!flashReadMeta(i, m)) freeCnt++;
  }
  return freeCnt;
}

static int flashFirstFreeSlot() {
  SlotMeta m;
  for (int i = 0; i < FLASH_SLOTS; i++) {
    if (!flashReadMeta(i, m)) return i;
  }
  return -1;
}

static bool flashClearSlot(int slot) {
  if (!g_part || slot < 0 || slot >= FLASH_SLOTS) return false;
  return esp_partition_erase_range(g_part, (size_t)slot * SLOT_STRIDE, SLOT_META_BYTES) == ESP_OK;
}

static void flashClearAll() {
  for (int i = 0; i < FLASH_SLOTS; i++) flashClearSlot(i);
  g_autoErr = false;
  Serial.printf("[FLASH] da xoa trong %d/%d slot.\n", flashFreeSlots(), FLASH_SLOTS);
}

static void flashPrintSlots() {
  Serial.printf("[FLASH] trong %d/%d slot:\n", flashFreeSlots(), FLASH_SLOTS);
  SlotMeta m;
  for (int i = 0; i < FLASH_SLOTS; i++) {
    if (flashReadMeta(i, m)) {
      Serial.printf("  slot %d: size=%lu B crc=0x%08lX dur=%lu ms Vbus=%.2f V q_drop=%lu imu_miss=%lu slow_late=%lu ina_sat=%lu bad=%lu/%lu auto=%u ok=%u\n",
                    i, (unsigned long)m.size_bytes, (unsigned long)m.crc32, (unsigned long)m.dur_ms, m.vbus_start_v,
                    (unsigned long)m.q_dropped, (unsigned long)m.imu_missed, (unsigned long)m.slow_late,
                    (unsigned long)m.ina_sat, (unsigned long)m.bad_l, (unsigned long)m.bad_r,
                    (unsigned)m.is_auto, (unsigned)m.ok_flag);
    } else {
      Serial.printf("  slot %d: TRONG\n", i);
    }
  }
}

static bool flashStorageInit() {
  if (psramFound()) {
    g_psramBuf = (uint8_t *)ps_malloc(MAX_LOG_BYTES);
  }
  Serial.printf("[MEM] PSRAM %s (total=%lu B, free=%lu B, buf=%lu B)\n",
                (psramFound() && g_psramBuf) ? "OK" : "LOI",
                (unsigned long)ESP.getPsramSize(), (unsigned long)ESP.getFreePsram(),
                g_psramBuf ? (unsigned long)MAX_LOG_BYTES : 0UL);
  g_part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x82, "logstore");
  if (g_part) {
    Serial.printf("[FLASH] logstore OK (addr=0x%06lX size=%lu B, free %d/%d)\n",
                  (unsigned long)g_part->address, (unsigned long)g_part->size, flashFreeSlots(), FLASH_SLOTS);
  } else {
    Serial.println("[FLASH] LOI: khong thay phan vung logstore (kiem tra partitions_16mb_logs.csv)");
  }
  return g_psramBuf != nullptr && g_part != nullptr;
}

static void wifiStop() {
  if (!g_wifiOn) return;
  g_http.stop();
  MDNS.end();
  WiFi.softAPdisconnect(true);
  WiFi.disconnect(true);
  WiFi.mode(WIFI_OFF);
  g_wifiOn = false;
  g_staLogged = false;
  Serial.println("[WIFI] da tat AP/STA truoc khi ghi.");
}

static void wifiStart() {
  if (g_wifiOn) return;
  WiFi.mode(WIFI_AP_STA);
  WiFi.softAP(WIFI_SSID, WIFI_PASS);
  WiFi.setAutoReconnect(true);
  WiFi.begin(STA_SSID, STA_PASS);
  g_http.begin();
  g_wifiOn = true;
  g_staLogged = false;
  Serial.printf("[WIFI] AP %s (IP %s) + dang noi STA '%s'...\n",
                WIFI_SSID, WiFi.softAPIP().toString().c_str(), STA_SSID);
}

static void setupHttpRoutes() {
  g_http.on("/status", HTTP_GET, []() {
    String js = "{";
    js += "\"free_slots\":" + String(flashFreeSlots()) + ",";
    js += "\"total_slots\":" + String(FLASH_SLOTS) + ",";
    js += "\"psram_ok\":" + String(g_psramBuf ? "true" : "false") + ",";
    js += "\"sd_ok\":" + String(g_sdOk ? "true" : "false") + ",";
    js += "\"rec\":" + String(g_rec ? "true" : "false") + ",";
    js += "\"vbus_l\":" + String(g_lastSlow.vbus_l * INA_BUS_LSB_UV * 1e-6f, 3) + ",";
    js += "\"vbus_r\":" + String(g_lastSlow.vbus_r * INA_BUS_LSB_UV * 1e-6f, 3) + ",";
    js += "\"slots\":[";
    bool first = true;
    SlotMeta m;
    for (int i = 0; i < FLASH_SLOTS; i++) {
      if (!flashReadMeta(i, m)) continue;
      if (!first) js += ",";
      first = false;
      char hexCrc[12];
      snprintf(hexCrc, sizeof(hexCrc), "%08lx", (unsigned long)m.crc32);
      js += "{\"slot\":" + String(i) +
            ",\"size\":" + String(m.size_bytes) +
            ",\"crc32\":" + String(m.crc32) +
            ",\"crc32_hex\":\"" + String(hexCrc) + "\"" +
            ",\"dur_ms\":" + String(m.dur_ms) +
            ",\"vbus_start_v\":" + String(m.vbus_start_v, 2) +
            ",\"q_dropped\":" + String(m.q_dropped) +
            ",\"imu_missed\":" + String(m.imu_missed) +
            ",\"slow_late\":" + String(m.slow_late) +
            ",\"ina_sat\":" + String(m.ina_sat) +
            ",\"bad_l\":" + String(m.bad_l) +
            ",\"bad_r\":" + String(m.bad_r) +
            ",\"auto\":" + String(m.is_auto) +
            ",\"ok\":" + String(m.ok_flag) + "}";
    }
    js += "]}";
    g_http.send(200, "application/json", js);
  });

  g_http.on("/slot", HTTP_GET, []() {
    if (g_rec || g_autoState != AUTO_IDLE) {
      g_http.send(409, "text/plain", "busy");
      return;
    }
    if (!g_http.hasArg("i")) {
      g_http.send(400, "text/plain", "missing i");
      return;
    }
    int slot = g_http.arg("i").toInt();
    SlotMeta m;
    if (!flashReadMeta(slot, m)) {
      g_http.send(404, "text/plain", "empty");
      return;
    }
    WiFiClient client = g_http.client();
    client.printf("HTTP/1.1 200 OK\r\n"
                  "Content-Type: application/octet-stream\r\n"
                  "Content-Disposition: attachment; filename=\"slot_%d.bin\"\r\n"
                  "Content-Length: %lu\r\n"
                  "X-Slot-CRC32: %08lx\r\n"
                  "Connection: close\r\n\r\n",
                  slot, (unsigned long)m.size_bytes, (unsigned long)m.crc32);
    uint8_t chunk[4096];
    uint32_t sent = 0;
    while (sent < m.size_bytes && client.connected()) {
      size_t n = m.size_bytes - sent;
      if (n > sizeof(chunk)) n = sizeof(chunk);
      if (esp_partition_read(g_part, (size_t)slot * SLOT_STRIDE + SLOT_META_BYTES + sent, chunk, n) != ESP_OK) break;
      size_t off = 0;
      int stalls = 0;
      while (off < n && client.connected()) {
        size_t wr = client.write(chunk + off, n - off);
        if (wr == 0) {
          if (++stalls > 500) break;
          delay(2);
          continue;
        }
        stalls = 0;
        off += wr;
      }
      if (off != n) break;
      sent += (uint32_t)off;
      delay(1);
    }
    client.flush();
    client.stop();
  });

  g_http.on("/clear", HTTP_GET, []() {
    if (g_rec || g_autoState != AUTO_IDLE) {
      g_http.send(409, "text/plain", "busy");
      return;
    }
    if (g_http.arg("confirm") != "1") {
      g_http.send(400, "text/plain", "need confirm=1");
      return;
    }
    flashClearAll();
    g_http.send(200, "application/json", "{\"cleared\":\"all\"}");
  });

  g_http.on("/clear_slot", HTTP_GET, []() {
    if (g_rec || g_autoState != AUTO_IDLE) {
      g_http.send(409, "text/plain", "busy");
      return;
    }
    if (!g_http.hasArg("i")) {
      g_http.send(400, "text/plain", "missing i");
      return;
    }
    int slot = g_http.arg("i").toInt();
    if (!flashClearSlot(slot)) {
      g_http.send(400, "text/plain", "bad slot");
      return;
    }
    g_autoErr = false;
    g_http.send(200, "application/json", "{\"cleared\":" + String(slot) + "}");
  });
}

static void appendRec(const Rec &r) {
  if (!g_psramBuf || !g_rec) return;
  if (g_psramLen + sizeof(Rec) > MAX_LOG_BYTES) {
    Serial.println("[REC] LOI: day bo dem PSRAM");
    g_sdErr = true;
    g_rec = false;
    return;
  }
  memcpy(g_psramBuf + g_psramLen, &r, sizeof(Rec));
  g_psramLen += sizeof(Rec);
}

static void appendStatus() {
  Rec r;
  memset(&r, 0, sizeof(r));
  r.type = REC_STATUS;
  r.t_us = (uint32_t)esp_timer_get_time();
  r.st.q_dropped = qDropped();
  r.st.imu_missed = g_imu_missed;
  r.st.sd_write_max_us = g_sd_max_us;
  r.st.slow_late = g_slow_late;
  appendRec(r);
}

static void startFile() {
  if (!g_sdOk || !g_psramBuf || !g_part) {
    Serial.println("[REC] bo nho PSRAM/Flash chua san sang");
    g_curFile[0] = '\0';
    g_stopDone = true;
    return;
  }
  int slot = flashFirstFreeSlot();
  if (slot < 0) {
    Serial.println("[REC] BO NHO DAY (6/6 slot): tai ve va xoa truoc");
    g_curFile[0] = '\0';
    g_stopDone = true;
    return;
  }
  snprintf(g_curFile, sizeof(g_curFile), "slot_%d.bin", slot);
  g_sdErr = false;
  g_stopDone = false;
  g_recBadL0 = g_encL.bad;
  g_recBadR0 = g_encR.bad;
  g_recVbusStart = 0.5f * (g_lastSlow.vbus_l + g_lastSlow.vbus_r) * INA_BUS_LSB_UV * 1e-6f;
  FileHeader h;
  memset(&h, 0, sizeof(h));
  memcpy(h.magic, "TRN1", 4);
  h.version = LOG_VERSION;
  h.rec_size = sizeof(Rec);
  h.accel_lsb_per_g = ACCEL_LSB_PER_G;
  h.gyro_lsb_per_dps = GYRO_LSB_PER_DPS;
  h.shunt_ohm = g_shunt_ohm;
  h.t0_us = (uint32_t)esp_timer_get_time();
  h.imu_hz = IMU_HZ;
  h.slow_hz = SLOW_HZ;
  h.ina_shunt_lsb_nv = INA_SHUNT_LSB_NV;
  h.ina_bus_lsb_uv = INA_BUS_LSB_UV;
  memcpy(g_psramBuf, &h, sizeof(h));
  g_psramLen = sizeof(h);
  g_q_dropped_imu = 0;
  g_q_dropped_slow = 0;
  g_imu_missed = 0;
  g_ina_sat = 0;
  g_slow_late = 0;
  g_sd_max_us = 0;
  xQueueReset(g_q);
  g_recStartMs = millis();
  g_rec = true;
  Serial.printf("[REC] bat dau ghi %s (PSRAM)\n", g_curFile);
}

static void stopFile() {
  g_rec = false;
  vTaskDelay(pdMS_TO_TICKS(20));
  Rec r;
  while (xQueueReceive(g_q, &r, 0) == pdTRUE) {
    if (g_psramLen + sizeof(Rec) <= MAX_LOG_BYTES) {
      memcpy(g_psramBuf + g_psramLen, &r, sizeof(Rec));
      g_psramLen += sizeof(Rec);
    }
  }
  Rec st{};
  st.type = REC_STATUS;
  st.t_us = (uint32_t)esp_timer_get_time();
  st.st.q_dropped = qDropped();
  st.st.imu_missed = g_imu_missed;
  st.st.sd_write_max_us = g_sd_max_us;
  st.st.slow_late = g_slow_late;
  if (g_psramLen + sizeof(Rec) <= MAX_LOG_BYTES) {
    memcpy(g_psramBuf + g_psramLen, &st, sizeof(Rec));
    g_psramLen += sizeof(Rec);
  }

  uint32_t recQDrop = qDropped();
  uint32_t recImuMissed = g_imu_missed;
  uint32_t recSlowLate = g_slow_late;
  uint32_t recInaSat = g_ina_sat;
  uint32_t durMs = millis() - g_recStartMs;
  uint32_t dBadL = g_encL.bad - g_recBadL0;
  uint32_t dBadR = g_encR.bad - g_recBadR0;
  int okFlag = (g_autoRun ? (g_autoFinished && recQDrop == 0 && !g_sdErr) : (recQDrop == 0 && !g_sdErr)) ? 1 : 0;

  int slot = flashFirstFreeSlot();
  uint32_t crc = 0;
  bool verifyOk = false;
  if (g_part && g_psramBuf && slot >= 0 && g_psramLen >= sizeof(FileHeader) && g_psramLen <= MAX_LOG_BYTES) {
    uint32_t t0 = (uint32_t)esp_timer_get_time();
    crc = crc32Calc(g_psramBuf, g_psramLen);
    size_t baseOff = (size_t)slot * SLOT_STRIDE;
    size_t eraseLen = ((SLOT_META_BYTES + g_psramLen + 4095U) / 4096U) * 4096U;
    bool ioOk = true;
    for (size_t off = 0; off < eraseLen; off += 65536U) {
      size_t elen = eraseLen - off;
      if (elen > 65536U) elen = 65536U;
      if (esp_partition_erase_range(g_part, baseOff + off, elen) != ESP_OK) {
        ioOk = false;
        break;
      }
      vTaskDelay(pdMS_TO_TICKS(5));
    }
    for (size_t off = 0; ioOk && off < g_psramLen; off += 4096U) {
      size_t wlen = g_psramLen - off;
      if (wlen > 4096U) wlen = 4096U;
      if (esp_partition_write(g_part, baseOff + SLOT_META_BYTES + off, g_psramBuf + off, wlen) != ESP_OK) {
        ioOk = false;
        break;
      }
      if ((off & 0xFFFFU) == 0xF000U) vTaskDelay(1);
    }
    if (ioOk) {
      uint8_t first32[32]{}, last32[32]{};
      bool rb1 = esp_partition_read(g_part, baseOff + SLOT_META_BYTES, first32, 32) == ESP_OK;
      bool rb2 = esp_partition_read(g_part, baseOff + SLOT_META_BYTES + g_psramLen - 32, last32, 32) == ESP_OK;
      if (rb1 && rb2 && memcmp(first32, "TRN1", 4) == 0 &&
          memcmp(first32, g_psramBuf, 32) == 0 &&
          memcmp(last32, g_psramBuf + g_psramLen - 32, 32) == 0) {
        SlotMeta m{};
        memcpy(m.magic, "LOG1", 4);
        m.size_bytes = (uint32_t)g_psramLen;
        m.crc32 = crc;
        m.dur_ms = durMs;
        m.q_dropped = recQDrop;
        m.imu_missed = recImuMissed;
        m.slow_late = recSlowLate;
        m.ina_sat = recInaSat;
        m.bad_l = dBadL;
        m.bad_r = dBadR;
        m.vbus_start_v = g_recVbusStart;
        m.is_auto = g_autoRun ? 1 : 0;
        m.ok_flag = (uint8_t)okFlag;
        char rbMagic[4]{};
        if (esp_partition_write(g_part, baseOff, &m, sizeof(m)) == ESP_OK &&
            esp_partition_read(g_part, baseOff, rbMagic, 4) == ESP_OK &&
            memcmp(rbMagic, "LOG1", 4) == 0) {
          verifyOk = true;
        }
      }
    }
    uint32_t dt = (uint32_t)esp_timer_get_time() - t0;
    if (dt > g_sd_max_us) g_sd_max_us = dt;
  }
  if (!verifyOk) {
    g_sdErr = true;
    g_autoErr = true;
  }
  Serial.printf("[REC] dung. q_dropped=%lu imu_missed=%lu slow_late=%lu sd_write_max=%lu us ina_sat=%lu\n",
                (unsigned long)recQDrop, (unsigned long)recImuMissed, (unsigned long)recSlowLate,
                (unsigned long)g_sd_max_us, (unsigned long)recInaSat);
  Serial.printf("[FLASH] luu slot=%d size=%lu B crc=0x%08lX verify=%s free=%d/%d\n",
                slot, (unsigned long)g_psramLen, (unsigned long)crc, verifyOk ? "OK" : "LOI", flashFreeSlots(), FLASH_SLOTS);
  if (recInaSat > 0)
    Serial.printf("[REC] CANH BAO: INA226 cham toan thang %lu mau (+-%.0f mA voi shunt %.4f ohm): dong that lon hon so do. Kiem tra ky hieu shunt (lenh u) hoac giam PWM.\n",
                  (unsigned long)recInaSat, 81.92f / g_shunt_ohm, g_shunt_ohm);
  g_curFile[0] = '\0';
  g_autoRun = false;
  g_stopDone = true;
}
#else
static SdFs g_sd;
static FsFile g_file;
static void sdResetPins() {
  pinMode(PIN_SD_CS, INPUT);
  pinMode(PIN_SD_MOSI, INPUT);
  pinMode(PIN_SD_SCK, INPUT);
  pinMode(PIN_SD_MISO, INPUT);
}
static uint8_t sdPrimeCard() {
  SPI.beginTransaction(SPISettings(400000, MSBFIRST, SPI_MODE0));
  auto sendCmd = [](const uint8_t cmd[6]) -> uint8_t {
    digitalWrite(PIN_SD_CS, HIGH);
    for (int k = 0; k < 20; k++) SPI.transfer(0xFF);
    digitalWrite(PIN_SD_CS, LOW);
    delayMicroseconds(50);
    for (int k = 0; k < 6; k++) SPI.transfer(cmd[k]);
    uint8_t resp = 0xFF;
    for (int k = 0; k < 16; k++) {
      resp = SPI.transfer(0xFF);
      if (!(resp & 0x80)) break;
    }
    digitalWrite(PIN_SD_CS, HIGH);
    SPI.transfer(0xFF);
    return resp;
  };

  const uint8_t cmd0[6] = {0x40, 0x00, 0x00, 0x00, 0x00, 0x95};
  uint8_t r1 = sendCmd(cmd0);
  if (r1 != 0x01) {
    digitalWrite(PIN_SD_CS, LOW);
    SPI.transfer(0xFD);
    for (int k = 0; k < 512; k++) {
      if (SPI.transfer(0xFF) == 0xFF) break;
    }
    const uint8_t cmd12[6] = {0x4C, 0x00, 0x00, 0x00, 0x00, 0x61};
    for (int k = 0; k < 6; k++) SPI.transfer(cmd12[k]);
    for (int k = 0; k < 64; k++) {
      if (SPI.transfer(0xFF) == 0xFF) break;
    }
    digitalWrite(PIN_SD_CS, HIGH);
    r1 = sendCmd(cmd0);
  }
  SPI.endTransaction();
  return r1;
}
static bool sdInitWithFallback() {
  const uint32_t freqs[] = {2000000, 1000000, 400000};
  bool dumpedSec0 = false;
  for (size_t i = 0; i < sizeof(freqs) / sizeof(freqs[0]); i++) {
    sdResetPins();
    pinMode(PIN_SD_CS, OUTPUT);
    digitalWrite(PIN_SD_CS, HIGH);
    SPI.begin(PIN_SD_SCK, PIN_SD_MISO, PIN_SD_MOSI, PIN_SD_CS);
    uint8_t r1 = sdPrimeCard();
    if (r1 != 0x01) {
      delay(20);
      r1 = sdPrimeCard();
    }
    SdSpiConfig cfg(PIN_SD_CS, SHARED_SPI | USER_SPI_BEGIN, SD_SCK_HZ(freqs[i]), &SPI);
    bool cardOk = g_sd.cardBegin(cfg);
    uint32_t sc = (cardOk && g_sd.card()) ? g_sd.card()->sectorCount() : 0;
    bool volOk = cardOk ? g_sd.volumeBegin() : false;
    if (cardOk && volOk) {
      uint32_t mb = (uint32_t)(((uint64_t)sc * 512ULL) / (1024ULL * 1024ULL));
      Serial.printf("[SD] SdFat OK @ %lu Hz (FAT%u, %lu MB)\n", (unsigned long)freqs[i], (unsigned)g_sd.fatType(), (unsigned long)mb);
      return true;
    }
    Serial.printf("[SD] thu %lu Hz loi (prime_r1=0x%02X cardOk=%d sc=%lu err=0x%02X data=0x%02X)\n",
                  (unsigned long)freqs[i], r1, (int)cardOk, (unsigned long)sc, g_sd.sdErrorCode(), g_sd.sdErrorData());
    if (cardOk && !volOk && !dumpedSec0 && g_sd.card()) {
      dumpedSec0 = true;
      uint8_t sec[512];
      if (g_sd.card()->readSector(0, sec)) {
        Serial.printf("[SD] sec0[0..7]=%02X %02X %02X %02X %02X %02X %02X %02X | sig=%02X %02X | part0:",
                      sec[0], sec[1], sec[2], sec[3], sec[4], sec[5], sec[6], sec[7], sec[510], sec[511]);
        for (int k = 446; k < 462; k++) Serial.printf(" %02X", sec[k]);
        Serial.println();
      } else {
        Serial.printf("[SD] readSector(0) FAIL err=0x%02X data=0x%02X\n", g_sd.card()->errorCode(), g_sd.card()->errorData());
      }
    }
    g_sd.end();
    SPI.end();
    sdResetPins();
    delay(50);
  }
  return false;
}
static uint8_t g_buf[8192];
static size_t g_n = 0;
static uint32_t g_recStartMs = 0;

static void flushBuf() {
  if (!g_file || g_n == 0) return;
  uint32_t t0 = (uint32_t)esp_timer_get_time();
  size_t wr = g_file.write(g_buf, g_n);
  uint32_t dt = (uint32_t)esp_timer_get_time() - t0;
  if (dt > g_sd_max_us) g_sd_max_us = dt;
  if (wr != g_n) {
    Serial.printf("[REC] LOI GHI SD @%lu ms (wr=%u/%u err=0x%02X data=0x%02X)\n",
                  (unsigned long)(millis() - g_recStartMs), (unsigned)wr, (unsigned)g_n, g_sd.sdErrorCode(), g_sd.sdErrorData());
    g_sdErr = true;
    g_sdOk = false;
    g_file.close();
    g_rec = false;
    g_n = 0;
    g_curFile[0] = '\0';
    g_autoRun = false;
    g_stopDone = true;
    vTaskDelay(1);
    return;
  }
  g_n = 0;
  vTaskDelay(1);
}
static void appendRec(const Rec &r) {
  memcpy(g_buf + g_n, &r, sizeof(Rec));
  g_n += sizeof(Rec);
  if (g_n + sizeof(Rec) > sizeof(g_buf)) flushBuf();
}
static void appendStatus() {
  Rec r;
  memset(&r, 0, sizeof(r));
  r.type = REC_STATUS;
  r.t_us = (uint32_t)esp_timer_get_time();
  r.st.q_dropped = qDropped();
  r.st.imu_missed = g_imu_missed;
  r.st.sd_write_max_us = g_sd_max_us;
  r.st.slow_late = g_slow_late;
  appendRec(r);
}

static void startFile() {
  if (!g_sdOk) {
    Serial.println("[REC] khong co the SD");
    g_curFile[0] = '\0';
    g_stopDone = true;
    return;
  }
  char name[24];
  int i = 1;
  for (; i < 10000; i++) {
    snprintf(name, sizeof(name), "/run_%04d.bin", i);
    if (!g_sd.exists(name)) break;
  }
  g_file = g_sd.open(name, O_WRONLY | O_CREAT | O_TRUNC);
  if (!g_file) {
    Serial.println("[REC] khong mo duoc file");
    g_curFile[0] = '\0';
    g_stopDone = true;
    return;
  }
  const char *base = (name[0] == '/') ? (name + 1) : name;
  strncpy(g_curFile, base, sizeof(g_curFile) - 1);
  g_curFile[sizeof(g_curFile) - 1] = '\0';
  g_sdErr = false;
  g_stopDone = false;
  g_recBadL0 = g_encL.bad;
  g_recBadR0 = g_encR.bad;
  g_recVbusStart = 0.5f * (g_lastSlow.vbus_l + g_lastSlow.vbus_r) * INA_BUS_LSB_UV * 1e-6f;
  FileHeader h;
  memset(&h, 0, sizeof(h));
  memcpy(h.magic, "TRN1", 4);
  h.version = LOG_VERSION;
  h.rec_size = sizeof(Rec);
  h.accel_lsb_per_g = ACCEL_LSB_PER_G;
  h.gyro_lsb_per_dps = GYRO_LSB_PER_DPS;
  h.shunt_ohm = g_shunt_ohm;
  h.t0_us = (uint32_t)esp_timer_get_time();
  h.imu_hz = IMU_HZ;
  h.slow_hz = SLOW_HZ;
  h.ina_shunt_lsb_nv = INA_SHUNT_LSB_NV;
  h.ina_bus_lsb_uv = INA_BUS_LSB_UV;
  memcpy(g_buf, &h, sizeof(h));
  g_n = sizeof(h);
  g_q_dropped_imu = 0;
  g_q_dropped_slow = 0;
  g_imu_missed = 0;
  g_ina_sat = 0;
  g_slow_late = 0;
  g_sd_max_us = 0;
  xQueueReset(g_q);
  g_recStartMs = millis();
  g_rec = true;
  Serial.printf("[REC] bat dau ghi %s\n", name);
}

static void stopFile() {
  g_rec = false;
  vTaskDelay(pdMS_TO_TICKS(20));
  Rec r;
  while (xQueueReceive(g_q, &r, 0) == pdTRUE) appendRec(r);
  appendStatus();
  flushBuf();
  if (g_file) {
    g_file.flush();
    g_file.close();
  }
  uint32_t durMs = millis() - g_recStartMs;
  uint32_t dBadL = g_encL.bad - g_recBadL0;
  uint32_t dBadR = g_encR.bad - g_recBadR0;
  Serial.printf("[REC] dung. q_dropped=%lu imu_missed=%lu slow_late=%lu sd_write_max=%lu us ina_sat=%lu\n",
                (unsigned long)qDropped(), (unsigned long)g_imu_missed, (unsigned long)g_slow_late,
                (unsigned long)g_sd_max_us, (unsigned long)g_ina_sat);
  if (g_ina_sat > 0)
    Serial.printf("[REC] CANH BAO: INA226 cham toan thang %lu mau (+-%.0f mA voi shunt %.4f ohm): dong that lon hon so do. Kiem tra ky hieu shunt (lenh u) hoac giam PWM.\n",
                  (unsigned long)g_ina_sat, 81.92f / g_shunt_ohm, g_shunt_ohm);
  if (!g_sdErr && g_sdOk && g_curFile[0]) {
    FsFile logf = g_sd.open("/run_log.txt", O_WRONLY | O_CREAT | O_APPEND);
    if (logf) {
      if (logf.fileSize() == 0) {
        static const char HDR[] = "file,auto,ok,dur_ms,vbus_start_v,q_dropped,imu_missed,slow_late,sd_max_us,ina_sat,bad_l,bad_r\n";
        logf.write((const uint8_t *)HDR, sizeof(HDR) - 1);
      }
      int okFlag = (g_autoRun ? (g_autoFinished && qDropped() == 0) : (qDropped() == 0)) ? 1 : 0;
      char row[160];
      int n = snprintf(row, sizeof(row), "%s,%d,%d,%lu,%.2f,%lu,%lu,%lu,%lu,%lu,%lu,%lu\n",
                       g_curFile, g_autoRun ? 1 : 0, okFlag, (unsigned long)durMs, g_recVbusStart,
                       (unsigned long)qDropped(), (unsigned long)g_imu_missed, (unsigned long)g_slow_late,
                       (unsigned long)g_sd_max_us, (unsigned long)g_ina_sat,
                       (unsigned long)dBadL, (unsigned long)dBadR);
      if (n > 0) logf.write((const uint8_t *)row, (size_t)n);
      logf.flush();
      logf.close();
    }
  }
  g_curFile[0] = '\0';
  g_autoRun = false;
  g_stopDone = true;
}
#endif

static void writerTask(void *) {
  uint32_t lastStatus = millis();
  for (;;) {
    int cmd = g_cmd;
    if (cmd == CMD_START) {
      g_cmd = CMD_NONE;
      if (!g_rec) {
        startFile();
        lastStatus = millis();
      }
#ifdef ENABLE_ONLINE_INFERENCE
      g_eng.newSession();
#endif
#ifdef ENABLE_ADAPTATION
      adaptPost(3);
#endif
    } else if (cmd == CMD_STOP) {
      g_cmd = CMD_NONE;
      if (g_rec) stopFile();
    }
    Rec r;
    if (xQueueReceive(g_q, &r, pdMS_TO_TICKS(20)) == pdTRUE) {
#ifdef USE_FLASH_LOGSTORE
      if (g_psramBuf && g_rec) appendRec(r);
#else
      if (g_file && g_rec) appendRec(r);
#endif
    }
    uint32_t now = millis();
    if (g_rec) {
      if (now - lastStatus >= 1000) {
        lastStatus = now;
        appendStatus();
      }
    }
  }
}

static void printHelp() {
  Serial.println("Lenh: r=bat dau ghi | s=dung ghi (va phanh) | a=chay/huy terrain_short tu dong | m L R [ms]=chay dong co, het gio thi PHANH | n L R [ms]=nhu m nhung het gio THA TROI");
  Serial.println("      PWM -255..255, mac dinh 2000 ms, toi da 10000 ms. 32767 = tha troi ngay.");
#ifdef USE_FLASH_LOGSTORE
  Serial.println("      l=xem cac slot Flash | x [slot]=xoa toan bo hoac 1 slot | nut BOOT(GPIO0)/GPIO21=chay/huy terrain_short | i=so lieu | c=cam bien | u <ohm>=shunt | h=tro giup");
#endif
#ifdef ENABLE_ADAPTATION
  Serial.println("      A <0|1|2>=thich nghi OFF/SHADOW/ACTIVE | v wl wr [ms]=toc do banh (rad/s) vong kin, can A 2 | p=trang thai thich nghi | R=reset phien thich nghi");
#endif
#ifndef USE_FLASH_LOGSTORE
  Serial.println("      nut BOOT(GPIO0)/GPIO21=chay/huy terrain_short khong can USB | i=in so lieu tuc thoi | c=kiem tra lai cam bien | u <ohm>=doi shunt | h=tro giup");
#endif
}

struct AutoStep {
  int16_t l, r;
  uint16_t ms;
};
static const AutoStep AUTO_STEPS[] = {
    {75, 75, 2000},   {0, 0, 300}, {-75, -75, 2000},   {0, 0, 300},
    {95, 95, 2000},   {0, 0, 300}, {-95, -95, 2000},   {0, 0, 300},
    {115, 115, 2000}, {0, 0, 300}, {-115, -115, 2000}, {0, 0, 300},
    {75, 75, 2000},   {0, 0, 300}, {-75, -75, 2000},   {0, 0, 300},
    {95, 95, 2000},   {0, 0, 300}, {-95, -95, 2000},   {0, 0, 300},
    {115, 115, 2000}, {0, 0, 300}, {-115, -115, 2000}, {0, 0, 300},
    {75, 75, 2000},   {0, 0, 300}, {-75, -75, 2000},   {0, 0, 300},
    {95, 95, 2000},   {0, 0, 300}, {-95, -95, 2000},   {0, 0, 300},
    {115, 115, 2000}, {0, 0, 300}, {-115, -115, 2000}, {0, 0, 300},
    {110, -110, 2000}, {0, 0, 300}, {-110, 110, 2000}, {0, 0, 300},
    {110, -110, 2000}, {0, 0, 300}, {-110, 110, 2000}, {0, 0, 300},
};
static uint32_t g_vbusZeroSince = 0;

static void startAutoRun() {
  if (g_autoState != AUTO_IDLE || g_rec || !g_stopDone || g_cmd != CMD_NONE) return;
#ifdef USE_FLASH_LOGSTORE
  if (!g_sdOk || flashFreeSlots() <= 0 || g_lastSlow.vbus_l < 4800 || g_lastSlow.vbus_r < 4800) {
    g_autoErr = true;
    if (g_sdOk && flashFreeSlots() <= 0) {
      Serial.println("[AUTO] BO NHO DAY (6/6 slot): tai ve laptop va xoa slot truoc!");
    } else {
      Serial.printf("[AUTO] KHONG THE CHAY: mem=%d free=%d/%d Vbus=%.2f/%.2f V (can Vbus >= 6.0 V)\n",
                    (int)g_sdOk, flashFreeSlots(), FLASH_SLOTS,
                    g_lastSlow.vbus_l * INA_BUS_LSB_UV * 1e-6f, g_lastSlow.vbus_r * INA_BUS_LSB_UV * 1e-6f);
    }
    return;
  }
  wifiStop();
#else
  if (!g_sdOk || g_lastSlow.vbus_l < 4800 || g_lastSlow.vbus_r < 4800) {
    g_autoErr = true;
    Serial.printf("[AUTO] KHONG THE CHAY: sd=%d Vbus=%.2f/%.2f V (can sd=1 va Vbus >= 6.0 V)\n",
                  (int)g_sdOk, g_lastSlow.vbus_l * INA_BUS_LSB_UV * 1e-6f, g_lastSlow.vbus_r * INA_BUS_LSB_UV * 1e-6f);
    return;
  }
#endif
  g_autoErr = false;
  g_autoFinished = false;
  g_vbusZeroSince = 0;
  g_motorUntil_ms = 0;
  g_endCoast = false;
  setMotors(PWM_COAST, PWM_COAST);
  g_autoPhaseMs = millis();
  g_autoState = AUTO_COUNTDOWN;
  Serial.println("[AUTO] dem nguoc 3 s -> chuan bi ghi terrain_short (44 lenh, ~51 s). Bam nut lan nua de huy.");
}

static void abortAutoRun(const char *reason) {
  g_endCoast = false;
  g_motorUntil_ms = 0;
  setMotors(PWM_COAST, PWM_COAST);
  g_autoFinished = false;
  g_autoErr = true;
  g_autoState = AUTO_IDLE;
  g_vbusZeroSince = 0;
  if (g_rec) {
    g_stopDone = false;
    g_cmd = CMD_STOP;
  } else if (g_cmd != CMD_START) {
    g_autoRun = false;
    g_stopDone = true;
  }
  Serial.printf("[AUTO] DUNG SOM: %s\n", reason);
}

static void updateAutoRun() {
  uint32_t now = millis();
  if (g_autoState == AUTO_IDLE) {
    if (g_autoRun && g_rec && g_cmd == CMD_NONE) {
      setMotors(PWM_COAST, PWM_COAST);
      g_stopDone = false;
      g_cmd = CMD_STOP;
    } else if (g_autoRun && !g_rec && g_cmd == CMD_NONE && g_stopDone) {
      g_autoRun = false;
    }
    return;
  }
  if (g_autoState == AUTO_COUNTDOWN) {
    if (now - g_autoPhaseMs >= 3000) {
      if (!g_sdOk || g_lastSlow.vbus_l < 4800 || g_lastSlow.vbus_r < 4800) {
        abortAutoRun("mat SD hoac Vbus < 6.0 V truoc khi chay");
        return;
      }
      g_sdErr = false;
      g_autoErr = false;
      g_autoFinished = false;
      g_autoRun = true;
      g_stopDone = false;
      g_vbusZeroSince = 0;
      g_cmd = CMD_START;
      g_autoPhaseMs = now;
      g_autoState = AUTO_WAIT_REC;
    }
    return;
  }
  if (g_autoState == AUTO_WAIT_REC) {
    if (g_rec) {
      g_autoPhaseMs = now;
      g_vbusZeroSince = 0;
      setMotors(PWM_COAST, PWM_COAST);
      g_autoState = AUTO_PRE_IDLE;
    } else if (now - g_autoPhaseMs >= 2000) {
      abortAutoRun("khong mo duoc file SD");
    }
    return;
  }
  if (g_autoState == AUTO_PRE_IDLE || g_autoState == AUTO_RUN || g_autoState == AUTO_POST_IDLE) {
    if (g_sdErr || !g_rec) {
      abortAutoRun("loi ghi SD");
      return;
    }
    if (g_lastSlow.vbus_l == 0 && g_lastSlow.vbus_r == 0) {
      if (g_vbusZeroSince == 0) g_vbusZeroSince = now;
      else if (now - g_vbusZeroSince >= 500) {
        abortAutoRun("mat ap Vbus >= 500 ms");
        return;
      }
    } else {
      g_vbusZeroSince = 0;
    }
  }
  if (g_autoState == AUTO_PRE_IDLE) {
    if (now - g_autoPhaseMs >= 1000) {
      g_autoIdx = 0;
      g_autoPhaseMs = now;
      setMotors(AUTO_STEPS[0].l, AUTO_STEPS[0].r);
      g_autoState = AUTO_RUN;
    }
    return;
  }
  if (g_autoState == AUTO_RUN) {
    if (now - g_autoPhaseMs >= AUTO_STEPS[g_autoIdx].ms) {
      g_autoIdx++;
      g_autoPhaseMs = now;
      constexpr int N_STEPS = (int)(sizeof(AUTO_STEPS) / sizeof(AUTO_STEPS[0]));
      if (g_autoIdx < N_STEPS) {
        setMotors(AUTO_STEPS[g_autoIdx].l, AUTO_STEPS[g_autoIdx].r);
      } else {
        setMotors(0, 0);
        g_autoState = AUTO_POST_IDLE;
      }
    }
    return;
  }
  if (g_autoState == AUTO_POST_IDLE) {
    if (now - g_autoPhaseMs >= 1000) {
      g_autoFinished = true;
      g_stopDone = false;
      setMotors(0, 0);
      g_cmd = CMD_STOP;
      g_autoPhaseMs = now;
      g_autoState = AUTO_STOPPING;
    }
    return;
  }
  if (g_autoState == AUTO_STOPPING) {
#ifdef USE_FLASH_LOGSTORE
    constexpr uint32_t STOP_TIMEOUT_MS = 30000;
#else
    constexpr uint32_t STOP_TIMEOUT_MS = 5000;
#endif
    if (g_stopDone) {
      setMotors(PWM_COAST, PWM_COAST);
      g_autoState = AUTO_IDLE;
      Serial.println("[AUTO] HOAN THANH terrain_short (44 lenh).");
    } else if (now - g_autoPhaseMs >= STOP_TIMEOUT_MS) {
      abortAutoRun("het gio cho dung ghi");
    }
  }
}

static void updateStatusLed() {
  uint8_t r = 0, g = 0, b = 0;
  uint32_t now = millis();
  if (g_autoState == AUTO_COUNTDOWN) {
    if (((now / 200) & 1U) == 0) { r = 20; g = 14; }
  } else if (g_autoState == AUTO_STOPPING) {
    if (((now / 150) & 1U) == 0) { g = 18; b = 20; }
  } else if (g_autoState != AUTO_IDLE || g_rec) {
    b = 20;
  } else {
    bool fault = !g_sdOk || g_autoErr || g_lastSlow.vbus_l < 4800 || g_lastSlow.vbus_r < 4800;
    if (fault) {
      if (((now / 250) & 1U) == 0) r = 24;
    } else {
#ifdef USE_FLASH_LOGSTORE
      if (flashFreeSlots() == 0) { r = 18; b = 18; }
      else g = 12;
#else
      g = 12;
#endif
    }
  }
  uint32_t rgb = ((uint32_t)r << 16) | ((uint32_t)g << 8) | b;
  static uint32_t lastRgb = 0xFFFFFFFFUL;
  if (rgb != lastRgb) {
    lastRgb = rgb;
    neopixelWrite(PIN_LED, r, g, b);
  }
}

static void printLive() {
  const ImuPayload &a = g_lastImu;
  const SlowPayload &s = g_lastSlow;
  Serial.printf("acc[g] %.3f %.3f %.3f | gyr[dps] %.2f %.2f %.2f | temp raw %d\n", a.ax / ACCEL_LSB_PER_G, a.ay / ACCEL_LSB_PER_G,
                a.az / ACCEL_LSB_PER_G, a.gx / GYRO_LSB_PER_DPS, a.gy / GYRO_LSB_PER_DPS, a.gz / GYRO_LSB_PER_DPS, a.temp);
  Serial.printf("enc L %ld R %ld (bad %lu/%lu) | I_nguon[mA] L %.1f R %.1f | Vbus[V] L %.3f R %.3f | pwm %d %d\n", (long)s.enc_l, (long)s.enc_r, (unsigned long)g_encL.bad, (unsigned long)g_encR.bad,
                s.shunt_l * INA_SHUNT_LSB_NV * 1e-6f / g_shunt_ohm, s.shunt_r * INA_SHUNT_LSB_NV * 1e-6f / g_shunt_ohm,
                s.vbus_l * INA_BUS_LSB_UV * 1e-6f, s.vbus_r * INA_BUS_LSB_UV * 1e-6f, s.pwm_l, s.pwm_r);
  Serial.printf("dem: q_dropped=%lu imu_missed=%lu slow_late=%lu sd_max=%lu us rec=%d sd=%d | shunt=%.4f ohm (toan thang +-%.0f mA) ina_sat=%lu\n", (unsigned long)qDropped(),
                (unsigned long)g_imu_missed, (unsigned long)g_slow_late, (unsigned long)g_sd_max_us, (int)g_rec, (int)g_sdOk,
                g_shunt_ohm, 81.92f / g_shunt_ohm, (unsigned long)g_ina_sat);
}

static void i2cScan(TwoWire &w, const char *name, int sda, int scl) {
  xSemaphoreTake(mtxOf(w), portMAX_DELAY);
  Serial.printf("[I2C %s SDA=GPIO%d SCL=GPIO%d] co phan hoi tai:", name, sda, scl);
  int n = 0;
  bool stuck = false;
  for (uint8_t a = 0x08; a < 0x78; a++) {
    uint32_t t0 = millis();
    w.beginTransmission(a);
    uint8_t err = w.endTransmission();
    if (err == 0) {
      Serial.printf(" 0x%02X", a);
      n++;
    } else if (err == 5 || (millis() - t0) >= 15) {
      stuck = true;
      break;
    }
  }
  xSemaphoreGive(mtxOf(w));
  if (stuck) Serial.println(" (BUS TREO/MAT NGUON: SDA/SCL bi keo thap)");
  else Serial.println(n ? "" : " (KHONG co thiet bi nao: kiem tra nguon, GND chung, day SDA/SCL, dien tro keo len)");
}

static void selfCheck() {
  mpuInit();
  bool l = inaInit(false, INA_L, "trai");
  bool r = inaInit(true, INA_R, "phai");
  if (!l || !r) {
    i2cScan(Wire1, "bus INA trai", PIN_INA_L_SDA, PIN_INA_L_SCL);
    softI2cScan("bus INA phai", PIN_INA_R_SDA, PIN_INA_R_SCL);
    i2cScan(Wire, "bus MPU", PIN_IMU_SDA, PIN_IMU_SCL);
  }
}

static void handleSerial() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;
  char c = line[0];
  if (c == 'r') {
#ifdef USE_FLASH_LOGSTORE
    wifiStop();
    delay(100);
#endif
    g_autoRun = false;
    g_autoFinished = false;
    g_cmd = CMD_START;
  } else if (c == 's') {
#ifdef ENABLE_ADAPTATION
    adaptManualOverride(millis() + 300);
#endif
    g_endCoast = false;
    motorsEnd();
    g_autoState = AUTO_IDLE;
    g_autoFinished = false;
    if (!g_rec && g_cmd != CMD_START) g_autoRun = false;
    g_cmd = CMD_STOP;
  } else if (c == 'a') {
    if (g_autoState != AUTO_IDLE || g_rec) abortAutoRun("huy bang lenh a");
    else startAutoRun();
  } else if (c == 'm' || c == 'n') {
    int l = 0, r = 0, ms = 2000;
    int k = sscanf(line.c_str() + 1, "%d %d %d", &l, &r, &ms);
    if (k < 2) {
      Serial.println("cu phap: m L R [ms]");
      return;
    }
    ms = constrain(ms, 0, 10000);
#ifdef ENABLE_ADAPTATION
    adaptManualOverride(millis() + ms + 500);
#endif
    g_endCoast = (c == 'n');
    setMotors(l, r);
    g_motorUntil_ms = millis() + ms;
    if (g_motorUntil_ms == 0) g_motorUntil_ms = 1;
#ifdef ENABLE_ADAPTATION
  } else if (c == 'A') {
    int mode = -1;
    if (sscanf(line.c_str() + 1, "%d", &mode) == 1 && mode >= 0 && mode <= 2) {
      adaptPost(0, (float)mode);
      Serial.printf("[ADAPT] che do = %s\n", mode == 0 ? "OFF" : (mode == 1 ? "SHADOW (chi quan sat, khong dieu khien)" : "ACTIVE (dieu khien motor khi co lenh v)"));
    } else {
      Serial.println("cu phap: A <0=OFF|1=SHADOW|2=ACTIVE>");
    }
  } else if (c == 'v') {
    float wl = 0, wr = 0;
    int ms = 2000;
    int k = sscanf(line.c_str() + 1, "%f %f %d", &wl, &wr, &ms);
    if (k < 2) {
      Serial.println("cu phap: v wl wr [ms]  (rad/s, vong kin; can `A 2`; lenh het han sau ms, toi da 10000)");
    } else if (g_adRep.mode != trn_adapt::MODE_ACTIVE) {
      Serial.println("[ADAPT] v bi bo qua: chua o che do ACTIVE (A 2)");
    } else {
      g_manualUntil_ms = 0;
      ms = constrain(ms, 0, 10000);
      if (ms == 0 || (wl == 0 && wr == 0)) adaptPost(2);
      else adaptPost(1, wl, wr, ms * 0.001f);
    }
  } else if (c == 'p') {
    trn_adapt::Report rp;
    uint32_t q0;
    do {
      q0 = g_adSeq;
      rp = g_adRep;
    } while ((q0 & 1) || q0 != g_adSeq);
    static const char *const MODE_N[] = {"OFF", "SHADOW", "ACTIVE"};
    static const char *const ST_N[] = {"IDLE", "PROBE", "RUN", "SAFE", "LOCKOUT"};
    Serial.printf("[ADAPT] %s/%s dia hinh=%d (%d%%) g=%.2f/%.2f Rint=%.2f ohm Voc=%.2f V trim=%.2f rad/s tran=%.1f rad/s quyet dinh=%lu co=0x%04x:", MODE_N[rp.mode % 3], ST_N[rp.state % 5],
                  rp.terrain, rp.conf_pct, rp.g[0], rp.g[1], rp.rint, rp.voc, rp.yaw_trim, rp.speed_cap, (unsigned long)rp.decisions, rp.faults);
    for (int b = 0; b < trn_adapt::N_FAULT_BITS; b++)
      if (rp.faults & (1u << b)) Serial.printf(" %s", trn_adapt::Adapter::faultName(b));
    Serial.println();
  } else if (c == 'R') {
    adaptPost(3);
    Serial.println("[ADAPT] da reset trang thai phien");
#endif
  } else if (c == 'u') {
    float v = 0;
    if (g_rec) {
      Serial.println("u: khong doi shunt khi dang ghi (dung 's' truoc)");
    } else if (sscanf(line.c_str() + 1, "%f", &v) == 1 && v >= 0.001f && v <= 1.0f) {
      g_shunt_ohm = v;
      Serial.printf("shunt = %.4f ohm (toan thang +-%.0f mA); ghi vao header log tu lan 'r' sau. Mat khi khoi dong lai.\n", g_shunt_ohm, 81.92f / g_shunt_ohm);
    } else {
      Serial.println("cu phap: u <ohm>, trong khoang 0.001..1 (R100 = 0.1, R010 = 0.01, R002 = 0.002)");
    }
  } else if (c == 'i') {
    printLive();
  } else if (c == 'c') {
    if (g_rec) Serial.println("c: khong kiem tra lai cam bien khi dang ghi (dung 's' truoc)");
    else selfCheck();
#ifdef USE_FLASH_LOGSTORE
  } else if (c == 'l') {
    flashPrintSlots();
  } else if (c == 'x') {
    if (g_rec || g_autoState != AUTO_IDLE) {
      Serial.println("x: khong xoa khi dang ghi (dung 's' truoc)");
    } else {
      int sl = -1;
      if (sscanf(line.c_str() + 1, "%d", &sl) == 1) {
        Serial.printf("[FLASH] xoa slot %d: %s (free %d/%d)\n", sl, flashClearSlot(sl) ? "OK" : "LOI", flashFreeSlots(), FLASH_SLOTS);
        g_autoErr = false;
      } else {
        flashClearAll();
      }
    }
#endif
  } else {
    printHelp();
  }
}

static void handleButton() {
  static bool armed = true;
  static uint32_t lowSince = 0, highSince = 0;
  bool pressed = (digitalRead(PIN_BTN) == LOW) || (digitalRead(PIN_BTN_BOOT) == LOW);
  uint32_t now = millis();
  if (pressed) {
    highSince = 0;
    if (armed) {
      if (lowSince == 0) lowSince = now;
      else if (now - lowSince >= 80) {
        armed = false;
        lowSince = 0;
        if (g_autoState != AUTO_IDLE || g_rec) abortAutoRun("huy bang nut bam");
        else startAutoRun();
      }
    }
  } else {
    lowSince = 0;
    if (!armed) {
      if (highSince == 0) highSince = now;
      else if (now - highSince >= 80) {
        armed = true;
        highSince = 0;
      }
    }
  }
}

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(20);
  delay(1500);
  Serial.println("\n== Buoc 1: thu du lieu + kiem tra chu ky lay mau ==");
  Serial.printf("[INA226] shunt dang dung = %.4f ohm (R100; doi tam thoi bang lenh `u <ohm>`).\n", g_shunt_ohm);
  pinMode(PIN_BTN, INPUT_PULLUP);
  pinMode(PIN_BTN_BOOT, INPUT_PULLUP);

  for (int ch = 0; ch < 4; ch++) pwmInit(ch);
  setMotors(PWM_COAST, PWM_COAST);

#ifdef USE_FLASH_LOGSTORE
  g_sdOk = flashStorageInit();
#else
  g_sdOk = sdInitWithFallback();
#endif

  Quad *encs[2] = {&g_encL, &g_encR};
  for (Quad *q : encs) {
    pinMode(q->pa, INPUT_PULLUP);
    pinMode(q->pb, INPUT_PULLUP);
    uint32_t in = REG_READ(GPIO_IN_REG);
    q->state = (uint8_t)((((in >> q->pa) & 1) << 1) | ((in >> q->pb) & 1));
    attachInterruptArg(q->pa, quadIsr, q, CHANGE);
    attachInterruptArg(q->pb, quadIsr, q, CHANGE);
  }

  g_i2cMtx[0] = xSemaphoreCreateMutex();
  g_i2cMtx[1] = xSemaphoreCreateMutex();
  g_i2cMtx[2] = xSemaphoreCreateMutex();
  hwI2cRecover(PIN_IMU_SDA, PIN_IMU_SCL);
  hwI2cRecover(PIN_INA_L_SDA, PIN_INA_L_SCL);
  Wire.begin(PIN_IMU_SDA, PIN_IMU_SCL, 400000);
  Wire1.begin(PIN_INA_L_SDA, PIN_INA_L_SCL, 400000);
  Wire.setTimeOut(20);
  Wire1.setTimeOut(20);
  softI2cInit();
  selfCheck();

#ifndef USE_FLASH_LOGSTORE
  Serial.printf("[SD] %s\n", g_sdOk ? "OK" : "KHONG KHOI TAO DUOC (kiem tra: the FAT32 (the > 32 GB thuong la exFAT: chia phan vung FAT32 <= 32 GB), 5 V cho module, chan SPI)");
#endif

  g_q = xQueueCreate(5120, sizeof(Rec));
  if (!g_q) g_q = xQueueCreate(4096, sizeof(Rec));
  xTaskCreatePinnedToCore(imuTask, "imu", 4096, nullptr, 10, &g_imuTask, 1);
  xTaskCreatePinnedToCore(slowTask, "slow", 4096, nullptr, 4, nullptr, 1);
  xTaskCreatePinnedToCore(writerTask, "writer", 6144, nullptr, 2, nullptr, 0);
#ifdef ENABLE_ONLINE_INFERENCE
  xTaskCreatePinnedToCore(inferTask, "infer", 8192, nullptr, 1, nullptr, 0);
  Serial.printf("[INF] suy luan bat: mo hinh %s\n", trnmodel::MODEL_ID);
#endif
#ifdef ENABLE_ADAPTATION
  {
    trn_adapt::Config cfg;
#ifdef ENABLE_ONLINE_INFERENCE
    adaptglue::buildConfig(cfg, true, trnmodel::N_CLASS, trnmodel::CLASS_NAME);
#else
    adaptglue::buildConfig(cfg, false, 0, nullptr);
#endif
    g_ad.configure(cfg);
    g_adCmdQ = xQueueCreate(16, sizeof(AdCmd));
    g_adProbeQ = xQueueCreate(4, sizeof(trn_adapt::ProbeResult));
    adaptPost(0, (float)trn_adapt::MODE_SHADOW);
    Serial.printf("[ADAPT] san sang, che do SHADOW (chi quan sat; A 0 = OFF, A 1 = SHADOW, A 2 = ACTIVE, v wl wr [ms], p = trang thai). Tham so: %s.\n",
#ifdef HAVE_ADAPT_DATA
                  "adapt_data.h (fit tu du lieu cua xe)"
#else
                  "mac dinh (chua co adapt_data.h)"
#endif
    );
  }
#endif
  attachInterrupt(digitalPinToInterrupt(PIN_IMU_INT), imuIsr, RISING);
#ifdef USE_FLASH_LOGSTORE
  setupHttpRoutes();
  wifiStart();
#endif
  printHelp();
}

void loop() {
  handleSerial();
  handleButton();
  updateAutoRun();
#ifdef USE_FLASH_LOGSTORE
  if (g_autoState == AUTO_IDLE && !g_rec && g_stopDone && g_cmd == CMD_NONE) {
    if (!g_wifiOn) {
      wifiStart();
    } else {
      if (!g_staLogged && WiFi.status() == WL_CONNECTED) {
        g_staLogged = true;
        MDNS.begin("robot-log");
        Serial.printf("[WIFI] STA OK SSID=%s IP=%s (http://robot-log.local)\n",
                      STA_SSID, WiFi.localIP().toString().c_str());
      }
      g_http.handleClient();
    }
  }
#endif
  updateStatusLed();
  if (g_autoState == AUTO_IDLE && g_motorUntil_ms && (int32_t)(millis() - g_motorUntil_ms) >= 0) motorsEnd();
  delay(2);
}
