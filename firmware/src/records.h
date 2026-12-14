#pragma once
#include <stdint.h>

#define REC_IMU 1
#define REC_SLOW 2
#define REC_STATUS 3
#define REC_ADAPT 4

#define LOG_VERSION 2

#pragma pack(push, 1)

struct ImuPayload {
  int16_t ax, ay, az;
  int16_t temp;
  int16_t gx, gy, gz;
};

struct SlowPayload {
  int32_t enc_l, enc_r;
  int16_t shunt_l, shunt_r;
  uint16_t vbus_l, vbus_r;
  int16_t pwm_l, pwm_r;
};

struct StatusPayload {
  uint32_t q_dropped;
  uint32_t imu_missed;
  uint32_t sd_write_max_us;
  uint32_t slow_late;
};

struct AdaptPayload {
  uint8_t mode, state;
  int8_t terrain;
  uint8_t conf_pct;
  uint16_t faults;
  int16_t g_l_milli, g_r_milli, rint_mohm, voc_cv, trim_milli, cap_cent, duty_l_milli, duty_r_milli;
  uint16_t decisions;
};

struct Rec {
  uint8_t type;
  uint8_t flags;
  uint32_t t_us;
  union {
    ImuPayload imu;
    SlowPayload slow;
    StatusPayload st;
    AdaptPayload ad;
    uint8_t raw[26];
  };
};

struct FileHeader {
  char magic[4];
  uint16_t version;
  uint16_t rec_size;
  float accel_lsb_per_g;
  float gyro_lsb_per_dps;
  float shunt_ohm;
  uint32_t t0_us;
  uint16_t imu_hz;
  uint16_t slow_hz;
  uint16_t ina_shunt_lsb_nv;
  uint16_t ina_bus_lsb_uv;
};

#pragma pack(pop)

static_assert(sizeof(ImuPayload) == 14, "ImuPayload");
static_assert(sizeof(SlowPayload) == 20, "SlowPayload");
static_assert(sizeof(StatusPayload) == 16, "StatusPayload");
static_assert(sizeof(AdaptPayload) == 24, "AdaptPayload");
static_assert(sizeof(Rec) == 32, "Rec phai dung 32 byte");
static_assert(sizeof(FileHeader) == 32, "FileHeader phai dung 32 byte");
