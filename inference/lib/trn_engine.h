#pragma once
#include <stdint.h>

#ifndef TRN_REAL
#define TRN_REAL float
#endif

namespace trn {
typedef TRN_REAL real_t;

constexpr int N_FEAT = 42;
constexpr int WIN = 200, STRIDE = 100, SETTLE = 80, HALF = 5, SG_WIN = 11, NFFT = 1024;
constexpr int IMU_N_MIN = 950, IMU_N_MAX = 1024;
constexpr uint32_t IMU_GAP_US = 3000, SLOW_GAP_US = 7500;
constexpr int IMU_RING = 2048, SLOW_RING = 512;
constexpr int MAX_CLASSES = 8;

enum Feat {
  F_ACC_MEAN_X, F_ACC_MEAN_Y, F_ACC_MEAN_Z, F_ACC_STD_X, F_ACC_STD_Y, F_ACC_STD_Z,
  F_GYR_STD_X, F_GYR_STD_Y, F_GYR_MEAN_Z, F_GYR_STD_Z, F_AZ_KURT, F_AZ_P2P,
  F_AZ_BAND0, F_AZ_BAND1, F_AZ_BAND2, F_AZ_BAND3, F_AZ_BAND4,
  F_AX_BAND0, F_AX_BAND1, F_AX_BAND2, F_AX_BAND3, F_AX_BAND4,
  F_AZ_CENTROID, F_AZ_ROT_L, F_AZ_ROT_R, F_TQ_ROT_L, F_TQ_ROT_R,
  F_TQ_MEAN_L, F_TQ_MEAN_R, F_TQ_ASYM, F_TQ_STD_L, F_TQ_STD_R, F_E_L, F_E_R,
  F_OMEGA_L, F_OMEGA_R, F_DUTY_L, F_DUTY_R, F_I_L, F_I_R, F_VBUS, F_YAW_SLIP
};

enum Reject : uint8_t { REJ_NONE = 0, REJ_BAD_SLOW, REJ_IMU_COUNT, REJ_IMU_GAP, REJ_LAG, REJ_DUTY };

struct Result {
  real_t feat[N_FEAT];
  int terrain;
  float prob[MAX_CLASSES];
  float score_a3, score_a0, score_a4;
  bool over_a3, over_a4;
  bool alarm_a3, alarm_a4;
  float cusum;
  bool alarm_cusum;
  bool warn_cusum;
  float z_tilt, z_rot_l, z_rot_r;
  uint32_t slow_index;
  uint32_t us_features, us_forest, us_score;
};

extern "C" uint32_t trn_micros(void) __attribute__((weak));

struct ImuSample { uint32_t t; int16_t v[6]; };
struct SlowSample {
  uint32_t t, pos, run;
  int32_t enc_l, enc_r;
  real_t i_l, i_r, v_l, v_r;
  int16_t pwm_l, pwm_r;
  uint8_t bad;
};

class Engine {
 public:
  Engine() { reset(); }
  void reset();
  void newSession() { new_session_ = true; }
  void pushImu(uint32_t t_us, int16_t ax, int16_t ay, int16_t az, int16_t gx, int16_t gy, int16_t gz);
  void pushSlow(uint32_t t_us, int32_t enc_l, int32_t enc_r, int16_t shunt_l, int16_t shunt_r, uint16_t vbus_l, uint16_t vbus_r,
                int16_t pwm_l, int16_t pwm_r, uint8_t flags);
  bool evaluate(Result &out);
  bool pending() const { return pending_; }
  uint32_t rejected(Reject why) const { return rej_[why]; }
  uint32_t droppedWindows() const { return dropped_windows_; }
  uint32_t windows() const { return n_windows_; }
  static const char *terrainName(int k);
  static int numClasses();
  void computeFeatures(uint32_t a, uint32_t i0, int n_imu, real_t *f);

 private:
  ImuSample imu_[IMU_RING];
  SlowSample slow_[SLOW_RING];
  volatile uint32_t n_imu_, n_slow_;
  volatile uint32_t pending_a_;
  uint32_t run_id_, run_pos_, gap_fwd_, dropped_windows_, n_windows_, prev_a_, prev_run_, consec_a3_, consec_a4_;
  int16_t last_pl_, last_pr_;
  volatile bool pending_;
  bool prev_over_a3_, prev_over_a4_, prev_valid_;
  real_t hold_[4] = {0, 0, 0, 0};
  bool have_hold_ = false;
  double cusum_s_;
  volatile bool new_session_;
  uint32_t rej_[8];
  real_t re_[NFFT], im_[NFFT], w_[NFFT], tq_[2][WIN];
  void fft();
  const SlowSample &S(uint32_t k) const { return slow_[k & (SLOW_RING - 1)]; }
  const ImuSample &I(uint32_t k) const { return imu_[k & (IMU_RING - 1)]; }
};
}
