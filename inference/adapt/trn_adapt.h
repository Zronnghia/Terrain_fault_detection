#pragma once
#include <stdint.h>

namespace trn_adapt {
constexpr int MAX_TERR = 8;

enum Mode : uint8_t { MODE_OFF = 0, MODE_SHADOW = 1, MODE_ACTIVE = 2 };
enum State : uint8_t { ST_IDLE = 0, ST_PROBE = 1, ST_RUN = 2, ST_SAFE = 3, ST_LOCKOUT = 4 };

enum Fault : uint16_t {
  FT_STALL_L = 1u << 0,
  FT_STALL_R = 1u << 1,
  FT_DRAG_L = 1u << 2,
  FT_DRAG_R = 1u << 3,
  FT_DRAG_BOTH = 1u << 4,
  FT_WEAK_BATT = 1u << 5,
  FT_LOW_BATT = 1u << 6,
  FT_YAW_TRIM = 1u << 7,
  FT_TILT = 1u << 8,
  FT_BUMPY_L = 1u << 9,
  FT_BUMPY_R = 1u << 10,
  FT_OVERCURRENT = 1u << 11,
  FT_UNKNOWN = 1u << 12,
  FT_SIGN = 1u << 13
};
constexpr int N_FAULT_BITS = 14;

struct Profile {
  float speed_cap;
  float accel;
  float kp, ki;
  float duty_cap;
};

struct TerrainRow {
  char name[16];
  float speed_frac, accel_frac, kp_frac;
  float g_exp[2];
};

struct Config {
  float k0[2] = {2.63f, 2.63f};
  float u0[2] = {0.31f, 0.31f};
  float wheel_radius_m = 0.0325f, track_m = 0.183f, gz_sign = 1.0f;
  Profile base = {24.0f, 60.0f, 0.05f, 0.5f, 0.85f};
  int n_terr = 0;
  TerrainRow terr[MAX_TERR] = {};
  float g_exp_default = 0.95f;
  float g_tol = 0.20f;
  bool probe_enabled = true;
  float probe_duty = 95.0f / 255.0f;
  float probe_timeout_s = 4.0f;
  int probe_windows = 2;
  float p_min = 0.60f;
  float reprobe_min_s = 6.0f, reprobe_period_s = 0.0f;
  float verify_period_s = 20.0f;
  float g_change = 0.20f;
  float vib_lo = 0.55f, vib_hi = 1.8f;
  float stall_duty = 0.25f, stall_time_s = 0.4f, stall_omega_frac = 0.1f, stall_omega_abs = 1.5f;
  float safe_backoff_s = 1.5f; int max_retries = 3;
  float i_motor_max_a = 0.8f;
  float v_low = 10.2f, v_cut = 9.3f, v_resume = 9.9f;
  float rint_ref = 1.0f, rint_factor = 1.35f;
  float trim_flag = 0.8f;
  float z_flag = 4.0f;
  float d_low_batt = 0.6f, d_weak_batt = 0.8f, d_drag = 0.8f, d_bumpy = 0.7f, d_trim = 0.85f, d_unknown = 0.7f, d_overcurrent = 0.8f;
  float d_floor = 0.3f;
  float conservative = 0.7f;
  bool adapt_ff = true;
  bool heading_hold = true;
};

struct Inputs {
  float dt;
  float omega[2];
  float duty_applied[2];
  float i_src[2];
  float vbus[2];
  float gz_rps;
  float az_g;
  bool valid;
};

struct Outputs {
  bool drive;
  bool coast;
  float duty[2];
  float duty_would[2];
};

struct ProbeResult {
  int terrain;
  float conf;
  bool anomaly;
  float z_tilt, z_rot_l, z_rot_r;
};

struct Report {
  uint8_t mode, state;
  int8_t terrain;
  uint8_t conf_pct;
  uint16_t faults;
  float g[2], rint, voc, yaw_trim, speed_cap;
  uint32_t decisions;
};

class Adapter {
 public:
  void configure(const Config &c);
  void reset();
  void setMode(Mode m);
  Mode mode() const { return mode_; }
  void setRef(float wl, float wr, float timeout_s);
  void clearRef() { ref_[0] = ref_[1] = 0; ref_left_s_ = 0; }
  void onProbeResult(const ProbeResult &r);
  void step(const Inputs &in, Outputs &out);
  const Report &report() const { return rep_; }
  State state() const { return state_; }
  uint16_t faults() const { return faults_; }
  const Profile &profile() const { return prof_; }
  int terrain() const { return terrain_; }
  static const char *faultName(int bit);

 private:
  Config c_;
  Mode mode_ = MODE_OFF;
  State state_ = ST_IDLE;
  Report rep_ = {};
  Profile prof_ = {};
  float t_ = 0, ref_[2] = {0, 0}, ref_left_s_ = 0, wref_s_[2] = {0, 0};
  float w_[2] = {0, 0}, vb_ = 11.5f, gz_bias_ = 0, az_lp_ = 1.0f, vib_ = 0;
  float g_[2] = {1, 1}, g_probe_[2] = {1, 1}, integ_[2] = {0, 0}, yaw_i_ = 0, yaw_trim_ = 0;
  float settle_t_ = 0, last_duty_[2] = {0, 0};
  float sign_t_[2] = {0, 0}, stall_t_[2] = {0, 0}, oc_t_ = 0, safe_t_ = 0, state_t_ = 0, since_probe_ = 1e9f, drift_t_ = 0, vib_t_ = 0, idle_t_ = 1e9f;
  float vib_probe_ = 0;
  int retries_ = 0;
  double sw_ = 0, sv_ = 0, si_ = 0, sii_ = 0, siv_ = 0;
  float rint_ = 1.0f, voc_ = 12.0f, i_lp_ = 0, v_lp_ = 0;
  bool bat_init_ = false;
  int terrain_ = -1;
  float conf_ = 0;
  uint16_t faults_ = 0;
  uint8_t ev_[N_FAULT_BITS] = {};
  uint32_t decisions_ = 0;
  int n_win_ = 0;
  float win_p_[MAX_TERR] = {};
  int win_anom_ = 0;
  float win_ztilt_ = 0, win_zl_ = 0, win_zr_ = 0;
  bool have_probe_ = false;
  float eval_t_ = 0, stall_ok_[2] = {0, 0}, oc_scale_ = 1.0f, oc_clean_t_ = 0, invalid_t_ = 0, lowv_t_ = 0, moving_t_ = 0;
  bool probe_done_ = false, reprobe_req_ = false, pend_valid_ = false;
  uint16_t pend_ev_ = 0;
  int pend_terr_ = -2;
  float prev_wref_[2] = {0, 0};

  float ff(int w, float wref) const;
  void updateBattery(const Inputs &in);
  void updateGain(const Inputs &in, int w);
  void decide();
  void evalSoft(uint16_t evidence, uint16_t domain);
  void setHard(uint16_t bit, bool on);
  void deriveProfile();
  void enterState(State s);
  bool wantProbe() const;
};
}
