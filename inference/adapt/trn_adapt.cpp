#include "trn_adapt.h"

#include <math.h>
#include <string.h>

namespace trn_adapt {
static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline float sgn(float x) { return x < 0 ? -1.0f : 1.0f; }
static inline bool finite(float x) { return x == x && x - x == 0; }

constexpr uint16_t HARD_BITS = FT_STALL_L | FT_STALL_R | FT_LOW_BATT | FT_OVERCURRENT;
constexpr uint16_t PROBE_BITS = FT_DRAG_L | FT_DRAG_R | FT_DRAG_BOTH | FT_TILT | FT_BUMPY_L | FT_BUMPY_R | FT_UNKNOWN;
constexpr uint16_t LIVE_BITS = FT_WEAK_BATT | FT_YAW_TRIM;

const char *Adapter::faultName(int b) {
  static const char *const N[N_FAULT_BITS] = {"stall_l", "stall_r", "drag_l", "drag_r", "drag_both", "weak_batt", "low_batt",
                                              "yaw_trim", "tilt", "bumpy_l", "bumpy_r", "overcurrent", "unknown", "sensor_sign"};
  return (b >= 0 && b < N_FAULT_BITS) ? N[b] : "?";
}

void Adapter::configure(const Config &c) {
  c_ = c;
  reset();
}

void Adapter::reset() {
  state_ = ST_IDLE;
  t_ = 0;
  ref_[0] = ref_[1] = 0;
  ref_left_s_ = 0;
  wref_s_[0] = wref_s_[1] = 0;
  w_[0] = w_[1] = 0;
  g_[0] = g_[1] = g_probe_[0] = g_probe_[1] = 1.0f;
  integ_[0] = integ_[1] = 0;
  yaw_i_ = yaw_trim_ = 0;
  settle_t_ = 0;
  last_duty_[0] = last_duty_[1] = 0;
  sign_t_[0] = sign_t_[1] = 0;
  stall_t_[0] = stall_t_[1] = stall_ok_[0] = stall_ok_[1] = 0;
  oc_t_ = safe_t_ = state_t_ = drift_t_ = vib_t_ = vib_probe_ = 0;
  oc_scale_ = 1.0f;
  oc_clean_t_ = invalid_t_ = lowv_t_ = moving_t_ = 0;
  since_probe_ = 1e9f;
  idle_t_ = 1e9f;
  retries_ = 0;
  sw_ = sv_ = si_ = sii_ = siv_ = 0;
  bat_init_ = false;
  rint_ = c_.rint_ref;
  voc_ = 12.0f;
  terrain_ = -1;
  conf_ = 0;
  faults_ = 0;
  memset(ev_, 0, sizeof(ev_));
  pend_ev_ = 0;
  pend_valid_ = false;
  pend_terr_ = -2;
  reprobe_req_ = false;
  prev_wref_[0] = prev_wref_[1] = 0;
  decisions_ = 0;
  n_win_ = 0;
  memset(win_p_, 0, sizeof(win_p_));
  win_anom_ = 0;
  win_ztilt_ = win_zl_ = win_zr_ = 0;
  have_probe_ = false;
  probe_done_ = false;
  eval_t_ = 0;
  deriveProfile();
  memset(&rep_, 0, sizeof(rep_));
  rep_.terrain = -1;
}

void Adapter::setMode(Mode m) {
  if (m == mode_) return;
  mode_ = m;
  state_ = ST_IDLE;
  integ_[0] = integ_[1] = 0;
  yaw_i_ = 0;
  retries_ = 0;
  safe_t_ = state_t_ = 0;
  stall_t_[0] = stall_t_[1] = 0;
  sign_t_[0] = sign_t_[1] = 0;
  setHard(FT_STALL_L | FT_STALL_R | FT_OVERCURRENT | FT_SIGN, false);
  idle_t_ = 1e9f;
  deriveProfile();
}

void Adapter::setRef(float wl, float wr, float timeout_s) {
  if (state_ == ST_LOCKOUT || !finite(wl) || !finite(wr)) return;
  ref_[0] = wl;
  ref_[1] = wr;
  ref_left_s_ = clampf(timeout_s, 0.0f, 10.0f);
}

void Adapter::setHard(uint16_t bits, bool on) {
  if (on) faults_ |= bits;
  else faults_ &= (uint16_t)~bits;
}

void Adapter::evalSoft(uint16_t evidence, uint16_t domain) {
  for (int b = 0; b < N_FAULT_BITS; b++) {
    const uint16_t m = (uint16_t)(1u << b);
    if (!(domain & m)) continue;
    if (evidence & m) {
      if (ev_[b] < 3) ev_[b]++;
    } else if (ev_[b] > 0) {
      ev_[b]--;
    }
    if (ev_[b] >= 2) faults_ |= m;
    else if (ev_[b] == 0) faults_ &= (uint16_t)~m;
  }
}

void Adapter::deriveProfile() {
  Profile p = c_.base;
  const bool probed = have_probe_;
  float conservative = 1.0f;
  if (terrain_ >= 0 && terrain_ < c_.n_terr) {
    const TerrainRow &r = c_.terr[terrain_];
    p.speed_cap *= r.speed_frac;
    p.accel *= r.accel_frac;
    p.kp *= r.kp_frac;
  } else if (probed && c_.probe_enabled) {
    conservative = c_.conservative;
  }
  float f = conservative;
  if (faults_ & FT_LOW_BATT) f *= c_.d_low_batt;
  if (faults_ & FT_WEAK_BATT) f *= c_.d_weak_batt;
  if (faults_ & (FT_DRAG_L | FT_DRAG_R | FT_DRAG_BOTH)) f *= c_.d_drag;
  if (faults_ & (FT_BUMPY_L | FT_BUMPY_R)) f *= c_.d_bumpy;
  if (faults_ & (FT_TILT | FT_YAW_TRIM)) f *= c_.d_trim;
  if (faults_ & FT_UNKNOWN) f *= c_.d_unknown;
  f = f < c_.d_floor ? c_.d_floor : f;
  p.speed_cap *= f;
  p.accel *= f;
  p.duty_cap *= oc_scale_;
  prof_ = p;
}

float Adapter::ff(int w, float wref) const {
  const float a = fabsf(wref);
  if (a < 0.3f) return 0.0f;
  const float vb = vb_ < 6.0f ? 6.0f : vb_;
  const float u = a / (g_[w] * c_.k0[w]) + c_.u0[w];
  return sgn(wref) * u / vb;
}

void Adapter::updateBattery(const Inputs &in) {
  const float a = in.dt / (0.15f + in.dt);
  if (!bat_init_) { i_lp_ = in.i_src[0] + in.i_src[1]; v_lp_ = 0.5f * (in.vbus[0] + in.vbus[1]); bat_init_ = true; }
  i_lp_ += a * ((in.i_src[0] + in.i_src[1]) - i_lp_);
  v_lp_ += a * (0.5f * (in.vbus[0] + in.vbus[1]) - v_lp_);
  const float I = i_lp_;
  const float V = v_lp_;
  const double lam = 1.0 - (double)in.dt / 20.0;
  sw_ = lam * sw_ + 1.0;
  sv_ = lam * sv_ + V;
  si_ = lam * si_ + I;
  sii_ = lam * sii_ + (double)I * I;
  siv_ = lam * siv_ + (double)I * V;
  if (sw_ < 200.0) return;
  const double mV = sv_ / sw_, mI = si_ / sw_;
  const double varI = sii_ / sw_ - mI * mI;
  if (varI > 0.03 * 0.03) {
    const double cov = siv_ / sw_ - mI * mV;
    const float r = clampf((float)(-cov / varI), 0.0f, 6.0f);
    rint_ += 0.05f * (r - rint_);
  }
  voc_ = (float)(mV + rint_ * mI);
}

void Adapter::updateGain(const Inputs &in, int w) {
  const float d = in.duty_applied[w];
  if (!c_.adapt_ff || fabsf(d) < 0.15f || settle_t_ < 0.5f) return;
  if (in.omega[w] * d <= 0 || fabsf(in.omega[w]) < 3.0f) return;
  const float vb = in.vbus[w] < 6.0f ? 6.0f : in.vbus[w];
  const float pred = c_.k0[w] * (fabsf(d) * vb - c_.u0[w]);
  if (pred < 1.0f) return;
  g_[w] += 0.03f * (fabsf(in.omega[w]) - g_[w] * pred) * pred / (pred * pred + 1.0f);
  g_[w] = clampf(g_[w], 0.2f, 1.5f);
}

void Adapter::onProbeResult(const ProbeResult &r) {
  if (mode_ == MODE_OFF) return;
  if (mode_ == MODE_ACTIVE && state_ != ST_PROBE) return;
  if (r.terrain >= 0 && r.terrain < MAX_TERR) win_p_[r.terrain] += r.conf;
  n_win_++;
  if (r.anomaly) win_anom_++;
  if (r.z_tilt > win_ztilt_) win_ztilt_ = r.z_tilt;
  if (r.z_rot_l > win_zl_) win_zl_ = r.z_rot_l;
  if (r.z_rot_r > win_zr_) win_zr_ = r.z_rot_r;
  if (n_win_ >= c_.probe_windows) decide();
}

void Adapter::decide() {
  int k = 0;
  for (int i = 1; i < MAX_TERR; i++) if (win_p_[i] > win_p_[k]) k = i;
  const float conf = win_p_[k] / (float)n_win_;
  conf_ = conf;
  const int prev_terrain = terrain_;
  const int cand = (conf >= c_.p_min) ? k : -1;
  if (decisions_ == 0 || cand == terrain_) { terrain_ = cand; pend_terr_ = -2; }
  else if (pend_terr_ == cand) { terrain_ = cand; pend_terr_ = -2; }
  else pend_terr_ = cand;
  have_probe_ = true;
  g_probe_[0] = g_[0];
  g_probe_[1] = g_[1];
  vib_probe_ = vib_;
  since_probe_ = 0;
  uint16_t ev = 0;
  float ge[2] = {c_.g_exp_default, c_.g_exp_default};
  if (terrain_ >= 0 && terrain_ < c_.n_terr) { ge[0] = c_.terr[terrain_].g_exp[0]; ge[1] = c_.terr[terrain_].g_exp[1]; }
  const float dl = g_[0] / ge[0], dr = g_[1] / ge[1];
  const float lo = 1.0f - c_.g_tol, ok = 1.0f - 0.5f * c_.g_tol;
  if (dl < lo && dr < lo) ev |= FT_DRAG_BOTH;
  else if (dl < lo && dr >= ok) ev |= FT_DRAG_L;
  else if (dr < lo && dl >= ok) ev |= FT_DRAG_R;
  if (win_ztilt_ > c_.z_flag) ev |= FT_TILT;
  if (win_zl_ > c_.z_flag && win_zl_ > 1.3f * win_zr_) ev |= FT_BUMPY_L;
  if (win_zr_ > c_.z_flag && win_zr_ > 1.3f * win_zl_) ev |= FT_BUMPY_R;
  if (2 * win_anom_ >= n_win_ && !(ev & PROBE_BITS) && !(faults_ & (HARD_BITS | LIVE_BITS))) ev |= FT_UNKNOWN;
  {
    const uint16_t cur = (uint16_t)(faults_ & PROBE_BITS);
    if (ev == cur) { pend_valid_ = false; reprobe_req_ = false; }
    else if (pend_valid_ && ev == pend_ev_) { faults_ = (uint16_t)((faults_ & ~PROBE_BITS) | ev); pend_valid_ = false; reprobe_req_ = false; }
    else { pend_ev_ = ev; pend_valid_ = true; reprobe_req_ = true; }
  }
  if (prev_terrain != terrain_ || decisions_ == 0) { integ_[0] = integ_[1] = 0; }
  decisions_++;
  n_win_ = 0;
  memset(win_p_, 0, sizeof(win_p_));
  win_anom_ = 0;
  win_ztilt_ = win_zl_ = win_zr_ = 0;
  probe_done_ = true;
  deriveProfile();
}

bool Adapter::wantProbe() const {
  if (!c_.probe_enabled) return false;
  const float a = ref_[0], b = ref_[1];
  if (a * b <= 0 || fabsf(a) < 4.0f || fabsf(b) < 4.0f) return false;
  const float m = 0.5f * (fabsf(a) + fabsf(b));
  return fabsf(fabsf(a) - fabsf(b)) < 0.3f * m;
}

void Adapter::enterState(State s) {
  state_ = s;
  state_t_ = 0;
  if (s == ST_PROBE) {
    n_win_ = 0;
    memset(win_p_, 0, sizeof(win_p_));
    win_anom_ = 0;
    win_ztilt_ = win_zl_ = win_zr_ = 0;
    probe_done_ = false;
    integ_[0] = integ_[1] = 0;
  }
  if (s == ST_SAFE) safe_t_ = 0;
}

void Adapter::step(const Inputs &in, Outputs &out) {
  memset(&out, 0, sizeof(out));
  if (mode_ == MODE_OFF) {
    rep_.mode = MODE_OFF;
    return;
  }
  const float dt = in.dt;
  t_ += dt;
  since_probe_ += dt;
  state_t_ += dt;

  bool valid = in.valid && finite(in.omega[0]) && finite(in.omega[1]) && finite(in.i_src[0]) && finite(in.i_src[1]) &&
               finite(in.vbus[0]) && finite(in.vbus[1]) && finite(in.gz_rps) && finite(in.az_g) && finite(in.duty_applied[0]) &&
               finite(in.duty_applied[1]);
  invalid_t_ = valid ? 0.0f : invalid_t_ + dt;

  if (valid) {
    w_[0] += 0.5f * (in.omega[0] - w_[0]);
    w_[1] += 0.5f * (in.omega[1] - w_[1]);
    const float vavg = 0.5f * (in.vbus[0] + in.vbus[1]);
    vb_ += (dt / 0.1f) * (vavg - vb_);
    az_lp_ += (dt / 1.0f) * (in.az_g - az_lp_);
    vib_ += (dt / 0.5f) * (fabsf(in.az_g - az_lp_) - vib_);
    if (fabsf(w_[0]) < 0.2f && fabsf(w_[1]) < 0.2f && fabsf(in.duty_applied[0]) < 0.01f && fabsf(in.duty_applied[1]) < 0.01f)
      gz_bias_ += (dt / 1.0f) * (in.gz_rps - gz_bias_);
    updateBattery(in);
    if (fabsf(in.duty_applied[0] - last_duty_[0]) > 0.03f || fabsf(in.duty_applied[1] - last_duty_[1]) > 0.03f) settle_t_ = 0;
    else settle_t_ += dt;
    last_duty_[0] = in.duty_applied[0];
    last_duty_[1] = in.duty_applied[1];
    updateGain(in, 0);
    updateGain(in, 1);
  }

  const bool active = (mode_ == MODE_ACTIVE);
  const bool shadow = (mode_ == MODE_SHADOW);

  float ref[2];
  bool cmd = false;
  if (ref_left_s_ > 0) {
    ref_left_s_ -= dt;
    cmd = true;
    if (ref_left_s_ <= 0) { ref_[0] = ref_[1] = 0; cmd = false; }
  }
  if (shadow) { ref[0] = w_[0]; ref[1] = w_[1]; cmd = (fabsf(w_[0]) > 1.0f || fabsf(w_[1]) > 1.0f); }
  else { ref[0] = ref_[0]; ref[1] = ref_[1]; }
  const float mx = fmaxf(fabsf(ref[0]), fabsf(ref[1]));
  if (!shadow && mx > prof_.speed_cap) { const float k = prof_.speed_cap / mx; ref[0] *= k; ref[1] *= k; }
  const float da = prof_.accel * dt;
  for (int w = 0; w < 2; w++) wref_s_[w] += clampf(ref[w] - wref_s_[w], -da, da);
  if (shadow) { wref_s_[0] = ref[0]; wref_s_[1] = ref[1]; }
  if (!shadow && (fabsf(wref_s_[0] - prev_wref_[0]) > 2.0f * dt || fabsf(wref_s_[1] - prev_wref_[1]) > 2.0f * dt)) settle_t_ = 0;
  prev_wref_[0] = wref_s_[0];
  prev_wref_[1] = wref_s_[1];

  const bool moving = (mx > 1.0f) || fabsf(w_[0]) > 1.0f || fabsf(w_[1]) > 1.0f;
  moving_t_ = moving ? moving_t_ + dt : 0.0f;
  const float idle_prev = idle_t_;
  idle_t_ = (cmd || moving) ? 0.0f : idle_t_ + dt;

  if (valid) {
    for (int w = 0; w < 2; w++) {
      const float d = fabsf(in.duty_applied[w]);
      const float vb = in.vbus[w] < 6.0f ? 6.0f : in.vbus[w];
      const float exp0 = c_.k0[w] * (d * vb - c_.u0[w]);
      const bool cond = d > c_.stall_duty && fabsf(in.omega[w]) < fmaxf(c_.stall_omega_abs, c_.stall_omega_frac * exp0);
      const float du = in.duty_applied[w];
      if (fabsf(du) > 0.2f && du * in.omega[w] < -3.0f * fabsf(du)) sign_t_[w] += dt; else sign_t_[w] = 0;
      if (sign_t_[w] > 0.3f) setHard(FT_SIGN, true);
      const uint16_t bit = (w == 0) ? FT_STALL_L : FT_STALL_R;
      if (cond) { stall_t_[w] += dt; stall_ok_[w] = 0; }
      else { stall_t_[w] = 0; stall_ok_[w] += dt; }
      if (stall_t_[w] > c_.stall_time_s) setHard(bit, true);
      else if (stall_ok_[w] > 1.0f) setHard(bit, false);
    }
    float im = 0;
    for (int w = 0; w < 2; w++) {
      const float d = fmaxf(fabsf(in.duty_applied[w]), 0.2f);
      im = fmaxf(im, fabsf(in.i_src[w]) / d);
    }
    const bool sat = fabsf(in.i_src[0]) > 0.80f || fabsf(in.i_src[1]) > 0.80f;
    if (im > c_.i_motor_max_a || sat) oc_t_ += dt; else oc_t_ = 0;
    if (oc_t_ > 0.2f) {
      oc_t_ = 0;
      oc_scale_ = fmaxf(0.5f, oc_scale_ * c_.d_overcurrent);
      oc_clean_t_ = 0;
      setHard(FT_OVERCURRENT, true);
      deriveProfile();
    } else if (!(faults_ & FT_OVERCURRENT)) {
      oc_clean_t_ = 0;
    } else {
      oc_clean_t_ += dt;
      if (oc_clean_t_ > 5.0f && oc_t_ == 0) {
        oc_scale_ = fminf(1.0f, oc_scale_ / c_.d_overcurrent);
        oc_clean_t_ = 0;
        if (oc_scale_ >= 0.999f) setHard(FT_OVERCURRENT, false);
        deriveProfile();
      }
    }
    if (sw_ > 400.0) {
      if (voc_ < c_.v_cut) lowv_t_ += dt; else lowv_t_ = 0;
      const bool was = (faults_ & FT_LOW_BATT) != 0;
      if (voc_ < c_.v_low) { if (!was) { setHard(FT_LOW_BATT, true); deriveProfile(); } }
      else if (was && voc_ > c_.v_low + 0.3f) { setHard(FT_LOW_BATT, false); deriveProfile(); }
    }
  }

  if (t_ - eval_t_ >= 1.0f) {
    eval_t_ = t_;
    uint16_t ev = 0;
    if (sw_ > 400.0 && rint_ > c_.rint_ref * c_.rint_factor) ev |= FT_WEAK_BATT;
    if (fabsf(yaw_trim_) > c_.trim_flag) ev |= FT_YAW_TRIM;
    const uint16_t before = faults_;
    evalSoft(ev, LIVE_BITS);
    if (before != faults_) deriveProfile();
  }

  bool coast = false;
  if (!valid && invalid_t_ > 0.1f && active && state_ != ST_LOCKOUT) { if (state_ != ST_SAFE) enterState(ST_SAFE); }
  if (shadow) {
    state_ = moving ? ST_RUN : ST_IDLE;
  } else if (active) {
    switch (state_) {
      case ST_IDLE:
        if (cmd && mx > 1.0f) enterState((wantProbe() && (idle_prev >= 1.0f || !have_probe_) && since_probe_ > c_.reprobe_min_s) ? ST_PROBE : ST_RUN);
        break;
      case ST_PROBE:
        if (!cmd) enterState(ST_IDLE);
        else if (probe_done_) enterState(ST_RUN);
        else if (state_t_ > c_.probe_timeout_s) {
          have_probe_ = true;
          terrain_ = -1;
          since_probe_ = 0;
          deriveProfile();
          enterState(ST_RUN);
        }
        break;
      case ST_RUN:
        if (!cmd && fabsf(wref_s_[0]) < 0.3f && fabsf(wref_s_[1]) < 0.3f && fabsf(w_[0]) < 0.5f && fabsf(w_[1]) < 0.5f) enterState(ST_IDLE);
        else if (cmd && c_.probe_enabled && since_probe_ > c_.reprobe_min_s && wantProbe()) {
          bool trig = false;
          for (int w = 0; w < 2; w++) if (fabsf(g_[w] / g_probe_[w] - 1.0f) > c_.g_change) trig = true;
          drift_t_ = trig ? drift_t_ + dt : 0.0f;
          const float vr = vib_probe_ > 0.005f ? vib_ / vib_probe_ : 1.0f;
          vib_t_ = (vr < c_.vib_lo || vr > c_.vib_hi) ? vib_t_ + dt : 0.0f;
          if (drift_t_ > 1.0f || vib_t_ > 1.0f || reprobe_req_ || (c_.reprobe_period_s > 0 && since_probe_ > c_.reprobe_period_s) ||
              ((faults_ & PROBE_BITS) && since_probe_ > c_.verify_period_s)) { drift_t_ = vib_t_ = 0; enterState(ST_PROBE); }
        }
        break;
      case ST_SAFE:
        safe_t_ += dt;
        if (safe_t_ >= c_.safe_backoff_s && !((faults_ & FT_LOW_BATT) && voc_ < c_.v_resume)) {
          if (++retries_ > c_.max_retries) { enterState(ST_LOCKOUT); }
          else { stall_t_[0] = stall_t_[1] = 0; setHard(FT_STALL_L | FT_STALL_R, false); integ_[0] = integ_[1] = 0; enterState(ST_IDLE); }
        }
        break;
      case ST_LOCKOUT:
        break;
    }
    if ((faults_ & FT_SIGN) && state_ != ST_LOCKOUT) enterState(ST_LOCKOUT);
    if (state_ == ST_RUN || state_ == ST_PROBE) {
      const bool stalled = (faults_ & (FT_STALL_L | FT_STALL_R)) != 0;
      if (stalled || (lowv_t_ > 1.0f)) enterState(ST_SAFE);
    }
    if (state_ == ST_RUN && retries_ > 0 && moving_t_ > 10.0f) retries_ = 0;
  }
  coast = (state_ == ST_SAFE || state_ == ST_LOCKOUT);

  float duty[2] = {0, 0};
  float wc[2] = {wref_s_[0], wref_s_[1]};
  const bool run_ctrl = (state_ == ST_RUN || shadow);
  if (run_ctrl && valid) {
    float dyaw = 0;
    if (active && c_.heading_hold && fabsf(wc[0]) > 3.0f && fabsf(wc[1]) > 3.0f) {
      const float yaw_ref = (wc[1] - wc[0]) * c_.wheel_radius_m / c_.track_m;
      const float yaw_meas = c_.gz_sign * (in.gz_rps - gz_bias_);
      const float e_w = (yaw_ref - yaw_meas) * c_.track_m / c_.wheel_radius_m;
      const float lim = 0.2f * 0.5f * (fabsf(wc[0]) + fabsf(wc[1])) + 0.5f;
      yaw_i_ = clampf(yaw_i_ + 0.8f * e_w * dt, -lim, lim);
      dyaw = clampf(0.3f * e_w + yaw_i_, -lim, lim);
      yaw_trim_ += 0.02f * (yaw_i_ - yaw_trim_);
    } else {
      yaw_i_ *= (1.0f - 0.5f * dt);
      yaw_trim_ += 0.02f * (yaw_i_ - yaw_trim_);
    }
    wc[0] -= 0.5f * dyaw;
    wc[1] += 0.5f * dyaw;
    for (int w = 0; w < 2; w++) {
      if (fabsf(wc[w]) < 0.3f && fabsf(w_[w]) < 0.5f) { duty[w] = 0; integ_[w] = 0; continue; }
      const float err = wc[w] - w_[w];
      const float kp = prof_.kp * clampf(1.0f / g_[w], 0.7f, 2.0f);
      const float u_ff = ff(w, wc[w]);
      const bool ramping_ref = fabsf(ref[w] - wref_s_[w]) > 0.5f;
      float integ = ramping_ref ? integ_[w] : clampf(integ_[w] + prof_.ki * err * dt, -0.3f, 0.3f);
      float u = u_ff + kp * err + integ;
      if (fabsf(u) > prof_.duty_cap) {
        u = sgn(u) * prof_.duty_cap;
        if ((u > 0) == (err > 0)) integ = integ_[w];
      }
      integ_[w] = integ;
      duty[w] = u;
    }
  }
  out.duty_would[0] = duty[0];
  out.duty_would[1] = duty[1];

  if (active && state_ != ST_PROBE && !coast) {
    const bool ramping = cmd || fabsf(wref_s_[0]) > 0.3f || fabsf(wref_s_[1]) > 0.3f || fabsf(w_[0]) > 0.5f || fabsf(w_[1]) > 0.5f;
    out.drive = ramping && state_ == ST_RUN;
    out.duty[0] = duty[0];
    out.duty[1] = duty[1];
  }
  if (active && state_ == ST_PROBE) {
    const float s = sgn(ref_[0]);
    out.drive = true;
    out.duty[0] = out.duty[1] = s * c_.probe_duty;
  }
  if (active && coast) { out.drive = true; out.coast = true; }
  if (!valid && active) { out.drive = true; out.coast = true; }

  rep_.mode = (uint8_t)mode_;
  rep_.state = (uint8_t)state_;
  rep_.terrain = (int8_t)terrain_;
  rep_.conf_pct = (uint8_t)clampf(conf_ * 100.0f, 0.0f, 100.0f);
  rep_.faults = faults_;
  rep_.g[0] = g_[0];
  rep_.g[1] = g_[1];
  rep_.rint = rint_;
  rep_.voc = voc_;
  rep_.yaw_trim = yaw_trim_;
  rep_.speed_cap = prof_.speed_cap;
  rep_.decisions = decisions_;
}
}
