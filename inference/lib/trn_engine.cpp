#include "trn_engine.h"

#include <math.h>
#include <string.h>

#if !__has_include("model_data.h")
#error "Thieu model_data.h: chay python tools/export_model.py truoc"
#endif
#include "model_data.h"

namespace trn {
static inline float rcos(float x) { return cosf(x); }
static inline double rcos(double x) { return cos(x); }
static inline float rsin(float x) { return sinf(x); }
static inline double rsin(double x) { return sin(x); }
static inline float rsqrt_(float x) { return sqrtf(x); }
static inline double rsqrt_(double x) { return sqrt(x); }
static inline float rlog10(float x) { return log10f(x); }
static inline double rlog10(double x) { return log10(x); }
static inline float rtanh(float x) { return tanhf(x); }
static inline double rtanh(double x) { return tanh(x); }
static const double PI_ = 3.14159265358979323846;

static real_t g_cosT[NFFT / 2], g_sinT[NFFT / 2];
static uint16_t g_rev[NFFT];
static bool g_tw_init = false;

static void initTables() {
  if (g_tw_init) return;
  for (int k = 0; k < NFFT / 2; k++) {
    g_cosT[k] = (real_t)cos(2.0 * PI_ * k / NFFT);
    g_sinT[k] = (real_t)-sin(2.0 * PI_ * k / NFFT);
  }
  int bits = 0;
  while ((1 << bits) < NFFT) bits++;
  for (int i = 0; i < NFFT; i++) {
    int r = 0;
    for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
    g_rev[i] = (uint16_t)r;
  }
  g_tw_init = true;
}

void Engine::reset() {
  initTables();
  n_imu_ = 0; n_slow_ = 0; pending_a_ = 0;
  run_id_ = run_pos_ = gap_fwd_ = dropped_windows_ = n_windows_ = prev_a_ = prev_run_ = 0;
  consec_a3_ = consec_a4_ = 0;
  cusum_s_ = 0.0; new_session_ = false;
  last_pl_ = last_pr_ = 0;
  pending_ = false;
  prev_over_a3_ = prev_over_a4_ = prev_valid_ = false;
  have_hold_ = false;
  memset(rej_, 0, sizeof(rej_));
}

const char *Engine::terrainName(int k) { return (k >= 0 && k < trnmodel::N_CLASS) ? trnmodel::CLASS_NAME[k] : "?"; }
int Engine::numClasses() { return trnmodel::N_CLASS; }

void Engine::pushImu(uint32_t t_us, int16_t ax, int16_t ay, int16_t az, int16_t gx, int16_t gy, int16_t gz) {
  ImuSample &s = imu_[n_imu_ & (IMU_RING - 1)];
  s.t = t_us;
  s.v[0] = ax; s.v[1] = ay; s.v[2] = az; s.v[3] = gx; s.v[4] = gy; s.v[5] = gz;
  n_imu_ = n_imu_ + 1;
}

void Engine::pushSlow(uint32_t t_us, int32_t enc_l, int32_t enc_r, int16_t shunt_l, int16_t shunt_r, uint16_t vbus_l, uint16_t vbus_r,
                      int16_t pwm_l, int16_t pwm_r, uint8_t flags) {
  const uint32_t n = n_slow_;
  SlowSample &s = slow_[n & (SLOW_RING - 1)];
  const bool newrun = (n == 0) || pwm_l != last_pl_ || pwm_r != last_pr_;
  if (newrun) { run_id_++; run_pos_ = 0; } else { run_pos_++; }
  last_pl_ = pwm_l; last_pr_ = pwm_r;
  const double i_scale = (double)trnmodel::SHUNT_LSB_NV * 1e-9 / (double)trnmodel::SHUNT_OHM;
  const double v_scale = (double)trnmodel::BUS_LSB_UV * 1e-6;
  s.t = t_us; s.pos = run_pos_; s.run = run_id_;
  s.enc_l = enc_l; s.enc_r = enc_r;
  s.i_l = (real_t)((double)shunt_l * i_scale); s.i_r = (real_t)((double)shunt_r * i_scale);
  s.v_l = (real_t)((double)vbus_l * v_scale); s.v_r = (real_t)((double)vbus_r * v_scale);
  s.pwm_l = pwm_l; s.pwm_r = pwm_r;
  s.bad = (flags & 1) ? 1 : 0;
  if (s.v_l < (real_t)5.0 || s.v_l > (real_t)14.0 || s.v_r < (real_t)5.0 || s.v_r > (real_t)14.0) s.bad = 1;
  if (s.bad) {
    if (have_hold_) { s.i_l = hold_[0]; s.i_r = hold_[1]; s.v_l = hold_[2]; s.v_r = hold_[3]; }
  } else {
    hold_[0] = s.i_l; hold_[1] = s.i_r; hold_[2] = s.v_l; hold_[3] = s.v_r;
    have_hold_ = true;
  }
  if (n > 0 && (uint32_t)(t_us - S(n - 1).t) > SLOW_GAP_US) {
    for (uint32_t k = 1; k <= 12 && k <= n; k++) slow_[(n - k) & (SLOW_RING - 1)].bad = 1;
    s.bad = 1;
    gap_fwd_ = 10;
  } else if (gap_fwd_ > 0) {
    s.bad = 1;
    gap_fwd_--;
  }
  n_slow_ = n + 1;
  if (n >= (uint32_t)(WIN + HALF - 1)) {
    const uint32_t a = n - (WIN + HALF - 1);
    const SlowSample &sa = S(a);
    if (sa.pos >= (uint32_t)SETTLE && ((sa.pos - SETTLE) % STRIDE) == 0 && S(a + WIN - 1).run == sa.run) {
      const bool coast = sa.pwm_l == 32767 || sa.pwm_r == 32767;
      const double dl = fabs((double)sa.pwm_l / 255.0), dr = fabs((double)sa.pwm_r / 255.0);
      if (!coast && dl >= 0.2 && dr >= 0.2) {
        if (pending_) dropped_windows_++;
        pending_a_ = a;
        __sync_synchronize();
        pending_ = true;
      }
    }
  }
}

void Engine::fft() {
  for (int i = 0; i < NFFT; i++) {
    int j = g_rev[i];
    if (j > i) { real_t t = re_[i]; re_[i] = re_[j]; re_[j] = t; t = im_[i]; im_[i] = im_[j]; im_[j] = t; }
  }
  for (int len = 2; len <= NFFT; len <<= 1) {
    const int half = len >> 1, step = NFFT / len;
    for (int i = 0; i < NFFT; i += len) {
      for (int k = 0; k < half; k++) {
        const real_t wr = g_cosT[k * step], wi = g_sinT[k * step];
        const int a = i + k, b = a + half;
        const real_t xr = re_[b] * wr - im_[b] * wi, xi = re_[b] * wi + im_[b] * wr;
        re_[b] = re_[a] - xr; im_[b] = im_[a] - xi;
        re_[a] += xr; im_[a] += xi;
      }
    }
  }
}

void Engine::computeFeatures(uint32_t a, uint32_t i0, int n, real_t *f) {
  for (int i = 0; i < N_FEAT; i++) f[i] = 0;
  const real_t aL = (real_t)trnmodel::ACCEL_LSB_PER_G, gL = (real_t)trnmodel::GYRO_LSB_PER_DPS;
  real_t Sw = 0, Sw2 = 0;
  for (int i = 0; i < n; i++) {
    w_[i] = (real_t)0.5 - (real_t)0.5 * rcos((real_t)(2.0 * PI_) * (real_t)i / (real_t)(n - 1));
    Sw += w_[i]; Sw2 += w_[i] * w_[i];
  }
  real_t mean[6], sd[6], kurt_az = 0, az_min = 0, az_max = 0;
  for (int c = 0; c < 6; c++) {
    const real_t L = c < 3 ? aL : gL;
    real_t m = 0;
    for (int i = 0; i < n; i++) m += (real_t)I(i0 + i).v[c] / L;
    m /= n;
    real_t m2 = 0, m4 = 0, mn = 1e30, mx = -1e30;
    for (int i = 0; i < n; i++) {
      const real_t x = (real_t)I(i0 + i).v[c] / L, d = x - m;
      m2 += d * d; m4 += d * d * d * d;
      if (x < mn) mn = x;
      if (x > mx) mx = x;
    }
    m2 /= n; m4 /= n;
    mean[c] = m; sd[c] = rsqrt_(m2);
    if (c == 2) { kurt_az = (m2 > (real_t)1e-12) ? m4 / (m2 * m2) - (real_t)3 : (real_t)0; az_min = mn; az_max = mx; }
  }
  f[F_ACC_MEAN_X] = mean[0]; f[F_ACC_MEAN_Y] = mean[1]; f[F_ACC_MEAN_Z] = mean[2];
  f[F_ACC_STD_X] = sd[0]; f[F_ACC_STD_Y] = sd[1]; f[F_ACC_STD_Z] = sd[2];
  f[F_GYR_STD_X] = sd[3]; f[F_GYR_STD_Y] = sd[4]; f[F_GYR_STD_Z] = sd[5]; f[F_GYR_MEAN_Z] = mean[5];
  f[F_AZ_KURT] = kurt_az; f[F_AZ_P2P] = az_max - az_min;
  static const int EDGE[6] = {2, 8, 20, 51, 102, 205};
  for (int pass = 0; pass < 2; pass++) {
    const int ch = pass == 0 ? 2 : 0;
    for (int i = 0; i < NFFT; i++) { re_[i] = 0; im_[i] = 0; }
    for (int i = 0; i < n; i++) re_[i] = ((real_t)I(i0 + i).v[ch] / aL - mean[ch]) * w_[i];
    fft();
    real_t P[NFFT / 2 + 1];
    for (int k = 0; k <= NFFT / 2; k++) P[k] = re_[k] * re_[k] + im_[k] * im_[k];
    for (int b = 0; b < 5; b++) {
      real_t acc = 0;
      for (int k = EDGE[b]; k < EDGE[b + 1]; k++) acc += P[k];
      const real_t bp = (real_t)2 * acc / ((real_t)NFFT * Sw2);
      f[(pass == 0 ? F_AZ_BAND0 : F_AX_BAND0) + b] = rlog10(bp + (real_t)1e-10);
    }
    if (pass == 0) {
      real_t num = 0, den = 0;
      for (int k = EDGE[0]; k < EDGE[5]; k++) { num += (real_t)k * (real_t)(1000.0 / NFFT) * P[k]; den += P[k]; }
      f[F_AZ_CENTROID] = num / (den > (real_t)1e-30 ? den : (real_t)1e-30);
    }
  }
  const SlowSample &sa = S(a);
  const double duty[2] = {(double)sa.pwm_l / 255.0, (double)sa.pwm_r / 255.0};
  real_t omega_mean[2], tq_mean[2], tq_std[2], e_mean[2], i_mean[2], v_mean[2];
  for (int w = 0; w < 2; w++) {
    const trnmodel::Wheel &W = trnmodel::WHEEL[w];
    const int32_t ref = w == 0 ? S(a - HALF).enc_l : S(a - HALF).enc_r;
    const real_t kth = (real_t)(W.enc_sign * 2.0 * PI_ / trnmodel::CPR);
    const real_t d = (real_t)duty[w];
    const real_t sgn = d > 0 ? (real_t)1 : (d < 0 ? (real_t)-1 : (real_t)0);
    real_t om_sum = 0, tq_sum = 0, e_sum = 0, i_sum = 0, v_sum = 0;
    for (int k = 0; k < WIN; k++) {
      real_t om = 0, al = 0;
      for (int m = 0; m < SG_WIN; m++) {
        const SlowSample &q = S(a + k - HALF + m);
        const real_t th = (real_t)((w == 0 ? q.enc_l : q.enc_r) - ref) * kth;
        om += (real_t)trnmodel::SG1[m] * th;
        al += (real_t)trnmodel::SG2[m] * th;
      }
      const SlowSample &q0 = S(a + k);
      const real_t i = w == 0 ? q0.i_l : q0.i_r, v = w == 0 ? q0.v_l : q0.v_r;
      const real_t im = (i - (real_t)W.I0) / d;
      const real_t tau = ((real_t)W.Ke * im - (real_t)W.J * al - (real_t)W.b * om - (real_t)W.tc * rtanh((real_t)5 * om)) * sgn;
      const real_t pred = (d * d * v - (real_t)W.Ke * d * om - (real_t)W.Vbr * (d < 0 ? -d : d)) / (real_t)W.R + (real_t)W.I0;
      tq_[w][k] = tau * (real_t)1e3;
      om_sum += om; tq_sum += tau * (real_t)1e3; e_sum += (i - pred) * (real_t)1e3; i_sum += i; v_sum += v;
    }
    omega_mean[w] = om_sum / WIN; tq_mean[w] = tq_sum / WIN; e_mean[w] = e_sum / WIN; i_mean[w] = i_sum / WIN; v_mean[w] = v_sum / WIN;
    real_t var = 0;
    for (int k = 0; k < WIN; k++) { const real_t dd = tq_[w][k] - tq_mean[w]; var += dd * dd; }
    tq_std[w] = rsqrt_(var / WIN);
  }
  real_t hs[WIN], hsum = 0;
  for (int k = 0; k < WIN; k++) { hs[k] = (real_t)0.5 - (real_t)0.5 * rcos((real_t)(2.0 * PI_) * (real_t)k / (real_t)(WIN - 1)); hsum += hs[k]; }
  for (int w = 0; w < 2; w++) {
    const real_t frot = (omega_mean[w] < 0 ? -omega_mean[w] : omega_mean[w]) / (real_t)(2.0 * PI_);
    real_t zr = 0, zi = 0;
    for (int i = 0; i < n; i++) {
      const real_t ang = (real_t)(2.0 * PI_) * frot * (real_t)i / (real_t)1000.0;
      const real_t x = ((real_t)I(i0 + i).v[2] / aL - mean[2]) * w_[i];
      zr += x * rcos(ang); zi -= x * rsin(ang);
    }
    f[F_AZ_ROT_L + w] = (real_t)2 * rsqrt_(zr * zr + zi * zi) / Sw;
    zr = zi = 0;
    for (int k = 0; k < WIN; k++) {
      const real_t ang = (real_t)(2.0 * PI_) * frot * (real_t)k / (real_t)200.0;
      const real_t x = (tq_[w][k] - tq_mean[w]) * hs[k];
      zr += x * rcos(ang); zi -= x * rsin(ang);
    }
    f[F_TQ_ROT_L + w] = (real_t)2 * rsqrt_(zr * zr + zi * zi) / hsum;
  }
  f[F_TQ_MEAN_L] = tq_mean[0]; f[F_TQ_MEAN_R] = tq_mean[1]; f[F_TQ_ASYM] = tq_mean[0] - tq_mean[1];
  f[F_TQ_STD_L] = tq_std[0]; f[F_TQ_STD_R] = tq_std[1]; f[F_E_L] = e_mean[0]; f[F_E_R] = e_mean[1];
  f[F_OMEGA_L] = omega_mean[0]; f[F_OMEGA_R] = omega_mean[1];
  f[F_DUTY_L] = (real_t)duty[0]; f[F_DUTY_R] = (real_t)duty[1];
  f[F_I_L] = i_mean[0]; f[F_I_R] = i_mean[1];
  f[F_VBUS] = (real_t)0.5 * (v_mean[0] + v_mean[1]);
  f[F_YAW_SLIP] = (real_t)(mean[5] * PI_ / 180.0) - (real_t)trnmodel::GZ_SIGN * (real_t)trnmodel::WHEEL_RADIUS * (omega_mean[1] - omega_mean[0]) / (real_t)trnmodel::TRACK;
}

static void forestPredict(const real_t *f, float *prob) {
  const int K = trnmodel::N_CLASS;
  for (int k = 0; k < K; k++) prob[k] = 0;
  for (int t = 0; t < trnmodel::N_TREES; t++) {
    int node = trnmodel::RF_ROOT[t];
    while (trnmodel::RF_FEAT[node] >= 0) {
      const float x = (float)f[trnmodel::RF_FEAT[node]];
      node = (x <= trnmodel::RF_THR[node]) ? trnmodel::RF_LEFT[node] : trnmodel::RF_RIGHT[node];
    }
    const float *lp = &trnmodel::RF_LEAF[trnmodel::RF_LEFT[node] * K];
    for (int k = 0; k < K; k++) prob[k] += lp[k];
  }
  for (int k = 0; k < K; k++) prob[k] /= trnmodel::N_TREES;
}

static real_t scoreA3(const real_t *f, int g) {
  const int NF = trnmodel::N_COND_FEAT;
  const double dl = (double)f[F_DUTY_L], dr = (double)f[F_DUTY_R];
  const double c[7] = {1.0, dl, dr, fabs(dl), fabs(dr), fabs(dl + dr), fabs(dl - dr)};
  real_t z2[trnmodel::N_COND_FEAT];
  for (int j = 0; j < NF; j++) {
    const double *b = &trnmodel::COND_BETA[(g * NF + j) * 7];
    double mu = 0;
    for (int m = 0; m < 7; m++) mu += c[m] * b[m];
    const double z = ((double)f[trnmodel::COND_FEAT_IDX[j]] - mu) / trnmodel::COND_SIGMA[g * NF + j];
    const double zz = z * z;
    z2[j] = (real_t)(zz < 64.0 ? zz : 64.0);
  }
  const int K = NF < 5 ? NF : 5;
  real_t acc = 0;
  for (int r = 0; r < K; r++) {
    int bi = 0;
    for (int j = 1; j < NF; j++) if (z2[j] > z2[bi]) bi = j;
    acc += z2[bi]; z2[bi] = -1;
  }
  return acc / K;
}

static float condAbsZ(const real_t *f, int g, int feat) {
  const int NF = trnmodel::N_COND_FEAT;
  const double dl = (double)f[F_DUTY_L], dr = (double)f[F_DUTY_R];
  const double c[7] = {1.0, dl, dr, fabs(dl), fabs(dr), fabs(dl + dr), fabs(dl - dr)};
  for (int j = 0; j < NF; j++) {
    if (trnmodel::COND_FEAT_IDX[j] != feat) continue;
    const double *b = &trnmodel::COND_BETA[(g * NF + j) * 7];
    double mu = 0;
    for (int m = 0; m < 7; m++) mu += c[m] * b[m];
    const double z = fabs(((double)f[feat] - mu) / trnmodel::COND_SIGMA[g * NF + j]);
    return (float)(z < 8.0 ? z : 8.0);
  }
  return 0.0f;
}

static real_t scoreA0(const real_t *f) {
  const real_t x[6] = {f[F_TQ_MEAN_L], f[F_TQ_MEAN_R], f[F_TQ_ASYM], f[F_E_L], f[F_E_R], f[F_E_L] - f[F_E_R]};
  real_t m = 0;
  for (int j = 0; j < 6; j++) {
    real_t z = (x[j] - (real_t)trnmodel::A0_MU[j]) / (real_t)trnmodel::A0_SIG[j];
    if (z < 0) z = -z;
    if (z > m) m = z;
  }
  return m;
}

static double cusumStep(double s, float score_a3) {
  double u = (double)score_a3 / trnmodel::THR_A3;
  if (u > trnmodel::CUSUM_UCAP) u = trnmodel::CUSUM_UCAP;
  s += u - trnmodel::CUSUM_K;
  return s < 0.0 ? 0.0 : s;
}

bool Engine::evaluate(Result &out) {
  if (!pending_) return false;
  __sync_synchronize();
  const uint32_t a = pending_a_;
  pending_ = false;
  if (n_slow_ - a > (uint32_t)(SLOW_RING - 16)) { rej_[REJ_LAG]++; return false; }
  int bad = 0;
  for (int k = 0; k < WIN; k++) bad += S(a + k).bad;
  if (bad > WIN / 20) { rej_[REJ_BAD_SLOW]++; return false; }
  const uint32_t t0 = S(a).t;
  uint32_t oldest = n_imu_ > (uint32_t)IMU_RING ? n_imu_ - IMU_RING : 0;
  uint32_t hi = n_imu_;
  while (hi > oldest && (int32_t)(I(hi - 1).t - t0) >= 1000000) hi--;
  uint32_t lo = hi;
  while (lo > oldest && (int32_t)(I(lo - 1).t - t0) >= 0) lo--;
  const int n = (int)(hi - lo);
  if (n < IMU_N_MIN || n > IMU_N_MAX) { rej_[REJ_IMU_COUNT]++; return false; }
  for (uint32_t k = lo; k + 1 < hi; k++) {
    if ((uint32_t)(I(k + 1).t - I(k).t) > IMU_GAP_US) { rej_[REJ_IMU_GAP]++; return false; }
  }
  const uint32_t tA = trn_micros ? trn_micros() : 0;
  computeFeatures(a, lo, n, out.feat);
  const uint32_t tB = trn_micros ? trn_micros() : 0;
  forestPredict(out.feat, out.prob);
  const uint32_t tC = trn_micros ? trn_micros() : 0;
  int g = 0;
  for (int k = 1; k < trnmodel::N_CLASS; k++) if (out.prob[k] > out.prob[g]) g = k;
  out.terrain = g;
  out.score_a3 = (float)scoreA3(out.feat, g);
  out.score_a0 = (float)scoreA0(out.feat);
  {
    const float zx = condAbsZ(out.feat, g, F_ACC_MEAN_X), zy = condAbsZ(out.feat, g, F_ACC_MEAN_Y);
    out.z_tilt = zx > zy ? zx : zy;
    out.z_rot_l = condAbsZ(out.feat, g, F_AZ_ROT_L);
    out.z_rot_r = condAbsZ(out.feat, g, F_AZ_ROT_R);
  }
  const float r3 = out.score_a3 / (float)trnmodel::THR_A3, r0 = out.score_a0 / (float)trnmodel::THR_A0;
  out.score_a4 = r3 > r0 ? r3 : r0;
  out.us_features = tB - tA; out.us_forest = tC - tB; out.us_score = (trn_micros ? trn_micros() : 0) - tC;
  out.over_a3 = out.score_a3 > (float)trnmodel::THR_A3;
  out.over_a4 = out.score_a4 > (float)trnmodel::THR_A4;
  const bool contiguous = prev_valid_ && prev_run_ == S(a).run && (a - prev_a_) == (uint32_t)STRIDE;
  consec_a3_ = out.over_a3 ? ((contiguous && prev_over_a3_) ? consec_a3_ + 1 : 1) : 0;
  consec_a4_ = out.over_a4 ? ((contiguous && prev_over_a4_) ? consec_a4_ + 1 : 1) : 0;
  out.alarm_a3 = consec_a3_ >= 2;
  out.alarm_a4 = consec_a4_ >= 2;
  {
    if (new_session_) { cusum_s_ = 0.0; new_session_ = false; }
    cusum_s_ = cusumStep(cusum_s_, out.score_a3);
    out.cusum = (float)cusum_s_;
    out.alarm_cusum = cusum_s_ > trnmodel::CUSUM_H;
    out.warn_cusum = cusum_s_ > trnmodel::CUSUM_HW;
  }
  prev_valid_ = true; prev_a_ = a; prev_run_ = S(a).run; prev_over_a3_ = out.over_a3; prev_over_a4_ = out.over_a4;
  out.slow_index = a;
  n_windows_++;
  return true;
}
}
