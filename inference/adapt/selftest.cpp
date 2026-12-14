#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <random>
#include "trn_adapt.h"

using namespace trn_adapt;

static int g_fail = 0, g_pass = 0;
static double g_max_duty = 0;
#define CHECK(cond, ...) do { if (cond) { g_pass++; } else { g_fail++; printf("  FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

struct Wheel {
  double R = 9.3, Ke = 0.37, J = 0.0012, b = 0.0006, tc = 0.012;
  double load_b = 0, load_tc = 0;
  bool blocked = false;
  double cpr_true = 897.6;
  double w = 0, theta = 0;
};

struct Plant {
  Wheel L, R;
  double voc = 12.2, rint = 1.0, gyro_bias = 0.0001, vb = 12.0;
  double ref_cpr = 897.6;
  double Is[2] = {0, 0}, Vterm = 12.0;
  std::mt19937 rng{1};
  std::normal_distribution<double> n01{0.0, 1.0};
  long enc[2] = {0, 0};
  long enc_hist[2][5] = {};
  double r_wheel = 0.0325, track = 0.183;

  void step_mech(double duty[2], double dt) {
    Wheel *W[2] = {&L, &R};
    double v = Vterm;
    double Is_[2] = {0, 0};
    for (int it = 0; it < 3; it++) {
      for (int k = 0; k < 2; k++) {
        const double im = (duty[k] * v - W[k]->Ke * W[k]->w) / W[k]->R;
        Is_[k] = duty[k] * im;
      }
      v = voc - rint * (Is_[0] + Is_[1]);
    }
    Vterm = v;
    for (int k = 0; k < 2; k++) {
      Wheel &w = *W[k];
      Is[k] = Is_[k];
      if (w.blocked) { w.w = 0; continue; }
      const double im = (duty[k] * v - w.Ke * w.w) / w.R;
      const double T = w.Ke * im - (w.b + w.load_b) * w.w - (w.tc + w.load_tc) * tanh(5 * w.w);
      w.w += dt * T / w.J;
      w.theta += dt * w.w;
    }
  }
};

struct Result {
  double rms_err = 0, max_err = 0, yaw_bias = 0;
  double t_flag[N_FAULT_BITS];
};

struct Runner {
  Plant P;
  Adapter ad;
  Config cfg;
  double t = 0, dt = 0.005;
  double duty_prev[2] = {0, 0};
  double last_duty[2] = {0, 0};
  bool coast = false;
  float enc_sign[2] = {1, 1};
  double i_noise = 0.002;
  Outputs out{};
  double yaw_true = 0;
  double max_im = 0;
  long cnt_prev[2] = {0, 0};
  double hist_t[5];

  explicit Runner(const Config &c) : cfg(c) { ad.configure(c); for (auto &h : hist_t) h = 0; }

  Inputs sense() {
    Inputs in{};
    in.dt = (float)dt;
    Wheel *W[2] = {&P.L, &P.R};
    for (int k = 0; k < 2; k++) {
      const long n = (long)floor(W[k]->theta * W[k]->cpr_true / (2 * M_PI));
      for (int h = 4; h > 0; h--) P.enc_hist[k][h] = P.enc_hist[k][h - 1];
      P.enc_hist[k][0] = n;
      in.omega[k] = enc_sign[k] * (float)((P.enc_hist[k][0] - P.enc_hist[k][4]) / (4 * dt) * 2 * M_PI / P.ref_cpr);
      in.duty_applied[k] = (float)(coast ? 0.0 : last_duty[k]);
      in.i_src[k] = (float)(P.Is[k] + i_noise * P.n01(P.rng));
      in.vbus[k] = (float)(P.Vterm + 0.005 * P.n01(P.rng));
    }
    const double yaw_rate = (P.R.w - P.L.w) * P.r_wheel / P.track;
    in.gz_rps = (float)(yaw_rate + P.gyro_bias + 0.005 * P.n01(P.rng));
    in.az_g = (float)(1.0 + 0.01 * P.n01(P.rng));
    in.valid = true;
    return in;
  }

  void tick(double ref_l, double ref_r, double refresh = 1.0) {
    if (refresh > 0) ad.setRef((float)ref_l, (float)ref_r, (float)refresh);
    Inputs in = sense();
    ad.step(in, out);
    double d[2];
    if (out.drive) {
      coast = out.coast;
      for (int k = 0; k < 2; k++) {
        d[k] = coast ? 0.0 : (double)out.duty[k];
        last_duty[k] = d[k];
      }
    } else {
      coast = false;
      d[0] = d[1] = 0;
      last_duty[0] = last_duty[1] = 0;
    }
    for (int k = 0; k < 2; k++) if (fabs(d[k]) > g_max_duty) g_max_duty = fabs(d[k]);
    const int sub = 10;
    for (int s = 0; s < sub; s++) P.step_mech(d, dt / sub);
    yaw_true += (P.R.w - P.L.w) * P.r_wheel / P.track * dt;
    t += dt;
  }
};

static Config baseCfg() {
  Config c;
  c.probe_enabled = false;
  return c;
}

static double trueGain(Wheel w, double voc, double rint, double k0, double u0) {
  Plant P;
  P.voc = voc; P.rint = rint;
  P.L = w; P.R = w;
  double d[2] = {0.6, 0.6};
  for (int i = 0; i < 4000; i++) P.step_mech(d, 0.0005);
  const double pred = k0 * (0.6 * P.Vterm - u0);
  return P.L.w / pred;
}

static void test_tracking() {
  printf("[1] bám tốc độ (không có địa hình/sự cố)\n");
  Config c = baseCfg();
  Runner r(c);
  r.ad.setMode(MODE_ACTIVE);
  double e2 = 0, mx = 0, peak = 0;
  int n = 0;
  for (int i = 0; i < 1600; i++) {
    r.tick(15, 15);
    const double w = 0.5 * (r.P.L.w + r.P.R.w);
    if (w > peak) peak = w;
    if (r.t > 2.0) { const double e = w - 15; e2 += e * e; mx = fmax(mx, fabs(e)); n++; }
  }
  const double rms = sqrt(e2 / n);
  printf("   RMS sai số sau 2 s = %.3f rad/s, tối đa %.3f, đỉnh %.2f (ref 15)\n", rms, mx, peak);
  CHECK(rms < 0.45, "RMS %.3f", rms);
  CHECK(peak < 15 * 1.15, "vọt lố %.2f", peak);
}

static void test_robust_mc() {
  printf("[2] độ bền với sai số tham số (Monte-Carlo 40 lần, không chỉnh lại gain)\n");
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> U(0.7, 1.3);
  int bad = 0;
  double worst = 0, worst_g = 0;
  for (int m = 0; m < 40; m++) {
    Config c = baseCfg();
    Runner r(c);
    r.P.rng.seed(m + 100);
    for (Wheel *w : {&r.P.L, &r.P.R}) { w->R *= U(rng); w->Ke *= U(rng); w->J *= U(rng) * U(rng); w->b *= U(rng) * 1.5; w->tc *= U(rng) * 1.5; }
    const double kscale = U(rng);
    c.k0[0] *= kscale; c.k0[1] *= kscale;
    Runner r2(c);
    r2.P = r.P;
    r2.ad.setMode(MODE_ACTIVE);
    double e2 = 0; int n = 0;
    for (int i = 0; i < 2000; i++) {
      r2.tick(14, 14);
      if (r2.t > 4.0) { const double e = 0.5 * (r2.P.L.w + r2.P.R.w) - 14; e2 += e * e; n++; }
    }
    const double rms = sqrt(e2 / n);
    const double gt = trueGain(r2.P.L, 12.2, 1.0, c.k0[0], c.u0[0]);
    const double ge = r2.ad.report().g[0];
    worst = fmax(worst, rms);
    worst_g = fmax(worst_g, fabs(ge / gt - 1));
    if (rms > 0.8) bad++;
  }
  printf("   RMS xấu nhất = %.3f rad/s ; g ước lượng lệch thật tối đa %.1f%% ; số lần RMS > 0.8: %d/40\n", worst, 100 * worst_g, bad);
  CHECK(bad == 0, "có %d/40 lần RMS vượt 0.8", bad);
  CHECK(worst_g < 0.12, "g sai tối đa %.3f", worst_g);
}

static void test_terrain_ablation() {
  printf("[3] đổi địa hình giữa chừng (tải tăng): có / không ước lượng feedforward\n");
  double rms[2];
  for (int a = 0; a < 2; a++) {
    Config c = baseCfg();
    c.adapt_ff = (a == 0);
    Runner r(c);
    r.ad.setMode(MODE_ACTIVE);
    double e2 = 0; int n = 0;
    for (int i = 0; i < 3000; i++) {
      if (i == 800) for (Wheel *w : {&r.P.L, &r.P.R}) { w->load_b = 0.004; w->load_tc = 0.03; }
      r.tick(18, 18);
      if (r.t > 4.0 && r.t < 4.8) { const double e = 0.5 * (r.P.L.w + r.P.R.w) - 18; e2 += e * e; n++; }
    }
    rms[a] = sqrt(e2 / n);
  }
  printf("   RMS sai số 0,8 s đầu sau khi đổi: thích nghi = %.3f ; chỉ PI = %.3f rad/s\n", rms[0], rms[1]);
  CHECK(rms[0] <= rms[1] * 1.05, "thích nghi không tốt hơn PI-only: %.3f vs %.3f", rms[0], rms[1]);
}

static void test_battery_sag() {
  printf("[4] pin sụt áp 12.4 V -> 10.6 V: vòng kín có bù, so với duty cố định (hở)\n");
  Config c = baseCfg();
  Runner r(c);
  r.ad.setMode(MODE_ACTIVE);
  double w_before = 0, w_after = 0, duty_hold[2] = {0, 0};
  r.P.voc = 12.4;
  for (int i = 0; i < 1400; i++) {
    if (i == 700) { w_before = 0.5 * (r.P.L.w + r.P.R.w); duty_hold[0] = r.last_duty[0]; duty_hold[1] = r.last_duty[1]; r.P.voc = 10.6; }
    r.tick(16, 16);
  }
  w_after = 0.5 * (r.P.L.w + r.P.R.w);
  Plant P;
  P.voc = 10.6;
  double d[2] = {duty_hold[0], duty_hold[1]};
  for (int i = 0; i < 8000; i++) P.step_mech(d, 0.0005);
  const double w_open = 0.5 * (P.L.w + P.R.w);
  printf("   vòng kín: %.2f -> %.2f rad/s ; hở (cùng duty): %.2f -> %.2f\n", w_before, w_after, w_before, w_open);
  CHECK(fabs(w_after - 16) < 0.5, "tốc độ sau sụt áp = %.2f", w_after);
  CHECK(fabs(w_open - 16) > fabs(w_after - 16) + 0.5, "kiểm chứng đối chứng hở không đủ khác biệt");
}

static void test_stall() {
  printf("[5] kẹt bánh: phát hiện, thả trôi, thử lại có giới hạn, khoá\n");
  {
    Config c = baseCfg();
    Runner r(c);
    r.ad.setMode(MODE_ACTIVE);
    double t_det = -1, t_lock = -1, peak_i = 0;
    for (int i = 0; i < 4000; i++) {
      if (i == 600) r.P.R.blocked = true;
      r.tick(14, 14);
      peak_i = fmax(peak_i, fabs(r.P.Is[1]));
      if (t_det < 0 && (r.ad.faults() & FT_STALL_R)) t_det = r.t - 3.0;
      if (t_lock < 0 && r.ad.state() == ST_LOCKOUT) t_lock = r.t - 3.0;
    }
    printf("   phát hiện sau %.2f s, khoá sau %.2f s, dòng nguồn đỉnh %.2f A, trạng thái cuối = %d\n", t_det, t_lock, peak_i, (int)r.ad.state());
    CHECK(t_det > 0 && t_det < 0.8, "phát hiện chậm %.2f", t_det);
    CHECK(t_lock > 0, "không vào LOCKOUT khi kẹt kéo dài");
    CHECK(r.out.drive && r.out.coast, "sau khoá phải thả trôi");
  }
  {
    Config c = baseCfg();
    Runner r(c);
    r.ad.setMode(MODE_ACTIVE);
    double w_end = 0;
    for (int i = 0; i < 4000; i++) {
      if (i == 600) r.P.R.blocked = true;
      if (i == 800) r.P.R.blocked = false;
      r.tick(14, 14);
    }
    w_end = 0.5 * (r.P.L.w + r.P.R.w);
    printf("   kẹt 1 s rồi nhả: trạng thái cuối = %d, tốc độ = %.2f rad/s\n", (int)r.ad.state(), w_end);
    CHECK(r.ad.state() == ST_RUN && fabs(w_end - 14) < 1.0, "không phục hồi (state %d, w %.2f)", (int)r.ad.state(), w_end);
  }
}

static void test_sign_guard() {
  printf("[12] encoder đấu ngược dấu: khoá nhanh, không chạy mất kiểm soát\n");
  Config c = baseCfg();
  Runner r(c);
  r.enc_sign[0] = -1;
  r.ad.setMode(MODE_ACTIVE);
  double t_lock = -1, peak_w = 0;
  for (int i = 0; i < 1200; i++) {
    r.tick(14, 14);
    peak_w = fmax(peak_w, fmax(fabs(r.P.L.w), fabs(r.P.R.w)));
    if (t_lock < 0 && r.ad.state() == ST_LOCKOUT) t_lock = r.t;
  }
  printf("   khoá sau %.2f s, tốc độ thật đỉnh %.1f rad/s, cờ = 0x%04x, duty cuối trên lệnh coast = %d\n", t_lock, peak_w, r.ad.faults(), (int)(r.out.drive && r.out.coast));
  CHECK(t_lock > 0 && t_lock < 1.5, "không khoá khi encoder ngược dấu (%.2f)", t_lock);
  CHECK(r.ad.faults() & FT_SIGN, "thiếu cờ sensor_sign");
  CHECK(r.out.drive && r.out.coast, "sau khoá phải thả trôi");
  Runner ok(c);
  ok.ad.setMode(MODE_ACTIVE);
  for (int i = 0; i < 2400; i++) ok.tick(i < 1200 ? 14 : -14, i < 1200 ? 14 : -14);
  CHECK(!(ok.ad.faults() & FT_SIGN) && ok.ad.state() == ST_RUN, "báo nhầm sensor_sign khi đảo chiều chạy (cờ 0x%04x, state %d)", ok.ad.faults(), (int)ok.ad.state());
}

static void weak_battery_case(double i_noise, int need) {
  printf("[6] pin yếu (điện trở trong 1.0 -> 1.5 ohm), nhiễu dòng %.0f mA: ước lượng và cờ; báo giả trên pin khỏe\n", i_noise * 1000);
  auto profile = [](double t, double &a, double &b) {
    const int k = (int)(t / 3.0) % 4;
    const double v[4] = {8, 18, 12, 22};
    a = b = v[k];
    if (((int)(t / 12.0)) % 2 == 1 && k == 3) { a = 12; b = -12; }
  };
  int fa = 0;
  for (int seed = 0; seed < 12; seed++) {
    Config c = baseCfg();
    Runner r(c);
    r.P.rng.seed(seed + 300);
    r.i_noise = i_noise;
    r.ad.setMode(MODE_ACTIVE);
    for (int i = 0; i < 12000; i++) { double a, b; profile(r.t, a, b); r.tick(a, b); if (r.ad.faults() & FT_WEAK_BATT) { fa++; break; } }
  }
  printf("   pin khỏe: %d/12 lần 60 s bị báo pin yếu\n", fa);
  CHECK(fa == 0, "báo giả %d/12", fa);
  int det = 0; double tdet_sum = 0, rint_sum = 0;
  for (int seed = 0; seed < 12; seed++) {
    Config c = baseCfg();
    Runner r(c);
    r.P.rng.seed(seed + 500);
    r.i_noise = i_noise;
    r.ad.setMode(MODE_ACTIVE);
    double t_det = -1;
    for (int i = 0; i < 12000; i++) {
      if (i == 2000) r.P.rint = 1.5;
      double a, b; profile(r.t, a, b); r.tick(a, b);
      if (t_det < 0 && (r.ad.faults() & FT_WEAK_BATT)) t_det = r.t - 10.0;
    }
    rint_sum += r.ad.report().rint;
    if (t_det > 0) { det++; tdet_sum += t_det; }
  }
  printf("   pin yếu: phát hiện %d/12 lần, trung bình %.1f s sau khi đổi; điện trở trong ước lượng trung bình %.2f (thật 1.50)\n", det, det ? tdet_sum / det : -1.0, rint_sum / 12);
  CHECK(det >= need, "chỉ phát hiện %d/12 (cần %d)", det, need);
  CHECK(fabs(rint_sum / 12 - 1.5) < 0.3, "rint ước lượng %.2f", rint_sum / 12);
}

static void test_weak_battery() {
  weak_battery_case(0.002, 10);
  weak_battery_case(0.020, 10);
  weak_battery_case(0.040, 10);
}

static void test_yaw() {
  printf("[7] giữ hướng: sai khác cpr hai bánh (bánh trái thật quay nhanh hơn encoder báo)\n");
  const double mism[2] = {0.05, 0.10};
  for (int m = 0; m < 2; m++) {
    double yaw_rate[2];
    uint16_t flags = 0;
    for (int hh = 0; hh < 2; hh++) {
      Config c = baseCfg();
      c.heading_hold = (hh == 0);
      Runner r(c);
      r.P.L.cpr_true = 897.6 * (1 - mism[m]);
      r.ad.setMode(MODE_ACTIVE);
      double y0 = 0, t0 = 0;
      for (int i = 0; i < 6000; i++) {
        r.tick(15, 15);
        if (r.t > 10.0 && y0 == 0) { y0 = r.yaw_true; t0 = r.t; }
      }
      yaw_rate[hh] = (r.yaw_true - y0) / (r.t - t0);
      if (hh == 0) flags = r.ad.faults();
    }
    printf("   lệch %.0f%%: tốc độ quay thân xe có giữ hướng = %.4f rad/s, không = %.4f rad/s ; cờ yaw_trim: %s\n", 100 * mism[m], yaw_rate[0], yaw_rate[1], (flags & FT_YAW_TRIM) ? "có" : "không");
    CHECK(fabs(yaw_rate[0]) < 0.2 * fabs(yaw_rate[1]) + 1e-3, "giảm lệch hướng chưa đủ: %.4f vs %.4f", yaw_rate[0], yaw_rate[1]);
  }
}

struct MockEngine {
  std::mt19937 rng{5};
  int truth = 0;
  float p_correct = 0.9f, conf = 0.85f;
  double z_tilt = 0, z_rl = 0, z_rr = 0;
  bool anomaly = false;
  double next = 0;
  ProbeResult make() {
    std::uniform_real_distribution<float> U(0, 1);
    ProbeResult p{};
    p.terrain = U(rng) < p_correct ? truth : (truth + 1) % 3;
    p.conf = conf;
    p.anomaly = anomaly;
    p.z_tilt = (float)z_tilt; p.z_rot_l = (float)z_rl; p.z_rot_r = (float)z_rr;
    return p;
  }
};

static Config terrCfg() {
  Config c;
  c.probe_enabled = true;
  c.n_terr = 3;
  const TerrainRow rows[3] = {{"tile", 1.0f, 1.0f, 1.0f, {0.98f, 0.98f}}, {"carpet", 0.9f, 1.0f, 1.2f, {0.80f, 0.80f}}, {"bumpy", 0.6f, 0.5f, 1.0f, {0.92f, 0.92f}}};
  for (int i = 0; i < 3; i++) c.terr[i] = rows[i];
  c.reprobe_min_s = 3.0f;
  c.reprobe_period_s = 8.0f;
  return c;
}

static void drive_with_engine(Runner &r, MockEngine &me, double secs, double ref_l, double ref_r) {
  const int n = (int)(secs / r.dt);
  double since_const = 0;
  for (int i = 0; i < n; i++) {
    const State s = r.ad.state();
    r.tick(ref_l, ref_r);
    if (s == ST_PROBE) {
      since_const += r.dt;
      if (since_const > 1.4 && fmod(since_const - 1.4, 0.5) < r.dt) r.ad.onProbeResult(me.make());
    } else since_const = 0;
  }
}

static void test_supervisor() {
  printf("[8] giám sát: thăm dò, chọn hồ sơ theo địa hình, hysteresis, độ tin cậy thấp\n");
  {
    Config c = terrCfg();
    Runner r(c);
    MockEngine me; me.truth = 2;
    r.ad.setMode(MODE_ACTIVE);
    drive_with_engine(r, me, 6.0, 20, 20);
    printf("   địa hình bumpy: nhãn=%d, trạng thái=%d, trần tốc độ = %.1f rad/s (gốc %.1f), quyết định=%u\n", r.ad.terrain(), (int)r.ad.state(), r.ad.profile().speed_cap, c.base.speed_cap, (unsigned)r.ad.report().decisions);
    CHECK(r.ad.terrain() == 2 && r.ad.state() == ST_RUN, "không vào RUN với nhãn đúng");
    CHECK(fabs(r.ad.profile().speed_cap - 0.6 * c.base.speed_cap) < 0.5, "trần tốc độ không theo hồ sơ bumpy: %.2f", r.ad.profile().speed_cap);
    const double w = 0.5 * (r.P.L.w + r.P.R.w);
    CHECK(w <= r.ad.profile().speed_cap + 0.8, "tốc độ %.2f vượt trần %.2f", w, r.ad.profile().speed_cap);
  }
  {
    Config c = terrCfg();
    Runner r(c);
    MockEngine me; me.truth = 0; me.p_correct = 0.34f; me.conf = 0.5f;
    r.ad.setMode(MODE_ACTIVE);
    drive_with_engine(r, me, 8.0, 20, 20);
    printf("   độ tin cậy thấp (0.5): nhãn=%d, trần = %.1f rad/s (thận trọng %.1f)\n", r.ad.terrain(), r.ad.profile().speed_cap, c.base.speed_cap * c.conservative);
    CHECK(r.ad.terrain() == -1, "nhãn tin cậy thấp vẫn được nhận");
    CHECK(fabs(r.ad.profile().speed_cap - c.conservative * c.base.speed_cap) < 0.5, "không dùng hồ sơ thận trọng");
  }
  {
    Config c = terrCfg();
    Runner r(c);
    MockEngine me; me.truth = 0; me.p_correct = 0.9f;
    r.ad.setMode(MODE_ACTIVE);
    int changes = 0, last = -2;
    for (int blk = 0; blk < 40; blk++) {
      drive_with_engine(r, me, 3.0, 18, 18);
      if (r.ad.terrain() != last) { changes++; last = r.ad.terrain(); }
    }
    printf("   120 s trên địa hình đúng với 10%% nhãn sai: số lần đổi nhãn = %d, cờ cuối = 0x%04x\n", changes, r.ad.faults());
    CHECK(changes <= 3, "nhãn nhảy %d lần", changes);
    CHECK(r.ad.faults() == 0, "báo giả cờ sự cố 0x%04x", r.ad.faults());
  }
}

static void test_fault_attribution() {
  printf("[9] quy kết sự cố từ thăm dò (cần 2 lần thăm dò liên tiếp đồng ý)\n");
  struct Case { const char *name; uint16_t bit; double lb; double ztilt, zrl, zrr; };
  const Case cases[] = {{"một bánh nặng hơn (ứng viên wheel_block)", FT_DRAG_L, 0.08, 0, 0, 0},
                        {"gia tốc tĩnh lệch (ứng viên load_imbalance)", FT_TILT, 0, 6, 0, 0},
                        {"rung theo quay bánh phải (ứng viên bumpy_wheel)", FT_BUMPY_R, 0, 0, 1, 6}};
  for (const Case &cs : cases) {
    Config c = terrCfg();
    Runner r(c);
    MockEngine me; me.truth = 0; me.p_correct = 1.0f;
    r.ad.setMode(MODE_ACTIVE);
    drive_with_engine(r, me, 5.0, 18, 18);
    const uint16_t before = r.ad.faults();
    const int dec_before = (int)r.ad.report().decisions;
    me.z_tilt = cs.ztilt; me.z_rl = cs.zrl; me.z_rr = cs.zrr;
    if (cs.lb > 0) r.P.L.load_tc = cs.lb;
    int dec_when = -1;
    for (int blk = 0; blk < 12 && dec_when < 0; blk++) {
      drive_with_engine(r, me, 3.0, 18, 18);
      if (r.ad.faults() & cs.bit) dec_when = (int)r.ad.report().decisions - dec_before;
    }
    printf("   %s: cờ 0x%04x lên sau %d quyết định kể từ lúc gây lỗi (trước đó 0x%04x), trần tốc độ %.1f\n", cs.name, r.ad.faults(), dec_when, before, r.ad.profile().speed_cap);
    CHECK(before == 0, "đã có cờ trước khi gây sự cố");
    CHECK(dec_when == 2, "cờ lên sau %d quyết định (phải đúng 2: lần 1 chờ xác nhận, lần 2 chốt)", dec_when);
    CHECK(r.ad.profile().speed_cap < c.base.speed_cap * 0.95, "chưa hạ cấp tốc độ khi có cờ");
  }
  {
    Config c = terrCfg();
    Runner r(c);
    MockEngine me; me.truth = 0; me.p_correct = 1.0f; me.z_tilt = 6;
    r.ad.setMode(MODE_ACTIVE);
    drive_with_engine(r, me, 14.0, 18, 18);
    const bool on = (r.ad.faults() & FT_TILT) != 0;
    me.z_tilt = 0;
    int t_clear = -1;
    for (int blk = 0; blk < 40 && t_clear < 0; blk++) { drive_with_engine(r, me, 3.0, 18, 18); if (!(r.ad.faults() & FT_TILT)) t_clear = (blk + 1) * 3; }
    printf("   cờ tilt lên: %s ; hạ sau %d s khi hết bằng chứng\n", on ? "có" : "không", t_clear);
    CHECK(on, "cờ tilt không lên");
    CHECK(t_clear > 0 && t_clear <= 60, "cờ tilt không hạ (%d)", t_clear);
  }
  printf("   độ nhạy phát hiện bánh nặng (mô phỏng): tải Coulomb thêm vào bánh trái -> g_trái/g_kỳ vọng\n");
  for (double lb : {0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12}) {
    Config c = terrCfg();
    Runner r(c);
    MockEngine me; me.truth = 0; me.p_correct = 1.0f;
    r.P.L.load_tc = lb;
    r.ad.setMode(MODE_ACTIVE);
    drive_with_engine(r, me, 14.0, 18, 18);
    printf("     tải %.2f N.m -> g_L = %.2f, g_R = %.2f, cờ = 0x%04x\n", lb, r.ad.report().g[0], r.ad.report().g[1], r.ad.faults());
  }
}

static void test_terrain_switch() {
  printf("[11] đổi địa hình giữa chừng (tile -> carpet -> tile): nhãn đổi mà không báo nhầm sự cố\n");
  Config c = terrCfg();
  Runner r(c);
  MockEngine me; me.truth = 0; me.p_correct = 0.95f;
  r.ad.setMode(MODE_ACTIVE);
  drive_with_engine(r, me, 10.0, 18, 18);
  const int l0 = r.ad.terrain();
  const float g0 = r.ad.report().g[0];
  for (Wheel *w : {&r.P.L, &r.P.R}) { w->load_b = 0.004; w->load_tc = 0.03; }
  me.truth = 1;
  uint16_t seen = 0; double t_sw = -1;
  for (int blk = 0; blk < 12; blk++) {
    drive_with_engine(r, me, 3.0, 18, 18);
    seen |= r.ad.faults();
    if (t_sw < 0 && r.ad.terrain() == 1) t_sw = (blk + 1) * 3.0;
  }
  const float g1 = r.ad.report().g[0];
  const double cap_c = r.ad.profile().speed_cap;
  for (Wheel *w : {&r.P.L, &r.P.R}) { w->load_b = 0; w->load_tc = 0; }
  me.truth = 0;
  double t_back = -1;
  for (int blk = 0; blk < 12; blk++) {
    drive_with_engine(r, me, 3.0, 18, 18);
    seen |= r.ad.faults();
    if (t_back < 0 && r.ad.terrain() == 0) t_back = (blk + 1) * 3.0;
  }
  printf("   nhãn đầu = %d (g=%.2f) ; sang carpet sau %.0f s (g=%.2f, trần %.1f) ; về tile sau %.0f s ; cờ từng bật = 0x%04x\n", l0, g0, t_sw, g1, cap_c, t_back, seen);
  CHECK(l0 == 0 && t_sw > 0 && t_back > 0, "nhãn không đổi theo địa hình");
  CHECK(seen == 0, "báo nhầm sự cố khi chỉ đổi địa hình: 0x%04x", seen);
}

static void test_shadow_and_safety() {
  printf("[10] SHADOW không điều khiển; OFF không làm gì; đầu vào NaN; hết hạn lệnh; trần duty\n");
  {
    Config c = baseCfg();
    Runner r(c);
    r.ad.setMode(MODE_SHADOW);
    bool ever_drive = false;
    for (int i = 0; i < 1000; i++) {
      r.ad.setRef(20, 20, 1.0f);
      Inputs in = r.sense();
      r.ad.step(in, r.out);
      if (r.out.drive) ever_drive = true;
      double d[2] = {0.5, 0.5};
      r.P.step_mech(d, 0.005); r.t += r.dt;
    }
    CHECK(!ever_drive, "SHADOW đã đòi điều khiển motor");
    printf("   SHADOW: drive = %s ; trạng thái = %d (quan sát chạy hở duty 0.5) ; duty_would = %.3f %.3f\n", ever_drive ? "CÓ" : "không", (int)r.ad.state(), r.out.duty_would[0], r.out.duty_would[1]);
  }
  {
    Config c = baseCfg();
    Runner r(c);
    bool any = false;
    for (int i = 0; i < 200; i++) { r.ad.setRef(20, 20, 1.0f); Inputs in = r.sense(); r.ad.step(in, r.out); any |= r.out.drive; }
    CHECK(!any, "chế độ OFF mà vẫn đòi điều khiển");
  }
  {
    Config c = baseCfg();
    Runner r(c);
    r.ad.setMode(MODE_ACTIVE);
    for (int i = 0; i < 600; i++) r.tick(15, 15);
    Inputs in = r.sense();
    in.omega[0] = NAN;
    int n = 0;
    for (; n < 40; n++) { r.ad.setRef(15, 15, 1.0f); r.ad.step(in, r.out); if (r.out.drive && r.out.coast) break; }
    printf("   đầu vào NaN: thả trôi sau %d chu kỳ (%.0f ms)\n", n, n * 5.0);
    CHECK(n < 40, "NaN không dẫn tới thả trôi");
  }
  {
    Config c = baseCfg();
    Runner r(c);
    r.ad.setMode(MODE_ACTIVE);
    for (int i = 0; i < 600; i++) r.tick(15, 15);
    int stop_i = -1;
    for (int i = 0; i < 600; i++) { r.tick(0, 0, 0.0); if (stop_i < 0 && !r.out.drive) stop_i = i; }
    const double w = 0.5 * (fabs(r.P.L.w) + fabs(r.P.R.w));
    printf("   hết hạn lệnh: dừng hẳn sau %.2f s, tốc độ cuối %.3f rad/s\n", stop_i * 0.005, w);
    CHECK(stop_i >= 0 && stop_i < 400 && w < 0.5, "không dừng khi hết hạn lệnh");
  }
  printf("   duty tuyệt đối lớn nhất trong toàn bộ các lần chạy = %.3f (trần cấu hình %.2f)\n", g_max_duty, baseCfg().base.duty_cap);
  CHECK(g_max_duty <= baseCfg().base.duty_cap + 1e-6 || g_max_duty <= baseCfg().probe_duty + 1e-6, "duty vượt trần");
}

int main() {
  test_tracking();
  test_robust_mc();
  test_terrain_ablation();
  test_battery_sag();
  test_stall();
  test_sign_guard();
  test_weak_battery();
  test_yaw();
  test_supervisor();
  test_fault_attribution();
  test_terrain_switch();
  test_shadow_and_safety();
  printf("\nKẾT QUẢ: %d kiểm tra đạt, %d trượt (MÔ PHỎNG, chưa phải phần cứng)\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
