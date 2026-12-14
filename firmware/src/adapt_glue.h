#pragma once
#include <math.h>
#include <string.h>

#include "trn_adapt.h"
#if __has_include("adapt_data.h")
#include "adapt_data.h"
#define HAVE_ADAPT_DATA 1
#endif

namespace adaptglue {
constexpr float PI_F = 3.14159265f;
#ifdef HAVE_ADAPT_DATA
constexpr float CPR_L = adaptdata::CPR_L, CPR_R = adaptdata::CPR_R;
#else
constexpr float CPR_L = 897.6f, CPR_R = 897.6f;
#endif

inline void buildConfig(trn_adapt::Config &c, bool have_engine, int n_class, const char *const *class_names) {
  c = trn_adapt::Config();
#ifdef HAVE_ADAPT_DATA
  for (int w = 0; w < 2; w++) { c.k0[w] = adaptdata::K0[w]; c.u0[w] = adaptdata::U0[w]; }
  c.wheel_radius_m = adaptdata::WHEEL_RADIUS;
  c.track_m = adaptdata::TRACK;
  c.gz_sign = adaptdata::GZ_SIGN;
  c.rint_ref = adaptdata::RINT_REF;
  c.g_exp_default = adaptdata::G_EXP_DEFAULT;
  c.g_tol = adaptdata::G_TOL;
#endif
  c.probe_enabled = have_engine;
  c.reprobe_period_s = 30.0f;
  c.n_terr = 0;
  for (int k = 0; k < n_class && k < trn_adapt::MAX_TERR; k++) {
    trn_adapt::TerrainRow row = {};
    strncpy(row.name, class_names[k], sizeof(row.name) - 1);
    row.speed_frac = row.accel_frac = row.kp_frac = 1.0f;
    row.g_exp[0] = row.g_exp[1] = c.g_exp_default;
#ifdef HAVE_ADAPT_DATA
    for (int i = 0; i < adaptdata::N_ROWS; i++) {
      if (strcmp(adaptdata::ROWS[i].name, row.name) == 0) {
        row.speed_frac = adaptdata::ROWS[i].speed_frac;
        row.accel_frac = adaptdata::ROWS[i].accel_frac;
        row.kp_frac = adaptdata::ROWS[i].kp_frac;
        row.g_exp[0] = adaptdata::ROWS[i].g_exp_l;
        row.g_exp[1] = adaptdata::ROWS[i].g_exp_r;
      }
    }
#endif
    c.terr[k] = row;
    c.n_terr = k + 1;
  }
}

struct OmegaEst {
  uint32_t t[5] = {};
  int32_t el[5] = {}, er[5] = {};
  int n = 0;
  void push(uint32_t t_us, int32_t l, int32_t r, float &wl, float &wr) {
    for (int i = 4; i > 0; i--) { t[i] = t[i - 1]; el[i] = el[i - 1]; er[i] = er[i - 1]; }
    t[0] = t_us; el[0] = l; er[0] = r;
    if (n < 5) n++;
    wl = wr = 0;
    if (n < 5) return;
    const float dt = (float)(uint32_t)(t[0] - t[4]) * 1e-6f;
    if (dt <= 0) return;
    const float k = 2.0f * PI_F / dt;
    wl = (float)(el[0] - el[4]) * k / CPR_L;
    wr = (float)(er[0] - er[4]) * k / CPR_R;
  }
};
}
