#pragma once
namespace adaptdata {
constexpr float CPR_L = 897.6000f, CPR_R = 897.6000f;
constexpr float K0[2] = {2.57054f, 2.63052f};
constexpr float U0[2] = {0.25973f, 0.23208f};
constexpr float WHEEL_RADIUS = 0.03250f, TRACK = 0.18300f, GZ_SIGN = 1.0f;
constexpr float RINT_REF = 1.2838f, G_EXP_DEFAULT = 0.8812f, G_TOL = 0.1468f;
struct Row { const char *name; float speed_frac, accel_frac, kp_frac, g_exp_l, g_exp_r; };
constexpr int N_ROWS = 3;
static const Row ROWS[] = {
  {"bumpy", 0.915f, 0.915f, 1.000f, 0.8162f, 0.8696f},
  {"rough_concrete", 0.961f, 0.961f, 1.000f, 0.8641f, 0.9063f},
  {"smooth", 0.985f, 0.985f, 1.000f, 0.8928f, 0.9211f},
};
}
