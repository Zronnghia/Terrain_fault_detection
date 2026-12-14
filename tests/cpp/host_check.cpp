#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../lib/trn_engine.cpp"

int main() {
  char line[8192];
  trn::real_t f[trn::N_FEAT];
  float prob[trn::MAX_CLASSES];
  long n = 0;
  double cs = 0.0;
  while (fgets(line, sizeof(line), stdin)) {
    if (line[0] == 'R') { cs = 0.0; continue; }
    char *p = line;
    int k = 0;
    for (; k < trn::N_FEAT; k++) {
      char *e;
      f[k] = (trn::real_t)strtod(p, &e);
      if (e == p) break;
      p = e;
      while (*p == ',' || *p == ' ') p++;
    }
    if (k != trn::N_FEAT) continue;
    trn::forestPredict(f, prob);
    int g = 0;
    for (int c = 1; c < trnmodel::N_CLASS; c++) if (prob[c] > prob[g]) g = c;
    const float a3 = (float)trn::scoreA3(f, g), a0 = (float)trn::scoreA0(f);
    const float r3 = a3 / (float)trnmodel::THR_A3, r0 = a0 / (float)trnmodel::THR_A0;
    printf("%d", g);
    for (int c = 0; c < trnmodel::N_CLASS; c++) printf(",%.7g", prob[c]);
    cs = trn::cusumStep(cs, a3);
    printf(",%.9g,%.9g,%.9g,%.9g,%d,%d\n", a3, a0, r3 > r0 ? r3 : r0, cs, cs > trnmodel::CUSUM_H ? 1 : 0, cs > trnmodel::CUSUM_HW ? 1 : 0);
    n++;
  }
  fprintf(stderr, "host_check: %ld cua so\n", n);
  return 0;
}
