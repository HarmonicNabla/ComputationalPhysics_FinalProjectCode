/* Plain pairwise Newtonian gravity: every star pulls on every other star.
   Same Plummer softening as the FFT code's total kernel, -1/sqrt(r^2 + eps^2). G = 1. */
#include <math.h>
void pairwise_acc(int n, const double *p, const double *m, double eps, double *a) {
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < n; i++) {
    double ax = 0, ay = 0, az = 0, xi = p[3*i], yi = p[3*i+1], zi = p[3*i+2];
    for (int j = 0; j < n; j++) {
      double dx = p[3*j] - xi, dy = p[3*j+1] - yi, dz = p[3*j+2] - zi;
      double r2 = dx*dx + dy*dy + dz*dz + eps*eps, w = m[j] / (r2 * sqrt(r2));
      ax += w*dx; ay += w*dy; az += w*dz;
    }
    a[3*i] = ax; a[3*i+1] = ay; a[3*i+2] = az;
  }
}
