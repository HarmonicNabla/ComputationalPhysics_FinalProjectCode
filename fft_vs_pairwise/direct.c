/* Exact pairwise Newtonian gravity (report Section 1.3.1): every star pulls on every other star.

   Uses the same Plummer softening as the FFT code, so the pull between two stars a distance r apart comes from the
   potential -m / sqrt(r^2 + eps^2). Units have G = 1.

   Inputs:  n stars, positions p (x, y, z for each star, in order), masses m, softening eps.
   Output:  accelerations a, in the same layout as p.

   Compile: gcc -O3 -march=native -fopenmp -shared -fPIC direct.c -o direct.so */
#include <math.h>

void pairwise_acc(int n, const double *p, const double *m, double eps, double *a) {
  /* OpenMP shares the stars i among the CPU cores; each star's sum is independent of the others. */
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < n; i++) {
    double ax = 0, ay = 0, az = 0, xi = p[3*i], yi = p[3*i+1], zi = p[3*i+2];
    for (int j = 0; j < n; j++) {
      /* Vector from star i to star j. For j == i it is zero, so a star adds no pull on itself. */
      double dx = p[3*j] - xi, dy = p[3*j+1] - yi, dz = p[3*j+2] - zi;
      /* Softened distance squared, and m_j / r^3, so that w * (dx, dy, dz) is the pull m_j r_vec / r^3. */
      double r2 = dx*dx + dy*dy + dz*dz + eps*eps, w = m[j] / (r2 * sqrt(r2));
      ax += w*dx; ay += w*dy; az += w*dz;
    }
    a[3*i] = ax; a[3*i+1] = ay; a[3*i+2] = az;
  }
}
