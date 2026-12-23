/* Forces on every gas parcel: pressure, shocks (viscosity) and gravity.
 *
 * Each parcel is a soft ball of radius 2h holding about 200 neighbours. Parcels may have
 * different masses. Every parcel is compared with every other: simple, and fast enough here.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Wendland C4 ball shape w(q) and its slope, q = distance / h, zero beyond q = 2. */
static inline void ball(double q, int dim, double *w, double *slope) {
    double s = q / 2, t = 1 - s;
    if (t <= 0) { *w = *slope = 0; return; }
    double t4 = t * t * t * t;
    if (dim == 3) {
        double norm = 495 / (256 * M_PI);
        *w = norm * t4 * t * t * (1 + 6 * s + 35. / 3 * s * s);
        *slope = -norm * 28. / 3 * s * (1 + 5 * s) * t4 * t;
    } else {
        *w = 0.75 * t4 * t * (1 + 5 * s + 8 * s * s);
        *slope = -0.75 * 7 * s * (1 + 4 * s) * t4;
    }
}

/* Arrays of vectors are stored as all x, then all y, then all z. */
void compute(int n, int dim, double eta, double h_max, double softening, int gravity, double gamma,
             double viscosity, double courant, const double *pos, const double *vel, const double *mass,
             const double *energy, double *h, double *density, double *acc, double *heating,
             double *potential, double *time_step)
{
    const double *x = pos, *y = pos + n, *z = pos + 2 * n;
    const double *vx = vel, *vy = vel + n, *vz = vel + 2 * n;
    const double target = pow(eta, dim);
    double *push = malloc(n * sizeof(double)), *correction = malloc(n * sizeof(double));
    double *sound = malloc(n * sizeof(double)), *shear_switch = malloc(n * sizeof(double));
    double smallest = 1e30;

    #pragma omp parallel
    {
        double *d2 = malloc(n * sizeof(double)), *r = malloc(n * sizeof(double));
        int *near = malloc(n * sizeof(int));

        /* 1. Ball size and density. Choose h so that every ball holds the same number of parcels. */
        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double dx = x[i] - x[j], dy = y[i] - y[j], dz = z[i] - z[j];
                d2[j] = dx * dx + dy * dy + dz * dz;
            }
            double hi = fmin(h[i], h_max), reach = 0, count_sum, growth;
            int found = 0;
            for (int round = 0; round < 100; round++) {
                if (2 * hi > reach) {                       /* (re)collect the neighbours */
                    reach = 2.5 * hi;
                    found = 0;
                    for (int j = 0; j < n; j++) if (d2[j] < reach * reach) near[found++] = j;
                    for (int k = 0; k < found; k++) r[k] = sqrt(d2[near[k]]);
                }
                count_sum = growth = 0;
                for (int k = 0; k < found; k++) {
                    double w, s, q = r[k] / hi;
                    ball(q, dim, &w, &s);
                    count_sum += w;
                    growth -= q * s / hi;
                }
                double better = hi - (count_sum - target) / fmax(growth, 1e-30);
                better = fmin(fmax(better, 0.8 * hi), fmin(1.25 * hi, h_max));
                int done = fabs(better - hi) < 1e-9 * hi;
                hi = better;
                if (done) break;
            }
            double volume = pow(hi, dim), sum = 0, tilt = 0, squeeze = 0, cx = 0, cy = 0, cz = 0;
            growth = 0;
            for (int k = 0; k < found; k++) {
                int j = near[k];
                double w, s, q = r[k] / hi;
                ball(q, dim, &w, &s);
                sum += mass[j] * w;
                tilt -= mass[j] * q * s;
                growth -= q * s / hi;
                if (r[k] == 0 || s == 0) continue;
                double dx = (x[i] - x[j]) / r[k], dy = (y[i] - y[j]) / r[k], dz = (z[i] - z[j]) / r[k];
                double ux = vx[i] - vx[j], uy = vy[i] - vy[j], uz = vz[i] - vz[j];
                squeeze += mass[j] * s * (ux * dx + uy * dy + uz * dz);
                cx += mass[j] * s * (uy * dz - uz * dy);
                cy += mass[j] * s * (uz * dx - ux * dz);
                cz += mass[j] * s * (ux * dy - uy * dx);
            }
            h[i] = hi;
            density[i] = sum / volume;
            double pressure = (gamma - 1) * density[i] * energy[i];
            push[i] = pressure / (density[i] * density[i]);
            sound[i] = sqrt(gamma * pressure / density[i]);
            /* Accounts for h changing as parcels move. Without it, energy is not conserved. */
            correction[i] = (hi >= h_max || growth <= 1e-30) ? 0 : (tilt - dim * sum) / (hi * growth);
            /* Balsara switch: full viscosity where gas is squeezed, little where it only shears. */
            double spin = sqrt(cx * cx + cy * cy + cz * cz);
            squeeze = fabs(squeeze);
            shear_switch[i] = dim == 3 ? squeeze / (squeeze + spin + 1e-4 * sound[i] * sum) : 1;
        }

        /* 2. Forces. What i does to j is the exact opposite of what j does to i. */
        #pragma omp for schedule(dynamic, 64) reduction(min : smallest)
        for (int i = 0; i < n; i++) {
            double ax = 0, ay = 0, az = 0, pot = 0, heat = 0, fastest = 2 * sound[i];
            for (int j = 0; j < n; j++) {
                double dx = x[i] - x[j], dy = y[i] - y[j], dz = z[i] - z[j];
                d2[j] = dx * dx + dy * dy + dz * dz;
            }
            if (gravity) {
                for (int j = 0; j < n; j++) {
                    double inverse = 1 / sqrt(d2[j] + softening * softening);
                    double pull = mass[j] * inverse * inverse * inverse;
                    pot -= mass[j] * inverse;
                    ax -= pull * (x[i] - x[j]);
                    ay -= pull * (y[i] - y[j]);
                    az -= pull * (z[i] - z[j]);
                }
                pot += mass[i] / softening;                 /* leave out itself */
            }
            int found = 0;
            for (int j = 0; j < n; j++) {
                double widest = h[i] > h[j] ? h[i] : h[j];
                if (d2[j] < 4 * widest * widest) near[found++] = j;
            }
            double scale_i = 1 / pow(h[i], dim + 1);
            for (int k = 0; k < found; k++) {
                int j = near[k];
                double dist = sqrt(d2[j]), w, slope_i, slope_j;
                if (dist == 0) continue;
                double dx = (x[i] - x[j]) / dist, dy = (y[i] - y[j]) / dist, dz = (z[i] - z[j]) / dist;
                double closing = (vx[i] - vx[j]) * dx + (vy[i] - vy[j]) * dy + (vz[i] - vz[j]) * dz;
                ball(dist / h[i], dim, &w, &slope_i);
                ball(dist / h[j], dim, &w, &slope_j);
                slope_i *= scale_i;
                slope_j /= dim == 3 ? h[j] * h[j] * h[j] * h[j] : h[j] * h[j];

                double mine = push[i] * (mass[j] - correction[i]) * slope_i;
                double theirs = push[j] * (mass[i] - correction[j]) * slope_j * mass[j] / mass[i];
                double drag = 0;                            /* only when approaching */
                if (closing < 0) {
                    double signal = sound[i] + sound[j] - 3 * closing;
                    drag = -viscosity * signal * closing / (density[i] + density[j])
                           * (shear_switch[i] + shear_switch[j]) / 2 * mass[j] * (slope_i + slope_j) / 2;
                    if (signal > fastest) fastest = signal;
                }
                double total = mine + theirs + drag;
                ax -= total * dx;
                ay -= total * dy;
                az -= total * dz;
                heat += (mine + drag / 2) * closing;
            }
            acc[i] = ax; acc[i + n] = ay; acc[i + 2 * n] = az;
            potential[i] = pot;
            heating[i] = heat;
            double strength = sqrt(ax * ax + ay * ay + az * az) + 1e-30;
            smallest = fmin(smallest, courant * fmin(2 * h[i] / fastest, sqrt(h[i] / strength)));
        }
        free(d2); free(r); free(near);
    }
    *time_step = smallest;
    free(push); free(correction); free(sound); free(shear_switch);
}
