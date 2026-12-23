/* ============================================================================
 * 3D Smoothed Particle Hydrodynamics (SPH) Force Kernel
 * ============================================================================
 * Computes all forces and heating rates for a 3D self-gravitating ideal gas:
 *   1. Adaptive smoothing length h_i (Newton's method for constant neighbor
 *      count), mass density rho_i, sound speed c_i, exact variable-mass grad-h
 *      correction, and Balsara shear switch.
 *   2. Softened Newtonian self-gravity exploiting Newton's 3rd law (j > i
 *      symmetry), symmetric SPH pressure forces, Monaghan artificial viscosity,
 *      thermal heating rate du/dt, and the global CFL time step.
 *
 * Units: G = 1, solar mass = 1, solar radius = 1.
 * Layout: 3D arrays (pos, vel, acc) store all x, then all y, then all z.
 * ============================================================================ */
#include <math.h>
#include <stdlib.h>

/* Wendland C4 kernel W(q) and radial derivative dW/dq for q = r / h (zero for q >= 2). */
static inline void wendland_c4(double q, double *weight, double *slope)
{
    double s = 0.5 * q;
    double one_minus_s = 1.0 - s;
    if (one_minus_s <= 0.0) {
        *weight = 0.0;
        *slope = 0.0;
        return;
    }

    double t2 = one_minus_s * one_minus_s;
    double t4 = t2 * t2;
    double t5 = t4 * one_minus_s;
    double t6 = t5 * one_minus_s;

    const double norm = 495.0 / (256.0 * M_PI);
    *weight = norm * t6 * (1.0 + 6.0 * s + (35.0 / 3.0) * s * s);
    *slope = -norm * (28.0 / 3.0) * s * (1.0 + 5.0 * s) * t5;
}

/* Slope-only Wendland C4 derivative dW/dq for Pass 2 (skips unused weight math). */
static inline double wendland_c4_slope(double q)
{
    double s = 0.5 * q;
    double one_minus_s = 1.0 - s;
    if (one_minus_s <= 0.0) {
        return 0.0;
    }

    double t2 = one_minus_s * one_minus_s;
    double t5 = t2 * t2 * one_minus_s;
    const double coeff = -(495.0 / (256.0 * M_PI)) * (28.0 / 3.0);
    return coeff * s * (1.0 + 5.0 * s) * t5;
}

void compute_sph_forces(
    int n_particles,
    double eta,
    double h_max,
    double softening,
    double gamma,
    double viscosity_alpha,
    double courant_factor,
    const double *restrict positions,
    const double *restrict velocities,
    const double *restrict masses,
    const double *restrict internal_energy,
    double *restrict smoothing_h,
    double *restrict density,
    double *restrict accelerations,
    double *restrict heating_rate,
    double *restrict potential,
    double *restrict out_time_step
)
{
    const double *restrict pos_x = positions;
    const double *restrict pos_y = positions + n_particles;
    const double *restrict pos_z = positions + 2 * n_particles;

    const double *restrict vel_x = velocities;
    const double *restrict vel_y = velocities + n_particles;
    const double *restrict vel_z = velocities + 2 * n_particles;

    double *restrict acc_x = accelerations;
    double *restrict acc_y = accelerations + n_particles;
    double *restrict acc_z = accelerations + 2 * n_particles;

    /* Target dimensionless kernel sum: eta^3 gives ~200 neighbors in 3D. */
    const double target_number_sum = eta * eta * eta;
    const double softening_sq = softening * softening;

    double *pressure_term = (double *)malloc(n_particles * sizeof(double));
    double *grad_h_corr = (double *)malloc(n_particles * sizeof(double));
    double *sound_speed = (double *)malloc(n_particles * sizeof(double));
    double *balsara = (double *)malloc(n_particles * sizeof(double));
    double *inv_h = (double *)malloc(n_particles * sizeof(double));
    double *inv_h4 = (double *)malloc(n_particles * sizeof(double));

    for (int i = 0; i < n_particles; i++) {
        acc_x[i] = 0.0;
        acc_y[i] = 0.0;
        acc_z[i] = 0.0;
        potential[i] = 0.0;
    }

    /* ------------------------------------------------------------------------
     * PASS 1: Solve for smoothing length h_i, density rho_i, pressure,
     *         exact variable-mass grad-h correction, and Balsara switch.
     * ------------------------------------------------------------------------ */
    #pragma omp parallel
    {
        double *dist_sq = (double *)malloc(n_particles * sizeof(double));
        double *neighbor_dist = (double *)malloc(n_particles * sizeof(double));
        int *neighbors = (int *)malloc(n_particles * sizeof(int));

        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < n_particles; i++) {
            double xi = pos_x[i];
            double yi = pos_y[i];
            double zi = pos_z[i];
            double vxi = vel_x[i];
            double vyi = vel_y[i];
            double vzi = vel_z[i];

            for (int j = 0; j < n_particles; j++) {
                double dx = xi - pos_x[j];
                double dy = yi - pos_y[j];
                double dz = zi - pos_z[j];
                dist_sq[j] = dx * dx + dy * dy + dz * dz;
            }

            /* Find h_i by Newton's method so sum_j W(r_ij / h_i) = eta^3. */
            double hi = fmin(smoothing_h[i], h_max);
            double search_radius = 0.0;
            int n_neighbors = 0;

            for (int iter = 0; iter < 100; iter++) {
                if (2.0 * hi > search_radius) {
                    search_radius = 2.5 * hi;
                    double search_sq = search_radius * search_radius;
                    n_neighbors = 0;
                    for (int j = 0; j < n_particles; j++) {
                        if (dist_sq[j] < search_sq) {
                            neighbors[n_neighbors] = j;
                            n_neighbors++;
                        }
                    }
                    for (int k = 0; k < n_neighbors; k++) {
                        neighbor_dist[k] = sqrt(dist_sq[neighbors[k]]);
                    }
                }

                double inv_hi = 1.0 / hi;
                double number_sum = 0.0;
                double dsum_dh = 0.0;
                for (int k = 0; k < n_neighbors; k++) {
                    double q = neighbor_dist[k] * inv_hi;
                    double w = 0.0;
                    double dw_dq = 0.0;
                    wendland_c4(q, &w, &dw_dq);
                    number_sum += w;
                    dsum_dh -= q * dw_dq * inv_hi;
                }

                double next_hi = hi - (number_sum - target_number_sum) / fmax(dsum_dh, 1.0e-30);
                next_hi = fmax(next_hi, 0.8 * hi);
                next_hi = fmin(next_hi, fmin(1.25 * hi, h_max));

                int converged = fabs(next_hi - hi) < 1.0e-9 * hi;
                hi = next_hi;
                if (converged) {
                    break;
                }
            }

            /* Refresh neighbors if Newton exited at iter == 99 with 2*hi > search_radius. */
            if (2.0 * hi > search_radius) {
                double search_sq = (2.05 * hi) * (2.05 * hi);
                n_neighbors = 0;
                for (int j = 0; j < n_particles; j++) {
                    if (dist_sq[j] < search_sq) {
                        neighbors[n_neighbors] = j;
                        neighbor_dist[n_neighbors] = sqrt(dist_sq[j]);
                        n_neighbors++;
                    }
                }
            }

            double inv_hi = 1.0 / hi;
            double mass_sum = 0.0;
            double mass_grad_sum = 0.0;
            double dsum_dh = 0.0;
            double div_v = 0.0;
            double curl_x = 0.0;
            double curl_y = 0.0;
            double curl_z = 0.0;

            for (int k = 0; k < n_neighbors; k++) {
                int j = neighbors[k];
                double r = neighbor_dist[k];
                double q = r * inv_hi;
                double w = 0.0;
                double dw_dq = 0.0;
                wendland_c4(q, &w, &dw_dq);

                double mj = masses[j];
                mass_sum += mj * w;
                mass_grad_sum -= mj * q * dw_dq;
                dsum_dh -= q * dw_dq * inv_hi;

                if (r == 0.0 || dw_dq == 0.0) {
                    continue;
                }

                double inv_r = 1.0 / r;
                double ux = (xi - pos_x[j]) * inv_r;
                double uy = (yi - pos_y[j]) * inv_r;
                double uz = (zi - pos_z[j]) * inv_r;

                double dvx = vxi - vel_x[j];
                double dvy = vyi - vel_y[j];
                double dvz = vzi - vel_z[j];

                double mj_slope = mj * dw_dq;
                div_v += mj_slope * (dvx * ux + dvy * uy + dvz * uz);
                curl_x += mj_slope * (dvy * uz - dvz * uy);
                curl_y += mj_slope * (dvz * ux - dvx * uz);
                curl_z += mj_slope * (dvx * uy - dvy * ux);
            }

            double inv_hi3 = inv_hi * inv_hi * inv_hi;
            double rho_i = mass_sum * inv_hi3;
            double pressure_i = (gamma - 1.0) * rho_i * internal_energy[i];
            double sound_i = sqrt(gamma * (gamma - 1.0) * internal_energy[i]);

            smoothing_h[i] = hi;
            inv_h[i] = inv_hi;
            inv_h4[i] = inv_hi3 * inv_hi;
            density[i] = rho_i;
            pressure_term[i] = pressure_i / (rho_i * rho_i);
            sound_speed[i] = sound_i;

            /* Exact Euler-Lagrange grad-h term for number-density h_i with variable masses. */
            if (hi >= h_max || dsum_dh <= 1.0e-30) {
                grad_h_corr[i] = 0.0;
            } else {
                grad_h_corr[i] = (mass_grad_sum - 3.0 * mass_sum) / (hi * dsum_dh);
            }

            /* Balsara shear switch: ~1 in compressive shocks, ~0 in pure rotational shear. */
            double curl_mag = sqrt(curl_x * curl_x + curl_y * curl_y + curl_z * curl_z);
            double div_mag = fabs(div_v);
            balsara[i] = div_mag / (div_mag + curl_mag + 1.0e-4 * sound_i * mass_sum);
        }

        free(dist_sq);
        free(neighbor_dist);
        free(neighbors);
    }

    /* ------------------------------------------------------------------------
     * PASS 2A: Softened Newtonian self-gravity using Newton's 3rd law (j > i).
     *          Cuts 1/sqrt work in half with bit-symmetric momentum balance.
     * ------------------------------------------------------------------------ */
    #pragma omp parallel
    {
        double *ax_loc = (double *)calloc(n_particles, sizeof(double));
        double *ay_loc = (double *)calloc(n_particles, sizeof(double));
        double *az_loc = (double *)calloc(n_particles, sizeof(double));
        double *phi_loc = (double *)calloc(n_particles, sizeof(double));

        #pragma omp for schedule(dynamic, 32)
        for (int i = 0; i < n_particles; i++) {
            double xi = pos_x[i];
            double yi = pos_y[i];
            double zi = pos_z[i];
            double mi = masses[i];

            double axi = 0.0;
            double ayi = 0.0;
            double azi = 0.0;
            double phii = 0.0;

            for (int j = i + 1; j < n_particles; j++) {
                double dx = xi - pos_x[j];
                double dy = yi - pos_y[j];
                double dz = zi - pos_z[j];
                double r2 = dx * dx + dy * dy + dz * dz + softening_sq;
                double inv_r = 1.0 / sqrt(r2);
                double inv_r3 = inv_r * inv_r * inv_r;

                double mj = masses[j];
                double fi = mj * inv_r3;
                double fj = mi * inv_r3;

                axi -= fi * dx;
                ayi -= fi * dy;
                azi -= fi * dz;
                phii -= mj * inv_r;

                ax_loc[j] += fj * dx;
                ay_loc[j] += fj * dy;
                az_loc[j] += fj * dz;
                phi_loc[j] -= mi * inv_r;
            }

            ax_loc[i] += axi;
            ay_loc[i] += ayi;
            az_loc[i] += azi;
            phi_loc[i] += phii;
        }

        #pragma omp critical
        {
            for (int i = 0; i < n_particles; i++) {
                acc_x[i] += ax_loc[i];
                acc_y[i] += ay_loc[i];
                acc_z[i] += az_loc[i];
                potential[i] += phi_loc[i];
            }
        }

        free(ax_loc);
        free(ay_loc);
        free(az_loc);
        free(phi_loc);
    }

    /* ------------------------------------------------------------------------
     * PASS 2B: Symmetric SPH pressure, Monaghan artificial viscosity, heating,
     *          and global CFL time step.
     * ------------------------------------------------------------------------ */
    double global_min_dt = 1.0e30;

    #pragma omp parallel reduction(min : global_min_dt)
    {
        double *dist_sq = (double *)malloc(n_particles * sizeof(double));
        int *neighbors = (int *)malloc(n_particles * sizeof(int));

        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < n_particles; i++) {
            double xi = pos_x[i];
            double yi = pos_y[i];
            double zi = pos_z[i];
            double vxi = vel_x[i];
            double vyi = vel_y[i];
            double vzi = vel_z[i];
            double hi = smoothing_h[i];
            double inv_hi = inv_h[i];
            double inv_hi4 = inv_h4[i];
            double inv_mi = 1.0 / masses[i];
            double push_i = pressure_term[i];
            double corr_i = grad_h_corr[i];
            double sound_i = sound_speed[i];
            double rho_i = density[i];
            double balsara_i = balsara[i];

            int n_neighbors = 0;
            for (int j = 0; j < n_particles; j++) {
                double dx = xi - pos_x[j];
                double dy = yi - pos_y[j];
                double dz = zi - pos_z[j];
                double d2 = dx * dx + dy * dy + dz * dz;
                dist_sq[j] = d2;
                double h_pair = (hi > smoothing_h[j]) ? hi : smoothing_h[j];
                if (d2 < 4.0 * h_pair * h_pair && d2 > 0.0) {
                    neighbors[n_neighbors] = j;
                    n_neighbors++;
                }
            }

            double ax = acc_x[i];
            double ay = acc_y[i];
            double az = acc_z[i];
            double du_dt = 0.0;
            double max_signal_speed = 2.0 * sound_i;

            for (int k = 0; k < n_neighbors; k++) {
                int j = neighbors[k];
                double r = sqrt(dist_sq[j]);
                double inv_r = 1.0 / r;
                double ux = (xi - pos_x[j]) * inv_r;
                double uy = (yi - pos_y[j]) * inv_r;
                double uz = (zi - pos_z[j]) * inv_r;

                double closing_speed = (vxi - vel_x[j]) * ux
                                     + (vyi - vel_y[j]) * uy
                                     + (vzi - vel_z[j]) * uz;

                double grad_i = wendland_c4_slope(r * inv_hi) * inv_hi4;
                double grad_j = wendland_c4_slope(r * inv_h[j]) * inv_h4[j];

                double mj = masses[j];
                double force_i = push_i * (mj - corr_i) * grad_i;
                double force_j = pressure_term[j] * (masses[i] - grad_h_corr[j]) * grad_j * (mj * inv_mi);

                double visc_force = 0.0;
                double pair_sound = sound_i + sound_speed[j];
                if (pair_sound > max_signal_speed) {
                    max_signal_speed = pair_sound;
                }
                if (closing_speed < 0.0) {
                    double signal_speed = pair_sound - 3.0 * closing_speed;
                    double mean_balsara = 0.5 * (balsara_i + balsara[j]);
                    double mean_grad = 0.5 * (grad_i + grad_j);
                    visc_force = -viscosity_alpha * signal_speed * closing_speed
                                 / (rho_i + density[j])
                                 * mean_balsara * mj * mean_grad;
                    if (signal_speed > max_signal_speed) {
                        max_signal_speed = signal_speed;
                    }
                }

                double total_hydro = force_i + force_j + visc_force;
                ax -= total_hydro * ux;
                ay -= total_hydro * uy;
                az -= total_hydro * uz;
                du_dt += (force_i + 0.5 * visc_force) * closing_speed;
            }

            acc_x[i] = ax;
            acc_y[i] = ay;
            acc_z[i] = az;
            heating_rate[i] = du_dt;

            double acc_mag = sqrt(ax * ax + ay * ay + az * az) + 1.0e-30;
            double dt_sound = 2.0 * hi / (max_signal_speed + 1.0e-30);
            double dt_accel = sqrt(hi / acc_mag);
            double local_dt = courant_factor * fmin(dt_sound, dt_accel);
            if (local_dt < global_min_dt) {
                global_min_dt = local_dt;
            }
        }

        free(dist_sq);
        free(neighbors);
    }

    *out_time_step = global_min_dt;

    free(pressure_term);
    free(grad_h_corr);
    free(sound_speed);
    free(balsara);
    free(inv_h);
    free(inv_h4);
}
