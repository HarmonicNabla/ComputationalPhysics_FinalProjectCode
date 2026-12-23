/* Draws the gas as a solid, lit 3D object. Only for pictures; no physics here.
 * The soft balls are added up on a 3D grid in front of the camera, then each pixel looks into
 * the grid from front to back until the gas gets too thick to see through. */
#include <math.h>
#include <string.h>

/* Add the balls with size between h_low and h_high to a grid of nx x ny x nz cells. */
static void add_balls(int n, const float *p, float h_low, float h_high, int nx, int ny, int nz, float cell, float *grid)
{
    const long layer = (long)nx * ny, all = layer * nz;
    memset(grid, 0, 3 * all * sizeof(float));
    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < nz; k++) {
        float z = (k - nz / 2 + 0.5f) * cell;
        for (int a = 0; a < n; a++) {
            const float *q = p + 7 * a;
            float reach = 2 * q[3], dz = z - q[2];
            if (fabsf(dz) >= reach || q[3] < h_low || q[3] >= h_high) continue;
            float norm = q[4] * 495 / (256 * (float)M_PI) / (q[3] * q[3] * q[3]);
            float fx = q[0] / cell + nx / 2, fy = q[1] / cell + ny / 2, size = reach / cell;
            int j0 = fmaxf(0, fy - size), j1 = fminf(ny - 1, fy + size);
            int i0 = fmaxf(0, fx - size), i1 = fminf(nx - 1, fx + size);
            for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) {
                float dx = (i + 0.5f - fx) * cell, dy = (j + 0.5f - fy) * cell;
                float s = sqrtf(dx * dx + dy * dy + dz * dz) / reach, t = fmaxf(0, 1 - s);
                float t2 = t * t, w = norm * t2 * t2 * t2 * (1 + 6 * s + 35.f / 3 * s * s);
                long c = k * layer + (long)j * nx + i;
                grid[c] += w;
                grid[c + all] += w * q[5];
                grid[c + 2 * all] += w * q[6];
            }
        }
    }
}

void render(int n, const float *p /* x, y (screen), z (towards viewer), ball size, mass, star 0/1, temperature colour */,
            int nx, int ny, int nz, float cell, float camera, const float *view /* 3x3 */,
            float opacity, const float *colours /* 256 x 3 */, float *grid /* 3 x nz x ny x nx */, float *coarse /* the same, 4 times coarser */,
            float *picture /* 2 x ny x nx x 3 */)
{
    const long layer = (long)nx * ny, all = layer * nz;
    const int X4 = nx / 4, Y4 = ny / 4, Z4 = nz / 4;
    const long layer4 = (long)X4 * Y4, all4 = layer4 * Z4;
    /* Small balls on the fine grid, large blurry ones on the coarse grid, then add the two. */
    add_balls(n, p, 0, 0.35f, nx, ny, nz, cell, grid);
    add_balls(n, p, 0.35f, 1e9f, X4, Y4, Z4, 4 * cell, coarse);
    #pragma omp parallel for
    for (int k = 2; k < nz - 2; k++) for (int j = 2; j < ny - 2; j++) for (int i = 2; i < nx - 2; i++) {
        float u = (i - 1.5f) / 4, v = (j - 1.5f) / 4, w = (k - 1.5f) / 4;
        int a = u, b = v, c = w;
        if (a >= X4 - 1 || b >= Y4 - 1 || c >= Z4 - 1) continue;
        u -= a; v -= b; w -= c;
        const float *q = coarse + c * layer4 + (long)b * X4 + a;
        for (int m = 0; m < 3; m++, q += all4) {
            float near = (1 - v) * ((1 - u) * q[0] + u * q[1]) + v * ((1 - u) * q[X4] + u * q[X4 + 1]);
            const float *f = q + layer4;
            float far = (1 - v) * ((1 - u) * f[0] + u * f[1]) + v * ((1 - u) * f[X4] + u * f[X4 + 1]);
            grid[m * all + k * layer + (long)j * nx + i] += (1 - w) * near + w * far;
        }
    }
    const float star[2][3] = {{0.16f, 0.50f, 0.95f}, {1.0f, 0.47f, 0.16f}};
    const float light[3] = {-0.45f, 0.65f, 0.61f};
    #pragma omp parallel for schedule(dynamic, 4)
    for (int j = 1; j < ny - 1; j++) for (int i = 1; i < nx - 1; i++) for (int panel = 0; panel < 2; panel++) {
        float seen[3] = {0, 0, 0}, clear = 1, previous = 1;
        int started = 0;
        for (int k = nz - 2; k > 0 && clear > 0.01f; k--) {
            float z = (k - nz / 2 + 0.5f) * cell, back = (camera - z) / camera;
            float x = (i + 0.5f - nx / 2) * cell * back, y = (j + 0.5f - ny / 2) * cell * back;
            /* position in space: X, Y in the orbital plane, Z above it */
            float Z = view[2] * x + view[5] * y + view[8] * z;
            if (started && (Z > 0) != (previous > 0)) {         /* crossing the plane: draw its grid */
                /* the exact crossing point lies between this cell and the previous one */
                float share = Z / (Z - previous), zc = z + share * cell, b = (camera - zc) / camera;
                float xc = x / back * b, yc = y / back * b;
                float X = view[0] * xc + view[3] * yc + view[6] * zc, Y = view[1] * xc + view[4] * yc + view[7] * zc;
                float away = fminf(fabsf(X - roundf(X)), fabsf(Y - roundf(Y)));
                if (panel == 1 && grid[k * layer + (long)j * nx + i] > 1e-3f) away = 1;     /* not over the cut */
                float line = 0.5f * fmaxf(0, 1 - away / 0.05f);     /* soft edge, so no broken lines */
                if (fabsf(X) < 4.05f && fabsf(Y) < 4.05f) {
                    for (int c = 0; c < 3; c++) seen[c] += clear * line * 0.5f;
                    clear *= 1 - line;
                }
            }
            int cut = panel == 1 && Z > 0;                      /* right picture: top half removed */
            int on_cut = panel == 1 && started && previous > 0 && Z <= 0;
            float length_in_gas = on_cut ? cell * Z / (Z - previous) : cell;
            previous = Z;
            started = 1;
            if (cut) continue;
            long c = k * layer + (long)j * nx + i;
            float density = grid[c];
            if (density < 1e-6f) continue;
            float block = 1 - expf(-opacity * density * length_in_gas);
            float gx = grid[c - 1] - grid[c + 1], gy = grid[c - nx] - grid[c + nx], gz = grid[c - layer] - grid[c + layer];
            float length = sqrtf(gx * gx + gy * gy + gz * gz) + 1e-20f;
            float lit = fmaxf(0, (gx * light[0] + gy * light[1] + gz * light[2]) / length);
            float bright = 0.30f + 0.80f * lit;
            if (panel == 1) bright = (on_cut || Z > -1.5f * cell) ? 1 : 0.45f + 0.45f * lit;
            float second = grid[c + all] / density, heat = grid[c + 2 * all] / density;
            const float *hot = colours + 3 * (int)fminf(255, fmaxf(0, 255 * heat));
            for (int m = 0; m < 3; m++) {
                float colour = panel ? hot[m] : star[0][m] * (1 - second) + star[1][m] * second;
                seen[m] += clear * block * fminf(1, colour * bright);
            }
            clear *= 1 - block;
        }
        for (int m = 0; m < 3; m++)
            picture[3 * (panel * layer + (long)(ny - 1 - j) * nx + i) + m] = seen[m] + clear * (m == 2 ? 0.078f : 0.063f);
    }
}
