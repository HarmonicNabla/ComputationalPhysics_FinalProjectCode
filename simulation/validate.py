""" =============================================================================
Standalone Numerical Verification Suite for Rebuild/simulate.py & sph_forces.c
=============================================================================
Checks every core physics component against analytical formulas or exact
independent Python/NumPy reference implementations (zero external folder
dependencies):

  Test 1: Closed-form Kepler transit time vs. scipy.integrate.quad
  Test 2: Per-star cKDTree bounding-sphere detector vs. O(N^2) brute force
          (strictly mid-step collisions, 0 pre-touching overlaps)
  Test 3: Two-level 3D FFT Poisson gravity vs. exact O(N^2) Newton sum
          (isolated + Ewald-split periodic with fine grid + zero CM drift)
  Test 4: Isolated zero-padded vs. true periodic (-4*pi*G / k^2) BCs
  Test 5: Isolated cluster stability + unbiased flattening on a squashed cluster
  Test 6: Enlarged-star collision rate across 400 fresh 1-step Plummer clusters
  Test 7: Standalone exact SPH reference vs. sph_forces.c (density, h,
          acceleration, potential, heating, momentum, energy & safety guard)
  Test 8: Two-cluster FFT accuracy, off-grid monopole/reaction, & SPH orbit/merge rules

Usage:
  python3 validate.py
============================================================================= """
import math
import time

import numpy as np
from scipy.integrate import quad

import simulate as sim


def direct_newton_gravity(positions, masses, softening=sim.CLUSTER_SOFTENING_PC):
    """Exact O(N^2) softened Newtonian gravity in chunked NumPy (validation reference)."""
    n = len(masses)
    acc = np.zeros_like(positions)
    pot = np.zeros(n)
    soft_sq = softening * softening

    for start in range(0, n, 500):
        end = min(start + 500, n)
        diff = positions[start:end, None, :] - positions[None, :, :]
        dist_sq = np.sum(diff ** 2, axis=2) + soft_sq
        inv_r = 1.0 / np.sqrt(dist_sq)
        inv_r3 = inv_r ** 3
        pot[start:end] = -(masses[None, :] * inv_r).sum(axis=1) + masses[start:end] / softening
        acc[start:end] = -(masses[None, :, None] * inv_r3[:, :, None] * diff).sum(axis=1)

    return acc, pot


def test_kepler_transit_time():
    """Test 1: Closed-form two-body transit time matches numerical quadrature."""
    mu = 2.0e-4
    d = 1.0e-5
    r0 = 8.0e-4
    test_cases = [
        ("Elliptic", 0.35, 0.002),
        ("Parabolic", 1.00, 0.002),
        ("Hyperbolic", 2.50, 0.002),
    ]

    max_rel_err = 0.0
    for _, v_frac, vt_frac in test_cases:
        v_esc = math.sqrt(2.0 * mu / r0)
        vr = -v_frac * v_esc
        vt = vt_frac * v_esc
        energy = 0.5 * (vr * vr + vt * vt) - mu / r0
        ang_mom = r0 * vt

        t_closed, _ = sim.kepler_collision_time(r0, d, mu, energy, ang_mom)
        integrand = lambda r: 1.0 / math.sqrt(2.0 * energy + 2.0 * mu / r - (ang_mom / r) ** 2)
        t_quad, _ = quad(integrand, d, r0, epsabs=1e-13, epsrel=1e-12)
        max_rel_err = max(max_rel_err, abs(t_closed - t_quad) / t_quad)

    passed = max_rel_err < 1.0e-5
    # Also verify circular (ecc=0), free-fall from rest (rv_dot=0), and bound outward turnaround.
    circ_ok = sim.kepler_collision_time(1.0001, 1.0, 1.0, -0.5, 1.0, -1.0e-6) == (-1.0, 0.0)
    t_ff_exact = math.pi * math.sqrt((r0 ** 3) / (8.0 * mu))
    t_ff_code, _ = sim.kepler_collision_time(r0, 1.0e-12, mu, -mu / r0, 0.0, 0.0)
    ff_ok = abs(t_ff_code - t_ff_exact) / t_ff_exact < 1.0e-5
    # Bound outward turnaround from r0 to r_apo = 1.5*r0 back to d.
    r_apo = 1.5 * r0
    v_out = math.sqrt(2.0 * mu * (1.0 / r0 - 1.0 / r_apo))
    e_out = 0.5 * v_out * v_out - mu / r0
    t_out_code, _ = sim.kepler_collision_time(r0, d, mu, e_out, 0.0, r0 * v_out)
    t_leg1, _ = quad(lambda r: 1.0 / math.sqrt(2.0 * e_out + 2.0 * mu / r), r0, r_apo, epsabs=1e-13, epsrel=1e-11)
    t_leg2, _ = quad(lambda r: 1.0 / math.sqrt(2.0 * e_out + 2.0 * mu / r), d, r_apo, epsabs=1e-13, epsrel=1e-11)
    turn_ok = abs(t_out_code - (t_leg1 + t_leg2)) / (t_leg1 + t_leg2) < 1.0e-5

    passed = passed and circ_ok and ff_ok and turn_ok
    print(f"[Test 1] Kepler transit time: max rel error = {max_rel_err:.2e} (ecc=0, rest, turnaround OK)  -> {'PASS' if passed else 'FAIL'}")
    return passed


def test_detector_recall():
    """Test 2: Per-star cKDTree detector matches brute force on genuine mid-step hits."""
    pos_raw, vel_raw, mass_raw, _ = sim.build_plummer_cluster(1200, scale_a=0.10, r_max=0.60, seed=11)

    scenarios = [
        ("Straight-line", False, 0.0045, 0.085, 1.0),
        ("2-body gravity", True, 0.0045, 0.085, 1.0),
        ("Strong focusing", True, 0.0030, 0.140, 0.25),
    ]

    all_passed = True
    for label, use_grav, rad_pc, dt, vel_scale in scenarios:
        # Remove any stars initially closer than 2.05 * rad_pc so 100% of hits happen
        # mid-step during (0, dt] rather than already overlapping at t = 0.
        min_gap_sq = (2.05 * 2.0 * rad_pc) ** 2
        keep = []
        for idx in range(len(pos_raw)):
            if not keep:
                keep.append(idx)
                continue
            d2 = np.sum((pos_raw[keep] - pos_raw[idx]) ** 2, axis=1)
            if np.all(d2 > min_gap_sq):
                keep.append(idx)
            if len(keep) >= 650:
                break

        pos0 = pos_raw[keep]
        vel0 = vel_raw[keep] * vel_scale
        masses = mass_raw[keep]
        radii = np.full(len(keep), rad_pc)
        pos1 = pos0 + vel0 * dt

        t0 = time.time()
        fast_hits, n_cand = sim.detect_collisions(pos0, vel0, pos1, masses, radii, dt, use_gravity=use_grav)
        fast_ms = 1000.0 * (time.time() - t0)
        fast_set = {(h[0], h[1]) for h in fast_hits}
        pre_touch = sum(1 for h in fast_hits if h[2] == 0.0)

        brute_set = set()
        for i in range(len(keep)):
            for j in range(i + 1, len(keep)):
                if sim.check_star_pair(pos0, vel0, pos1, masses, radii, i, j, dt, use_gravity=use_grav) is not None:
                    brute_set.add((i, j))

        missed = len(brute_set - fast_set)
        extra = len(fast_set - brute_set)
        ok = (missed == 0) and (extra == 0) and (pre_touch == 0) and (len(brute_set) >= 20)
        all_passed = all_passed and ok
        print(
            f"[Test 2] Detector ({label:15s}): {len(brute_set):3d} mid-step hits "
            f"({pre_touch} pre-touch), {missed} missed, {extra} extra ({fast_ms:.1f} ms, {n_cand} pairs)  "
            f"-> {'PASS' if ok else 'FAIL'}"
        )
    return all_passed


def test_fft_vs_direct_gravity():
    """Test 3: Two-level FFT matches exact O(N^2) gravity, zero CM force, & periodic fine grid."""
    pos, _, masses, _ = sim.build_plummer_cluster(4000, scale_a=0.09, r_max=1.50, seed=7)
    centers = [np.median(pos, axis=0)]

    acc_iso, _ = sim.compute_cluster_gravity(pos, masses, centers, boundary_mode="isolated")
    acc_per, _ = sim.compute_cluster_gravity(pos, masses, centers, boundary_mode="periodic")
    acc_ref, _ = direct_newton_gravity(pos, masses)

    radii = np.linalg.norm(pos - centers[0], axis=1)
    inner = radii < sim.FINE_INNER_PC
    rel_iso = np.linalg.norm(acc_iso - acc_ref, axis=1) / np.maximum(np.linalg.norm(acc_ref, axis=1), 1.0e-12)
    med_inner = 100.0 * float(np.median(rel_iso[inner]))

    # Periodic mode WITH the fine grid should match isolated core forces closely (no core blur).
    rel_per_core = np.linalg.norm(acc_per[inner] - acc_iso[inner], axis=1) / np.maximum(
        np.linalg.norm(acc_iso[inner], axis=1), 1.0e-12
    )
    med_per_core = 100.0 * float(np.median(rel_per_core))

    net_force = float(np.linalg.norm((masses[:, None] * acc_iso).sum(axis=0)))
    force_scale = float(np.sum(masses * np.linalg.norm(acc_iso, axis=1)))
    mom_err = net_force / max(force_scale, 1.0e-12)

    passed = (med_inner < 2.0) and (med_per_core < 2.0) and (mom_err < 1.0e-12)
    print(
        f"[Test 3] 2-level FFT vs direct O(N^2): core err = {med_inner:.2f}%, "
        f"periodic-fine vs iso core = {med_per_core:.2f}%, CM net force = {mom_err:.1e}  "
        f"-> {'PASS' if passed else 'FAIL'}"
    )
    return passed


def test_boundary_conditions():
    """Test 4: Verify true periodic (-4*pi*G / k^2 and Ewald split) vs. isolated zero-padded BCs."""
    # 4a. Analytic 3D sine-wave checks directly on both periodic grid kernels.
    grid_unsplit = sim.get_grid("periodic_unsplit")
    grid_ewald = sim.get_grid("periodic")
    n = grid_unsplit.n_cells
    dx = grid_unsplit.cell_size
    L = grid_unsplit.box_size
    coords = (np.arange(n) + 0.5) * dx
    x, _, _ = np.meshgrid(coords, coords, coords, indexing="ij")
    k_mode = 2.0 * np.pi / L
    rho = np.sin(k_mode * x).astype(np.float32)

    sinc_1d = np.sinc(np.fft.fftfreq(n)).astype(np.float32) ** 4
    sinc_3d = sinc_1d[:, None, None] * sinc_1d[None, :, None] * sinc_1d[None, None, :grid_unsplit.kernel_hat.shape[2]]

    phi_unsplit = np.fft.irfftn(np.fft.rfftn(rho) * (grid_unsplit.kernel_hat * dx ** 3),
                                s=(n, n, n), axes=(0, 1, 2))
    phi_exact = -4.0 * np.pi * rho / (k_mode ** 2)
    sine_err = float(np.max(np.abs(phi_unsplit - phi_exact)) / np.max(np.abs(phi_exact)))

    phi_ewald = np.fft.irfftn(np.fft.rfftn(rho) * (grid_ewald.kernel_hat * sinc_3d * dx ** 3),
                              s=(n, n, n), axes=(0, 1, 2))
    phi_ewald_exact = phi_exact * math.exp(-(k_mode ** 2) * (sim.SPLIT_LENGTH_PC ** 2))
    ewald_err = float(np.max(np.abs(phi_ewald - phi_ewald_exact)) / np.max(np.abs(phi_ewald_exact)))

    # 4b. Two point masses separated by 0.35 * L: isolated matches -G*m/r^2,
    #     periodic matches exact 3D Ewald image reduction (24.93% at sep = 0.35 * L).
    sep = 0.35 * L
    pos = np.array([[-0.5 * sep, 0.0, 0.0], [0.5 * sep, 0.0, 0.0]])
    masses = np.array([1.0, 1.0])
    acc_iso, _ = sim.compute_cluster_gravity(pos, masses, [], boundary_mode="isolated")
    acc_per, _ = sim.compute_cluster_gravity(pos, masses, [], boundary_mode="periodic")
    exact_pull = 1.0 / (sep ** 2)
    iso_err = abs(abs(acc_iso[0, 0]) - exact_pull) / exact_pull
    per_drop = 1.0 - abs(acc_per[0, 0]) / abs(acc_iso[0, 0])
    ewald_exact_drop = 0.2493

    # 4c. Close two-point periodic check (r = 0.5 pc) must remain strictly attractive (no Nyquist ringing).
    pos_close = np.array([[0.0, 0.0, 0.0], [0.50, 0.0, 0.0]])
    acc_close, _ = sim.compute_cluster_gravity(pos_close, masses, [], boundary_mode="periodic")
    close_attractive = bool(acc_close[1, 0] < 0.0)

    passed = (
        (sine_err < 1.0e-5)
        and (ewald_err < 1.0e-5)
        and (iso_err < 0.02)
        and (abs(per_drop - ewald_exact_drop) < 0.01)
        and close_attractive
    )
    print(
        f"[Test 4] Boundary conditions: sine err = {sine_err:.2e}, ewald err = {ewald_err:.2e}, "
        f"iso err = {100.0*iso_err:.2f}%, periodic reduction = {100.0*per_drop:.1f}% (exact 24.9%)  "
        f"-> {'PASS' if passed else 'FAIL'}"
    )
    return passed


def test_stability_and_ellipsoidal_flattening():
    """Test 5: Isolated cluster stays virialized with zero CM drift + unbiased flattening check."""
    # 5a. Squash a real Plummer star cluster to exact true flattening 1 - c/a = 0.400.
    #     (Old spherical-aperture code reads ~0.31 here; iterative ellipsoidal tensor reads ~0.40.)
    rng = np.random.default_rng(99)
    pts, _, mass_ell, _ = sim.build_plummer_cluster(12_000, scale_a=0.12, r_max=1.50, seed=99)
    pts = pts * np.array([1.0, 0.8, 0.6])
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    pts = pts @ rot.T
    flat_meas, _ = sim.compute_remnant_shape_and_spin(
        pts, np.zeros_like(pts), mass_ell, np.ones(len(mass_ell), dtype=bool)
    )
    flat_err = abs(flat_meas - 0.400)

    # 5b. Isolated Plummer stability (250 steps, checking energy, r_half, and CM drift).
    pos, vel, masses, _ = sim.build_plummer_cluster(4000, scale_a=0.09, r_max=1.50, seed=5)
    dt = 0.004
    centers = [np.median(pos, axis=0)]
    acc, pot = sim.compute_cluster_gravity(pos, masses, centers, boundary_mode="isolated")
    e0 = float(0.5 * np.sum(masses * np.sum(vel ** 2, axis=1)) + 0.5 * np.sum(masses * pot))
    r50_start = float(np.median(np.linalg.norm(pos - centers[0], axis=1)))
    cm_start = np.average(pos, axis=0, weights=masses)

    max_drift = 0.0
    for _ in range(250):
        vel = vel + acc * (0.5 * dt)
        pos = pos + vel * dt
        centers = [np.median(pos, axis=0)]
        acc, pot = sim.compute_cluster_gravity(pos, masses, centers, boundary_mode="isolated")
        vel = vel + acc * (0.5 * dt)
        e_now = float(0.5 * np.sum(masses * np.sum(vel ** 2, axis=1)) + 0.5 * np.sum(masses * pot))
        max_drift = max(max_drift, abs(e_now - e0) / abs(e0))

    r50_end = float(np.median(np.linalg.norm(pos - centers[0], axis=1)))
    r_drift = abs(r50_end - r50_start) / r50_start
    cm_drift = float(np.linalg.norm(np.average(pos, axis=0, weights=masses) - cm_start))

    passed = (flat_err < 0.025) and (max_drift < 0.01) and (r_drift < 0.05) and (cm_drift < 1.0e-6)
    print(
        f"[Test 5] Stability & flattening: ellipsoid = {flat_meas:.3f} (true 0.400), "
        f"E drift = {100.0*max_drift:.3f}%, r_half = {100.0*r_drift:.2f}%, CM = {cm_drift:.1e} pc  "
        f"-> {'PASS' if passed else 'FAIL'}"
    )
    return passed


def test_analytical_collision_rate():
    """Test 6: Enlarged-star collision count across 500 fresh 1-step Plummer clusters (no loosening)."""
    n_clusters = 500
    n_stars = 2000
    scale_a = 0.12
    r_max = 1.50
    radius_scale = 12_000.0
    dt = 0.004

    rad_pc = sim.SOLAR_RADIUS_IN_PC * radius_scale
    radii = np.full(n_stars, rad_pc)
    # Average stellar mass for STELLAR_SPECIES (0.6*1.0 + 0.4*0.5 = 0.8 M_sun).
    m_star = 0.8 / sim.CLUSTER_MASS_SOLAR
    total_mass = n_stars * m_star

    # Analytical Plummer integral (local Maxwellian, ~2% accuracy vs full Plummer DF).
    r_grid = np.linspace(0.0, r_max, 10_000)
    phi_fac = 1.0 / np.sqrt(r_grid ** 2 + scale_a ** 2)
    n_r = (3.0 * n_stars / (4.0 * np.pi * scale_a ** 3)) * (scale_a * phi_fac) ** 5
    sigma = np.sqrt(total_mass * phi_fac / 6.0)
    d_contact = 2.0 * rad_pc
    rate_dens = 0.5 * (n_r ** 2) * (
        4.0 * math.sqrt(math.pi) * (d_contact ** 2) * sigma
        + 4.0 * math.sqrt(math.pi) * m_star * d_contact / sigma
    )
    gamma_theory = float(np.trapezoid(4.0 * np.pi * (r_grid ** 2) * rate_dens, r_grid))
    expected_hits = n_clusters * gamma_theory * dt

    counted_hits = 0
    for trial in range(n_clusters):
        pos0, vel0, masses, _ = sim.build_plummer_cluster(n_stars, scale_a=scale_a, r_max=r_max, seed=1000 + trial)
        masses[:] = m_star
        pos1 = pos0 + vel0 * dt
        hits, _ = sim.detect_collisions(pos0, vel0, pos1, masses, radii, dt, use_gravity=True)
        # Count genuine mid-step collisions (exclude any pre-touching initial overlap at t == 0).
        counted_hits += sum(1 for h in hits if h[2] > 0.0)

    rel_diff = abs(counted_hits - expected_hits) / max(expected_hits, 1.0)
    passed = (expected_hits >= 150.0) and (rel_diff < 0.15)
    print(
        f"[Test 6] Analytical collision rate ({n_clusters} fresh 1-step clusters): "
        f"measured = {counted_hits}, expected = {expected_hits:.1f} (diff = {100.0*rel_diff:.1f}%)  "
        f"-> {'PASS' if passed else 'FAIL'}"
    )
    return passed


def reference_sph_forces_python(pos, vel, mass, energy, h_init):
    """Standalone exact pure-Python/NumPy reference implementation of sph_forces.c."""
    n = len(mass)
    eta = sim.SPH_ETA
    h_max = sim.SPH_H_MAX
    soft = sim.SPH_SOFTENING
    gamma = sim.SPH_GAMMA
    alpha = sim.SPH_VISCOSITY
    target = eta ** 3

    def wendland(q):
        s = 0.5 * q
        t = np.maximum(1.0 - s, 0.0)
        norm = 495.0 / (256.0 * math.pi)
        w = norm * (t ** 6) * (1.0 + 6.0 * s + (35.0 / 3.0) * s * s)
        dw = -norm * (28.0 / 3.0) * s * (1.0 + 5.0 * s) * (t ** 5)
        return w, dw

    dx = pos[0, :, None] - pos[0, None, :]
    dy = pos[1, :, None] - pos[1, None, :]
    dz = pos[2, :, None] - pos[2, None, :]
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)

    h = np.minimum(h_init.copy(), h_max)
    rho = np.zeros(n)
    push = np.zeros(n)
    corr = np.zeros(n)
    sound = np.sqrt(gamma * (gamma - 1.0) * energy)
    balsara = np.zeros(n)

    for i in range(n):
        hi = h[i]
        for _ in range(100):
            q = dist[i] / hi
            w, dw = wendland(q)
            num_sum = float(w.sum())
            dsum = float((-q * dw / hi).sum())
            nxt = min(max(hi - (num_sum - target) / max(dsum, 1e-30), 0.8 * hi), min(1.25 * hi, h_max))
            done = abs(nxt - hi) < 1e-9 * hi
            hi = nxt
            if done:
                break
        h[i] = hi
        q = dist[i] / hi
        w, dw = wendland(q)
        m_sum = float((mass * w).sum())
        m_grad = float((-mass * q * dw).sum())
        dsum = float((-q * dw / hi).sum())
        rho[i] = m_sum / (hi ** 3)
        p_i = (gamma - 1.0) * rho[i] * energy[i]
        push[i] = p_i / (rho[i] ** 2)
        corr[i] = 0.0 if (hi >= h_max or dsum <= 1e-30) else (m_grad - 3.0 * m_sum) / (hi * dsum)

        nz = (dist[i] > 0.0) & (dw != 0.0)
        ux = np.where(nz, dx[i] / np.where(nz, dist[i], 1.0), 0.0)
        uy = np.where(nz, dy[i] / np.where(nz, dist[i], 1.0), 0.0)
        uz = np.where(nz, dz[i] / np.where(nz, dist[i], 1.0), 0.0)
        dvx, dvy, dvz = vel[0, i] - vel[0], vel[1, i] - vel[1], vel[2, i] - vel[2]
        div_v = float((mass[nz] * dw[nz] * (dvx[nz] * ux[nz] + dvy[nz] * uy[nz] + dvz[nz] * uz[nz])).sum())
        cx = float((mass[nz] * dw[nz] * (dvy[nz] * uz[nz] - dvz[nz] * uy[nz])).sum())
        cy = float((mass[nz] * dw[nz] * (dvz[nz] * ux[nz] - dvx[nz] * uz[nz])).sum())
        cz = float((mass[nz] * dw[nz] * (dvx[nz] * uy[nz] - dvy[nz] * ux[nz])).sum())
        curl_mag = math.sqrt(cx * cx + cy * cy + cz * cz)
        balsara[i] = abs(div_v) / (abs(div_v) + curl_mag + 1e-4 * sound[i] * m_sum)

    # Gravity + hydro forces.
    inv_r_soft = 1.0 / np.sqrt(dist * dist + soft * soft)
    pot = -(mass[None, :] * inv_r_soft).sum(axis=1) + mass / soft
    grav = mass[None, :] * (inv_r_soft ** 3)
    acc = np.vstack([-(grav * dx).sum(axis=1), -(grav * dy).sum(axis=1), -(grav * dz).sum(axis=1)])
    heat = np.zeros(n)

    for i in range(n):
        nz = dist[i] > 0.0
        r = dist[i, nz]
        ux, uy, uz = dx[i, nz] / r, dy[i, nz] / r, dz[i, nz] / r
        closing = (vel[0, i] - vel[0, nz]) * ux + (vel[1, i] - vel[1, nz]) * uy + (vel[2, i] - vel[2, nz]) * uz
        _, gi = wendland(r / h[i])
        _, gj = wendland(r / h[nz])
        gi /= h[i] ** 4
        gj /= h[nz] ** 4
        fi = push[i] * (mass[nz] - corr[i]) * gi
        fj = push[nz] * (mass[i] - corr[nz]) * gj * (mass[nz] / mass[i])
        sig = sound[i] + sound[nz] - 3.0 * closing
        visc = np.where(
            closing < 0.0,
            -alpha * sig * closing / (rho[i] + rho[nz]) * 0.5 * (balsara[i] + balsara[nz]) * mass[nz] * 0.5 * (gi + gj),
            0.0,
        )
        tot = fi + fj + visc
        acc[0, i] -= float((tot * ux).sum())
        acc[1, i] -= float((tot * uy).sum())
        acc[2, i] -= float((tot * uz).sum())
        heat[i] = float(((fi + 0.5 * visc) * closing).sum())

    return h, rho, acc, pot, heat


def test_sph_standalone():
    """Test 7: Standalone exact reference match for sph_forces.c, conservation & safety guards."""
    rng = np.random.default_rng(77)

    # 7a. Bit-accurate check vs. independent pure-Python reference (N = 120, 10:1 mass ratio).
    n_ref = 120
    pos_r = rng.normal(0.0, 0.45, size=(3, n_ref))
    vel_r = rng.normal(0.0, 0.30, size=(3, n_ref))
    mass_r = rng.uniform(1.0, 10.0, size=n_ref)
    mass_r /= mass_r.sum()
    eng_r = rng.uniform(0.2, 0.9, size=n_ref)
    h_init = np.full(n_ref, 0.05)

    st_ref = sim.make_sph_state(pos_r, vel_r, eng_r, mass_r)
    h_py, rho_py, acc_py, pot_py, heat_py = reference_sph_forces_python(pos_r, vel_r, mass_r, eng_r, h_init)

    ref_err = float(max(
        np.linalg.norm(st_ref["h"] - h_py) / np.linalg.norm(h_py),
        np.linalg.norm(st_ref["density"] - rho_py) / np.linalg.norm(rho_py),
        np.linalg.norm(st_ref["acceleration"] - acc_py) / np.linalg.norm(acc_py),
        np.linalg.norm(st_ref["potential"] - pot_py) / np.linalg.norm(pot_py),
        np.linalg.norm(st_ref["heating"] - heat_py) / max(np.linalg.norm(heat_py), 1.0e-12),
    ))

    # 7b. Exact Newton's 3rd law momentum, angular momentum & 40-step energy conservation (N = 600).
    shell_radii = [0.18, 0.35, 0.52, 0.70, 0.88]
    shell_counts = [40, 80, 120, 160, 200]
    shell_masses = [8.0, 4.0, 2.5, 1.5, 1.0]
    pos = np.concatenate([r * sim.fibonacci_sphere(c, rng) for r, c in zip(shell_radii, shell_counts)], axis=1)
    mass = np.concatenate([np.full(c, m) for c, m in zip(shell_counts, shell_masses)])
    mass /= mass.sum()
    vel = rng.normal(0.0, 0.05, size=pos.shape)
    energy = np.full(len(mass), 0.25)

    state = sim.make_sph_state(pos, vel, energy, mass)
    m_acc = mass[None, :] * state["acceleration"]
    f_scale = float(np.sum(mass * np.linalg.norm(state["acceleration"], axis=0)))
    lin_err = float(np.linalg.norm(m_acc.sum(axis=1))) / max(f_scale, 1.0e-12)
    torques = np.cross(state["positions"].T, m_acc.T)
    ang_err = float(np.linalg.norm(torques.sum(axis=0))) / max(float(np.sum(np.linalg.norm(torques, axis=1))), 1.0e-12)

    def total_energy(st):
        return float(
            0.5 * np.sum(st["mass"] * np.sum(st["velocities"] ** 2, axis=0))
            + np.sum(st["mass"] * st["energy"])
            + 0.5 * np.sum(st["mass"] * st["potential"])
        )

    e0 = total_energy(state)
    max_e_drift = 0.0
    for _ in range(40):
        sim.step_sph_state(state, 0.5 * state["dt"])
        max_e_drift = max(max_e_drift, abs(total_energy(state) - e0) / abs(e0))

    # 7c. Verify safety guard rejects under-resolved SPH runs (< 1,000 points/star).
    guard_ok = False
    try:
        sim.run_star_collision_replay({"hit_id": 1}, 300, 12.0, 2.5, 0.1, "/tmp", "guard")
    except ValueError:
        guard_ok = True

    passed = (
        (ref_err < 1.0e-12) and (lin_err < 1.0e-12) and (ang_err < 1.0e-12)
        and (max_e_drift < 1.0e-3) and guard_ok
    )
    print(
        f"[Test 7] SPH standalone: vs Py ref = {ref_err:.1e}, mom = {lin_err:.1e}, "
        f"ang = {ang_err:.1e}, 40-step E drift = {100.0*max_e_drift:.4f}%, guard = {'OK' if guard_ok else 'FAIL'}  "
        f"-> {'PASS' if passed else 'FAIL'}"
    )
    return passed


def test_two_clusters_offgrid_and_replay_rules():
    """Test 8: Two-cluster FFT accuracy, off-grid monopole/reaction, & SPH orbit/merged rules."""
    # 8a. Two overlapping/approaching/coalesced clusters (incl. sep < 0.05 midpoint switch & fade zone)
    #     vs. exact O(N^2) direct gravity.
    worst_two_err = 0.0
    worst_fade_err = 0.0
    for sep in (0.90, 0.20, 0.03):
        pos, _, masses, _, cid = sim.build_two_cluster_merger(
            n_each=1500, scale_a=0.09, r_max=1.50, separation=sep,
            pericenter=min(0.18, 0.5 * sep), speed_fraction=0.90, seed=12
        )
        centers = sim.cluster_centers(pos, np.ones(len(masses), dtype=bool), cid)
        acc_fft, _ = sim.compute_cluster_gravity(pos, masses, centers, boundary_mode="isolated")
        acc_ref, _ = direct_newton_gravity(pos, masses)
        d0 = np.linalg.norm(pos - centers[0], axis=1)
        d1 = np.linalg.norm(pos - centers[1], axis=1)
        in_core = (d0 < 0.30) | (d1 < 0.30)
        in_fade = ((d0 >= 0.30) & (d0 < sim.FINE_OUTER_PC)) | ((d1 >= 0.30) & (d1 < sim.FINE_OUTER_PC))
        rel = np.linalg.norm(acc_fft - acc_ref, axis=1) / np.maximum(np.linalg.norm(acc_ref, axis=1), 1.0e-12)
        worst_two_err = max(worst_two_err, 100.0 * float(np.median(rel[in_core])))
        if in_fade.any():
            worst_fade_err = max(worst_fade_err, 100.0 * float(np.median(rel[in_fade])))

    # 8b. Off-grid stars outside COARSE_BOX_PC (+/- 4 pc): verify monopole pull & net momentum balance.
    pos_c, _, mass_c, _ = sim.build_plummer_cluster(1000, scale_a=0.09, r_max=1.0, seed=31)
    far_pos = np.array([[5.5, 0.0, 0.0], [-5.2, 1.0, -0.8], [0.0, 6.0, 0.5], [0.3, -0.5, -5.8]])
    far_mass = np.full(4, float(mass_c.mean()))
    pos_all = np.vstack([pos_c, far_pos])
    mass_all = np.concatenate([mass_c, far_mass])
    centers_c = [np.median(pos_c, axis=0)]
    acc_all, _ = sim.compute_cluster_gravity(pos_all, mass_all, centers_c, boundary_mode="isolated")
    acc_ref_all, _ = direct_newton_gravity(pos_all, mass_all)
    off_err = 100.0 * float(np.max(
        np.linalg.norm(acc_all[-4:] - acc_ref_all[-4:], axis=1)
        / np.linalg.norm(acc_ref_all[-4:], axis=1)
    ))
    net_mom_off = float(np.linalg.norm((mass_all[:, None] * acc_all).sum(axis=0))) / float(
        np.sum(mass_all * np.linalg.norm(acc_all, axis=1))
    )

    # 8c. SPH replay initial orbit geometry (exact rp_solar and v_inf_kms) + merged threshold sanity.
    m1, m2, r1, r2 = 1.0, 0.5, 1.0, 0.37
    rp_target, v_inf_target = 0.45, 15.0
    start_sep = 2.0 * (r1 + r2)
    m_tot = m1 + m2
    v_inf_code = v_inf_target / sim.SPH_VEL_KMS
    v_rel = math.sqrt(v_inf_code ** 2 + 2.0 * m_tot / start_sep)
    v_tan = (rp_target / start_sep) * math.sqrt(v_inf_code ** 2 + 2.0 * m_tot / rp_target)
    v_rad = math.sqrt(max(v_rel ** 2 - v_tan ** 2, 0.0))
    energy_orb = 0.5 * (v_rad ** 2 + v_tan ** 2) - m_tot / start_sep
    ang_mom = start_sep * v_tan
    ecc = math.sqrt(1.0 + 2.0 * energy_orb * (ang_mom ** 2) / (m_tot ** 2))
    rp_check = (ang_mom ** 2) / (m_tot * (1.0 + ecc))
    v_inf_check = math.sqrt(2.0 * energy_orb) * sim.SPH_VEL_KMS
    orbit_err = max(abs(rp_check - rp_target) / rp_target, abs(v_inf_check - v_inf_target) / v_inf_target)
    merge_rule_ok = (0.21 < sim.SPH_MERGED_SEP_SOLAR < 0.70)

    # 8d. Rotating cluster v_rot/sigma check (true 0.50) + mini end-to-end run_cluster_merger smoke test.
    rng_rot = np.random.default_rng(77)
    p_rot, _, m_rot, _ = sim.build_plummer_cluster(4000, scale_a=0.12, r_max=1.50, seed=77)
    cr = np.hypot(p_rot[:, 0], p_rot[:, 1])
    inv_cr = 1.0 / np.maximum(cr, 1.0e-12)
    v_rot_test = rng_rot.normal(0.0, 1.0, p_rot.shape)
    v_rot_test[:, 0] += 0.50 * (-p_rot[:, 1] * inv_cr)
    v_rot_test[:, 1] += 0.50 * (p_rot[:, 0] * inv_cr)
    _, vrot_meas = sim.compute_remnant_shape_and_spin(p_rot, v_rot_test, m_rot, np.ones(len(m_rot), dtype=bool))
    vrot_ok = abs(vrot_meas - 0.50) < 0.05

    import os, tempfile, shutil
    tmp_dir = tempfile.mkdtemp(prefix="val_merger_")
    try:
        mini_cfg = {
            "run_name": "mini", "stars_per_cluster": 150, "plummer_scale_pc": 0.09,
            "cluster_cutoff_pc": 1.50, "initial_separation_pc": 1.50, "pericenter_pc": 0.18,
            "approach_speed_fraction": 0.90, "duration_myr": 0.01, "time_step_code": 0.004,
            "save_frame_every": 4, "boundary_mode": "isolated", "random_seed": 1,
        }
        sim.run_cluster_merger(mini_cfg, tmp_dir)
        hist = np.genfromtxt(os.path.join(tmp_dir, "history_mini.csv"), delimiter=",", names=True)
        expected_steps = round(0.01 / sim.CLUSTER_TIME_MYR / 0.004)
        final_step_ok = int(hist["step"][-1]) == expected_steps
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    passed = (
        (worst_two_err < 2.0) and (worst_fade_err < 2.0) and (off_err < 1.5)
        and (net_mom_off < 1.0e-12) and (orbit_err < 1.0e-12)
        and merge_rule_ok and vrot_ok and final_step_ok
    )
    print(
        f"[Test 8] Two-cluster, fade-zone, v/sigma & merger: core={worst_two_err:.2f}%, "
        f"fade={worst_fade_err:.2f}%, off-grid={off_err:.2f}%, v/sig={vrot_meas:.3f}, "
        f"final_step={'OK' if final_step_ok else 'FAIL'}  -> {'PASS' if passed else 'FAIL'}"
    )
    return passed


def main():
    print("=== Running Standalone Verification Suite for Rebuild/ ===")
    results = [
        test_kepler_transit_time(),
        test_detector_recall(),
        test_fft_vs_direct_gravity(),
        test_boundary_conditions(),
        test_stability_and_ellipsoidal_flattening(),
        test_analytical_collision_rate(),
        test_sph_standalone(),
        test_two_clusters_offgrid_and_replay_rules(),
    ]
    n_pass = sum(results)
    print(f"\nSummary: {n_pass}/{len(results)} tests passed.")
    if n_pass != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
