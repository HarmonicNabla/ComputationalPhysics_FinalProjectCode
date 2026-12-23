"""Resolution convergence study for an off-center unequal-mass stellar collision:
  1.0 M_sun (n=3) + 0.5 M_sun (n=1.5), closest approach r_p = 0.25 R_sun (r_p/d = 0.18),
  parabolic fall from 4.0 R_sun, simulated for a fixed 12.0 hours (27.12 SPH time units).

Why this scenario is informative:
  - Unequal masses + off-center impact give non-zero mass loss, non-zero recoil kick in both
    vx and vy, and non-zero spin/expansion, while vz = 0 by orbital-plane symmetry (a built-in
    numerical symmetry check).
  - Deep enough (r_p/d = 0.18) to merge well inside 12 hours at every resolution.

Runs N = 2500, 5000, 7500, 10000, 12500 points per star and records only key remnant results
to convergence_study/results.csv (no large frame dumps).
"""
import csv
import os
import sys
import time as clock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPH_DIR = os.path.abspath(os.path.join(HERE, "..", "star_collision_v2"))
sys.path.insert(0, SPH_DIR)

import compare as sph_compare
import sph
import star as sph_star

HOURS = 0.4425
KMS = 436.8
M1, M2 = 1.0, 0.5
RP_SOLAR = 0.25             # r_p / (R1 + R2) = 0.25 / 1.37 = 0.182
START_SEP = 4.0             # solar radii
END_HOURS = 12.0
END_TIME = END_HOURS / HOURS
COUNTS = [2500, 5000, 7500, 10000, 12500]


def set_up_scenario(count):
    """Build two settled stars (1.0 + 0.5 M_sun) on the fixed off-center parabolic orbit."""
    p1, u1, m1 = sph_star.build_star(count, M1)
    p2, u2, m2 = sph_star.build_star(count, M2)
    total = M1 + M2
    speed = np.sqrt(2.0 * total / START_SEP)
    sideways = np.sqrt(2.0 * total * RP_SOLAR) / START_SEP
    inward = np.sqrt(speed**2 - sideways**2)

    q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1

    offset = np.array([[START_SEP], [0.0], [0.0]])
    velocity = np.array([[-inward], [sideways], [0.0]])
    s1, s2 = M2 / total, M1 / total

    pos = np.concatenate([p1 + s1 * offset, q @ p2 - s2 * offset], axis=1)
    vel = np.concatenate([
        np.repeat(s1 * velocity, len(m1), axis=1),
        np.repeat(-s2 * velocity, len(m2), axis=1),
    ], axis=1)
    u = np.concatenate([u1, u2])
    m = np.concatenate([m1, m2])
    return sph.make_gas(pos, vel, u, m), len(m1)


def run_one(count):
    print(f"\n=== Convergence run: N = {count} points/star ({2*count} total), 12.0 h ===", flush=True)
    t_build = clock.time()
    gas, first = set_up_scenario(count)
    build_s = clock.time() - t_build
    n_total = len(gas.mass)
    e0 = sum(sph.energies(gas))
    max_drift = 0.0

    t_sim = clock.time()
    t, steps = 0.0, 0
    next_log = 4.0
    while t < END_TIME - 1e-9:
        dt = min(gas.time_step, END_TIME - t)
        sph.step(gas, dt)
        t += dt
        steps += 1
        if t >= next_log or t >= END_TIME - 1e-9:
            e_now = sum(sph.energies(gas))
            drift = abs(e_now / e0 - 1.0)
            max_drift = max(max_drift, drift)
            if t >= next_log:
                print(f"  t={t:5.1f} ({t*HOURS:4.1f} h)  steps={steps:5d}  drift={drift:.3%}  elapsed={clock.time()-t_sim:.0f}s", flush=True)
                next_log += 6.0
    sim_s = clock.time() - t_sim

    frame = np.vstack([gas.positions, gas.velocities, gas.energy, gas.density, gas.h]).T
    bound = sph_compare.find_bound(frame, gas.mass)
    held, w = frame[bound], gas.mass[bound]
    m_rem = float(w.sum())
    esc_pct = 100.0 * (1.0 - m_rem / float(gas.mass.sum()))
    v_kick = np.average(held[:, 3:6], axis=0, weights=w) * KMS
    v_mag = float(np.linalg.norm(v_kick))
    centre = np.average(held[:, :3], axis=0, weights=w * held[:, 7])
    rad = np.linalg.norm(held[:, :3] - centre, axis=1)
    order = np.argsort(rad)
    r90 = float(np.interp(0.90, np.cumsum(w[order]) / w.sum(), rad[order]))
    e_drift_pct = 100.0 * max_drift

    row = dict(
        n_per_star=count,
        n_total=n_total,
        steps=steps,
        build_s=round(build_s, 1),
        sim_s=round(sim_s, 1),
        m_rem_solar=round(m_rem, 6),
        escaped_pct=round(esc_pct, 4),
        vx_kms=round(float(v_kick[0]), 4),
        vy_kms=round(float(v_kick[1]), 4),
        vz_kms=round(float(v_kick[2]), 4),
        v_mag_kms=round(v_mag, 4),
        r90_solar=round(r90, 4),
        energy_drift_pct=round(e_drift_pct, 5),
    )
    print(f"  DONE N={count}: sim={sim_s:.1f}s (build={build_s:.1f}s), M={m_rem:.4f} M_sun (esc {esc_pct:.2f}%), "
          f"v=({v_kick[0]:+.2f}, {v_kick[1]:+.2f}, {v_kick[2]:+.2f}) km/s (|v|={v_mag:.2f}), "
          f"r90={r90:.3f} R_sun, drift={e_drift_pct:.3f}%", flush=True)
    return row


def main():
    csv_path = os.path.join(HERE, "results.csv")
    done_counts = set()
    rows = []
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                done_counts.add(int(r["n_per_star"]))
                rows.append(r)

    fields = ["n_per_star", "n_total", "steps", "build_s", "sim_s", "m_rem_solar", "escaped_pct",
              "vx_kms", "vy_kms", "vz_kms", "v_mag_kms", "r90_solar", "energy_drift_pct"]

    for count in COUNTS:
        if count in done_counts:
            print(f"Skipping N={count} (already in results.csv)")
            continue
        row = run_one(count)
        rows.append(row)
        rows.sort(key=lambda r: int(r["n_per_star"]))
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
