"""Compare FFT gravity with exact pairwise gravity (report Section 1.3.1).

Runs the report's merger (random seed 46, two clusters of 15,000 stars) twice from identical starting positions and
velocities: once with the simulation's two-level FFT gravity, and once with exact pairwise gravity from direct.c.
Both runs use the same kick-drift-kick steps (dt = 0.004 code units) and the same softening (0.01 parsecs), and star
mergers are switched off, so the two runs differ only in how gravity is computed.

Every 10 steps (and after the first step) it writes one row of divergence_<tag>.csv:
  - each star's distance from its twin in the other run, as the average over all stars and for the median star;
  - that distance divided by the star's distance from its cluster centre in the pairwise run (the relative error),
    as the average, the median and the 90th percentile;
  - the distance between the two cluster centres, in each run.
Every 50 steps it also saves all star positions to pos_<tag>_<step>.npz, which centre_shift.py reads.

Usage, from this folder, after compiling direct.c:
  gcc -O3 -march=native -fopenmp -shared -fPIC direct.c -o direct.so
  PYTHONPATH=../simulation python3 compare_fft_pairwise.py simulate 192 prod192 900    # fine cells 0.01 parsecs
  PYTHONPATH=../simulation python3 compare_fft_pairwise.py simulate 288 fixed288 900   # fine cells 0.0067 parsecs
Arguments: simulation module name, fine-grid cells per side, output tag, number of steps.
"""
import ctypes
import importlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.004             # time step in code units (596 years), the same as the simulation
SOFTENING_PC = 0.01    # gravitational softening in parsecs, the same in both runs
RECORD_EVERY = 10      # steps between rows of the CSV file
SNAPSHOT_EVERY = 50    # steps between saved position snapshots


def as_c_pointer(array):
    """Hand a NumPy array of doubles to C without copying it."""
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def main():
    module_name, fine_cells, tag, n_steps = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])

    # The simulation code, which provides the starting clusters, the cluster centres and the FFT gravity.
    sim = importlib.import_module(module_name)
    sim.FFT_THREADS = 6
    if fine_cells != sim.FINE_CELLS:
        # Finer-cell test: change only the fine-grid resolution and keep the softening at 0.01 parsecs,
        # so that any change in the results comes from the cell size alone.
        sim.FINE_CELLS = fine_cells
        sim.CLUSTER_SOFTENING_PC = SOFTENING_PC

    # Exact pairwise gravity, compiled from direct.c.
    pairwise_lib = ctypes.CDLL(os.path.join(HERE, "direct.so"))

    # The report's starting conditions: two Plummer clusters of 15,000 stars each (scale radius 0.09 parsecs, cut off at
    # 1.5 parsecs), 3.5 parsecs apart, approaching at 0.9 of their escape speed and aimed to pass 0.18 parsecs apart.
    positions, velocities, masses, _, cluster_id = sim.build_two_cluster_merger(15000, 0.09, 1.5, 3.5, 0.18, 0.9, seed=46)
    masses = np.ascontiguousarray(masses)
    active = np.ones(len(masses), bool)   # no star is ever removed, because mergers are switched off

    def fft_gravity(pos):
        """Accelerations from the simulation's two-level FFT gravity, with fine grids on the current cluster centres."""
        centres = sim.cluster_centers(pos, active, cluster_id)
        return sim.compute_cluster_gravity(pos, masses, centres, "isolated")[0]

    def pairwise_gravity(pos):
        """Accelerations from exact pairwise gravity: every star pulls on every other star."""
        pos = np.ascontiguousarray(pos)
        acc = np.empty_like(pos)
        pairwise_lib.pairwise_acc(len(masses), as_c_pointer(pos), as_c_pointer(masses),
                                  ctypes.c_double(SOFTENING_PC), as_c_pointer(acc))
        return acc

    # Each run keeps its own positions, velocities and current accelerations, starting from the same state.
    runs = {}
    for name, gravity in (("fft", fft_gravity), ("pair", pairwise_gravity)):
        pos, vel = positions.copy(), velocities.copy()
        runs[name] = {"pos": pos, "vel": vel, "gravity": gravity, "acc": gravity(pos)}
    print("fine cells %.5f parsecs, softening %.3f parsecs"
          % (sim.get_grid("fine").cell_size, sim.CLUSTER_SOFTENING_PC), flush=True)

    out = open(os.path.join(HERE, f"divergence_{tag}.csv"), "w")
    out.write("step,time_kyr,mean_dr_pc,median_dr_pc,mean_rel,median_rel,p90_rel,sep_fft_pc,sep_pair_pc\n")

    def record(step):
        """Write one CSV row comparing the two runs; every SNAPSHOT_EVERY steps also save all positions."""
        pos_fft, pos_pair = runs["fft"]["pos"], runs["pair"]["pos"]

        # Each star's distance from its twin: the length of the vector from its pairwise position to its FFT position.
        dist_from_twin = np.linalg.norm(pos_fft - pos_pair, axis=1)

        # Relative error: divide by the star's distance from its own cluster's centre in the pairwise run.
        # A cluster's centre is the median position of its stars, taken coordinate by coordinate.
        centres_pair = sim.cluster_centers(pos_pair, active, cluster_id)
        own_centre = np.where(cluster_id[:, None] == 0, centres_pair[0], centres_pair[1])
        rel_error = dist_from_twin / np.linalg.norm(pos_pair - own_centre, axis=1)

        # Separation of the two cluster centres, in each run.
        centres_fft = sim.cluster_centers(pos_fft, active, cluster_id)
        sep_fft = np.linalg.norm(centres_fft[0] - centres_fft[1])
        sep_pair = np.linalg.norm(centres_pair[0] - centres_pair[1])

        if step % SNAPSHOT_EVERY == 0:
            np.savez_compressed(os.path.join(HERE, f"pos_{tag}_{step:04d}.npz"),
                                fft=pos_fft, pair=pos_pair, cid=cluster_id)
        time_kyr = step * DT * sim.CLUSTER_TIME_MYR * 1e3
        out.write("%d,%.3f,%.4e,%.4e,%.4e,%.4e,%.4e,%.5f,%.5f\n"
                  % (step, time_kyr, dist_from_twin.mean(), np.median(dist_from_twin),
                     rel_error.mean(), np.median(rel_error), np.percentile(rel_error, 90), sep_fft, sep_pair))
        out.flush()

    record(0)
    for step in range(1, n_steps + 1):
        for run in runs.values():
            # Kick-drift-kick, the same scheme as the simulation:
            run["vel"] += 0.5 * DT * run["acc"]        # kick: the first half of the step's velocity change
            run["pos"] += DT * run["vel"]              # drift: move a full step at the mid-step velocity
            run["acc"] = run["gravity"](run["pos"])    # gravity at the new positions
            run["vel"] += 0.5 * DT * run["acc"]        # kick: the second half of the velocity change
        if step == 1 or step % RECORD_EVERY == 0:
            record(step)
        if step % 100 == 0:
            print("step", step, flush=True)
    out.close()
    print("done")


if __name__ == "__main__":
    main()
