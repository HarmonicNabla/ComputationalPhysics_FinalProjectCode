"""Split each star's FFT error into a whole-cluster part and a within-cluster part (report Section 1.3.1).

Reads the position snapshots pos_prod192_<step>.npz that compare_fft_pairwise.py writes every 50 steps. For each
snapshot it prints the shift of each cluster's centre (median position) between the FFT and pairwise runs, divided by
the median star's distance from its pairwise twin, taking the larger of the two clusters.
"""
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STEP_KYR = 0.596  # one time step (0.004 code units) in thousand years

ratios = []
for path in sorted(glob.glob(os.path.join(HERE, "pos_prod192_*.npz"))):
    step = int(path[-8:-4])
    if step == 0:  # both runs start from identical positions, so every error is zero
        continue
    snap = np.load(path)
    fft, pair, cluster = snap["fft"], snap["pair"], snap["cid"]
    worst = 0.0
    for k in (0, 1):
        in_cluster = cluster == k
        centre_shift = np.linalg.norm(np.median(fft[in_cluster], axis=0) - np.median(pair[in_cluster], axis=0))
        median_error = np.median(np.linalg.norm(fft[in_cluster] - pair[in_cluster], axis=1))
        worst = max(worst, centre_shift / median_error)
    ratios.append(worst)
    print(f"t = {step * STEP_KYR:6.1f} kyr   centre shift / median star error = {worst:.3f}")

if ratios:
    ratios = np.array(ratios)
    print(f"largest {ratios.max():.3f}, median {np.median(ratios):.3f}, "
          f"snapshots under 0.1: {100 * np.mean(ratios < 0.1):.0f}%")
else:
    print("No snapshots found: run compare_fft_pairwise.py first.")
