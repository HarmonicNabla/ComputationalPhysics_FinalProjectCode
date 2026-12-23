"""Compare our collisions with published ones. Usage: python3 compare.py

Lombardi, Rasio & Shapiro (1995), arXiv:astro-ph/9511074, Tables 1, 2 and 3: two equal n = 3 stars on
the same kind of orbit, 30,000 particles, an independent SPH code.

Limits, written down before our runs had finished:
  escaped mass    within 1 percentage point for the head-on case, 0.5 for the others
  passes          the same number
  spin            kinetic / gravitational energy of the merged star within 0.02
  velocity        of the merged star, for the half-mass case: within 20%
"""
import os

import numpy as np
from scipy.signal import find_peaks

from measure import potential

#        our run             paper case, r_p/(R1+R2)  escaped passes spin  polar, equatorial radius holding 90% and 95%
PAPER = {"10000_aim0.0": ("A, 0.00", 0.064, 1, 0.00, (1.2, 1.2), (2.0, 2.0)),
         "10000_aim0.5": ("B, 0.25", 0.023, 3, 0.07, (1.6, 2.5), (2.6, 4.0)),
         "10000":        ("-, 0.375", None, None, None, None, None),
         "10000_aim1.0": ("C, 0.50", 0.012, 4, 0.12, (1.2, 2.5), (2.1, 3.8)),
         "10000_aim0.0_mass0.5": ("G, 0.00, half-mass second star", 0.056, 1, 0.00, (0.9, 1.0), (1.5, 1.5))}
PAPER_VELOCITY = {"10000_aim0.0_mass0.5": -0.029 * 436.8}     # km/s along x; zero for equal stars


def find_bound(frame, mass):
    """Their rule: gas is held if motion + gravity + heat + pressure/density is below zero,
    measured relative to the gas that is held. Repeat until nothing changes."""
    bound = np.full(len(mass), True)
    pull_of_all = potential(frame[:, :3], mass)
    for _ in range(50):
        drift = np.average(frame[bound, 3:6], axis=0, weights=mass[bound])
        removed = pull_from(frame[~bound, :3], mass[~bound], frame[:, :3])
        removed[~bound] += mass[~bound] / 0.02              # pull_of_all already excludes self-potential
        pull = pull_of_all - removed
        now = 0.5 * ((frame[:, 3:6] - drift)**2).sum(1) + pull + 5 / 3 * frame[:, 6] < 0
        if (now == bound).all():
            break
        bound = now
    return bound


def pull_from(sources, source_mass, positions, softening=0.02):
    """Gravitational energy per unit mass that the few escaped parcels cause everywhere."""
    result = np.zeros(len(positions))
    for place, mass in zip(sources, source_mass):
        result -= mass / np.sqrt(((positions - place)**2).sum(1) + softening**2)
    return result


def count_passes(gravitational, separation):
    """Their rule: each dip in gravitational energy is a pass, until the peak after a dip is lower
    than the peak before it. That dip was the final merging. Wiggles below 0.1 are ignored.
    (This was 0.05 at first. A ripple of 0.051 while the stars were far apart was then counted as a
    pass for aim 0.5. Any value from 0.075 to 0.15 gives the same answers for all our runs.)
    If the cores never move apart again after the first hit, that is one pass."""
    first_hit = np.argmax(separation < 1.2)
    if separation[first_hit + np.argmin(separation[first_hit:first_hit + 20]):].max() < 1:
        return 1
    peaks = gravitational[find_peaks(gravitational, prominence=0.1)[0]]
    lower = np.flatnonzero(np.diff(peaks) < 0)
    return lower[0] + 2 if len(lower) else None


def shape(frame, mass, fraction):
    """Polar and equatorial radius of the density surface that holds this fraction of the mass."""
    centre = np.average(frame[:, :3], axis=0, weights=mass * frame[:, 7])
    x, y, z = (frame[:, :3] - centre).T
    order = np.argsort(-frame[:, 7])
    level = frame[order[np.searchsorted(np.cumsum(mass[order]), fraction * mass.sum())], 7]
    near = np.abs(np.log(frame[:, 7] / level)) < 0.2
    inverse = np.linalg.lstsq(np.array([x**2 + y**2, z**2])[:, near].T, np.ones(near.sum()), rcond=None)[0]
    return 1 / np.sqrt(inverse[1]), 1 / np.sqrt(inverse[0])


def main():
    for name, (case, lost, passes, spin, size90, size95) in PAPER.items():
        if not os.path.exists(f"output/history_{name}.csv"):
            continue
        history = np.genfromtxt(f"output/history_{name}.csv", delimiter=",", names=True)
        frames = np.load(f"output/frames_{name}.npy", mmap_mode="r")
        mass = np.load(f"output/mass_{name}.npy")
        last = len(history) - 1
        print(f"case {case}: our run ends at time {history['time'][last]:.0f}")
        for k in (last - 100, last - 50, last):
            frame = np.array(frames[k], float)
            bound = find_bound(frame, mass)
            print(f"  escaped at time {history['time'][k]:5.1f}: {1 - mass[bound].sum() / mass.sum():.2%}")
        held, weight = frame[bound], mass[bound]
        drift = np.average(held[:, 3:6], axis=0, weights=weight)
        kinetic = 0.5 * (weight[:, None] * (held[:, 3:6] - drift)**2).sum()
        pull = -0.5 * (weight * potential(held[:, :3], weight)).sum()
        print(f"  escaped {1 - weight.sum() / mass.sum():.2%} (paper {lost}), passes {count_passes(history['gravitational'], history['separation'])} "
              f"(paper {passes}), spin {kinetic / pull:.3f} (paper {spin})")
        velocity = ", ".join(f"{436.8 * v:.1f}" for v in drift)
        print(f"  velocity of the merged star ({velocity}) km/s (paper {PAPER_VELOCITY.get(name, 0):.1f} along x)")
        for fraction, paper in ((0.9, size90), (0.95, size95)):
            polar, equator = shape(held, weight, fraction)
            print(f"  surface holding {fraction:.0%}: polar {polar:.1f}, equatorial {equator:.1f} (paper {paper})")
        total = history["kinetic"] + history["thermal"] + history["gravitational"]
        print(f"  energy drift {np.abs(total / total[0] - 1).max():.2%} (paper: within 2% for their case E)")


if __name__ == "__main__":
    main()
