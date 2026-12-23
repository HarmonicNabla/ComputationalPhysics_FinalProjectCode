"""Print what happened in a finished run. Usage: python3 measure.py <name of the run, such as 10000>"""
import sys

import numpy as np
from scipy.signal import argrelextrema

HOURS, KM_PER_S = 0.4425, 436.8
KELVIN = 0.6 * 1.6735e-27 / 1.380649e-23 * (KM_PER_S * 1000)**2
MERGED_SEPARATION = 0.2     # solar radii


def potential(positions, mass, softening=0.02):
    """Gravitational energy per unit mass at every parcel."""
    result, squared = np.empty(len(mass)), (positions**2).sum(1)
    for start in range(0, len(mass), 500):
        rows = slice(start, start + 500)
        gap2 = squared[rows, None] + squared - 2 * positions[rows] @ positions.T
        result[rows] = -(mass / np.sqrt(gap2.clip(0) + softening**2)).sum(1) + mass[rows] / softening
    return result


def first_star(mass):
    """True for the parcels of the first star. They come first and add up to one solar mass."""
    return np.arange(len(mass)) <= np.searchsorted(np.cumsum(mass), 1 - 1e-9)


def escaped(frame, mass):
    """Share of all mass that gravity cannot hold: from motion alone, and with heat counted too."""
    energy = 0.5 * (frame[:, 3:6]**2).sum(1) + potential(frame[:, :3], mass)
    return mass[energy > 0].sum() / mass.sum(), mass[energy + frame[:, 6] > 0].sum() / mass.sum()


def main(name):
    history = np.genfromtxt(f"output/history_{name}.csv", delimiter=",", names=True)
    frames = np.load(f"output/frames_{name}.npy", mmap_mode="r")[:len(history)]
    mass = np.load(f"output/mass_{name}.npy")
    hours, separation = history["time"] * HOURS, history["separation"]
    for label, compare in [("closest", np.less), ("farthest", np.greater)]:
        for k in argrelextrema(separation, compare, order=8)[0]:
            if separation[k] > MERGED_SEPARATION:
                print(f"  {label} point: {separation[k]:.2f} solar radii at {hours[k]:.2f} hours")
    apart = np.flatnonzero(separation > MERGED_SEPARATION)[-1]
    print(f"merged (cores closer than {MERGED_SEPARATION} for good): "
          + (f"{hours[apart + 1]:.1f} hours" if apart + 1 < len(hours) else "not by the end"))
    hottest = np.array([frame[:, 6].max() for frame in frames]) * KELVIN * 2 / 3 / 1e6
    print(f"hottest parcel: start {hottest[0]:.1f}, peak {hottest.max():.1f} million K at {hours[hottest.argmax()]:.2f} hours")
    for k in (len(frames) // 2, len(frames) - 1):
        motion, with_heat = escaped(np.array(frames[k], float), mass)
        print(f"escaped mass at {hours[k]:.1f} hours: {motion:.2%} (heat counted: {with_heat:.2%})")
    for k in (0, len(frames) - 1):
        frame = np.array(frames[k], float)
        members = first_star(mass) if k == 0 else np.full(len(mass), True)
        centre = np.average(frame[members, :3], axis=0, weights=(mass * frame[:, 7])[members])
        radius = np.linalg.norm(frame[members, :3] - centre, axis=1)
        order = np.argsort(radius)
        inside = np.cumsum(mass[members][order]) / mass[members].sum()
        print(f"radii holding 50%, 90%, 99% of the mass at {hours[k]:.1f} hours:",
              np.interp([0.5, 0.9, 0.99], inside, radius[order]).round(2))
    total = history["kinetic"] + history["thermal"] + history["gravitational"]
    if abs(history["spin"][0]) > 1e-12:
        spin_text = f"spin drift {np.abs(history['spin'] / history['spin'][0] - 1).max():.1e}"
    else:
        spin_text = f"spin {np.abs(history['spin']).max():.1e} (head-on)"
    print(f"energy drift {np.abs(total / total[0] - 1).max():.3%}, momentum {history['momentum'].max():.1e}, "
          f"{spin_text}")


if __name__ == "__main__":
    main(sys.argv[1])
