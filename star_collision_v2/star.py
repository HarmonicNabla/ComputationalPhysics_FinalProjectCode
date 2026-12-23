"""Build one Sun-like star and let it settle until it sits still."""
import os
import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp

import sph

GAMMA = 5 / 3
# mass: (radius, polytrope index), in solar units. Index 3 gives a dense core, close to the real Sun.
# Small stars are stirred all the way through, which gives index 1.5 and a less dense core.
STARS = {1.0: (1.0, 3), 0.5: (0.37, 1.5)}
MASS_RATIO = 30             # parcels in the core are up to this much heavier than at the surface
SETTLING = [(4, 0.3), (16, 1.0), (20, 3.0)]     # (duration, friction time): firm first, then gentle


def solve_lane_emden(n):
    """Radius, enclosed mass, density and pressure of a star with mass = radius = 1."""
    def slope(xi, y):
        return [y[1], -max(y[0], 0)**n - 2 * y[1] / xi]

    def surface(xi, y):
        return y[0]
    surface.terminal = True

    solution = solve_ivp(slope, [1e-6, 20], [1, 0], events=surface, rtol=1e-10, atol=1e-12, max_step=0.01)
    xi, theta = solution.t, solution.y[0].clip(0)
    mass = cumulative_trapezoid(4 * np.pi * xi**2 * theta**n, xi, initial=0)
    central_density = xi[-1]**3 / mass[-1]
    central_pressure = 4 * np.pi * central_density**2 / xi[-1]**2 / (n + 1)
    return xi / xi[-1], mass / mass[-1], central_density * theta**n, central_pressure * theta**(n + 1)


def even_points_on_sphere(count, rng):
    """Spread points evenly over a sphere (golden-angle spiral), turned at random."""
    height = 1 - (2 * np.arange(count) + 1) / count
    angle = np.pi * (3 - 5**0.5) * np.arange(count)
    ring = np.sqrt(1 - height**2)
    points = np.array([ring * np.cos(angle), ring * np.sin(angle), height])
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    return turn @ points


def place_parcels(count, index):
    """Nested shells of evenly spread parcels, with lighter and therefore more parcels outside."""
    radius, enclosed, density, pressure = solve_lane_emden(index)
    weight = np.sqrt(np.maximum(density / density[0], MASS_RATIO**-2))      # mass of one parcel
    crowding = density / weight                                             # parcels per volume
    crowding *= count / np.trapezoid(4 * np.pi * radius**2 * crowding, radius)
    # Shells are one local spacing apart, so the spacing is the same in all directions.
    shell_number = cumulative_trapezoid(crowding**(1 / 3), radius, initial=0)
    parcels_inside = cumulative_trapezoid(4 * np.pi * radius**2 * crowding, radius, initial=0)
    edges = np.interp(np.arange(int(shell_number[-1]) + 1), shell_number, radius)
    edges[-1] = 1

    rng = np.random.default_rng(0)
    positions, mass, entropy = [], [], []
    for inner, outer in zip(edges[:-1], edges[1:]):
        number = max(1, round(np.diff(np.interp([inner, outer], radius, parcels_inside))[0]))
        low, high = np.interp([inner, outer], radius, enclosed)
        middle = np.interp((low + high) / 2, enclosed, radius)              # holds half the shell's mass
        positions.append(middle * even_points_on_sphere(number, rng))
        mass.append(np.full(number, (high - low) / number))
        # Entropy says how hot gas is for its density. Outer gas has more of it.
        entropy.append(np.full(number, np.interp(middle, radius, pressure / np.maximum(density, 1e-30)**GAMMA)))
    return np.concatenate(positions, 1), np.concatenate(mass), np.concatenate(entropy)


def build_star(count, star_mass=1.0):
    """A settled star. Takes a few minutes the first time, then is read from output/."""
    label = count if star_mass == 1 else f"{count}_mass{star_mass}"
    file = f"{sph.HERE}/output/star_{label}.npz"
    if os.path.exists(file):
        saved = np.load(file)
        return saved["positions"], saved["energy"], saved["mass"]
    # Settle it with mass = radius = 1, then scale it to its real mass and radius at the end.
    radius, index = STARS[star_mass]
    softening, sph.SOFTENING = sph.SOFTENING, sph.SOFTENING / radius
    positions, mass, entropy = place_parcels(count, index)

    def heat(density):
        return entropy * density**(GAMMA - 1) / (GAMMA - 1)

    gas = sph.make_gas(positions, np.zeros_like(positions), entropy, mass)
    gas.energy = heat(gas.density)
    sph.compute_forces(gas, gas.velocities, gas.energy)
    for duration, friction_time in SETTLING:
        time = 0.0
        while time < duration:
            dt = gas.time_step
            sph.step(gas, dt)
            gas.velocities *= np.exp(-dt / friction_time)
            gas.energy = heat(gas.density)
            time += dt
        print(f"settling: leftover motion {np.sqrt((gas.velocities**2).sum(0).mean()):.1e}", flush=True)
    positions = gas.positions - (gas.mass * gas.positions).sum(1, keepdims=True)
    sph.SOFTENING = softening
    positions, energy, mass = positions * radius, gas.energy * star_mass / radius, mass * star_mass
    np.savez(file, positions=positions, energy=energy, mass=mass)
    return positions, energy, mass


if __name__ == "__main__":
    build_star(int(sys.argv[1]), *map(float, sys.argv[2:]))
