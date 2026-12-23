""" =============================================================================
Core Physics Simulation Engine: Globular Cluster Merger + 3D Star Collisions
=============================================================================
Reads plain-text initial conditions from config.txt (via config_io.py) and
produces all scientific data files (.csv and .npy) in output/.

Physics included:
  1. Equilibrium Plummer globular cluster initial conditions.
  2. Two-level 3D FFT Poisson PDE solver (isolated zero-padded BC or true
     periodic -4*pi*G / k^2 BC) with CIC mass assignment and sinc^4 correction.
  3. Symplectic Kick-Drift-Kick leapfrog integration of 30,000 real stars.
  4. Per-star cKDTree bounding-sphere collision detector with exact closed-form
     two-body Kepler transit-time check (pure Python/NumPy/SciPy).
  5. 3D Smoothed Particle Hydrodynamics (SPH) replay of every real star
     collision (until merged + settled, separated graze, or sph_max_hours),
     calling the single C kernel sph_forces.c for O(N^2) gas pressure, shock
     viscosity, and self-gravity.

Usage:
  python3 simulate.py                    # run cluster merger + SPH replays
  python3 simulate.py --cluster-only     # run only the cluster merger
  python3 simulate.py --replay-only      # replay SPH from saved collisions.csv
  python3 simulate.py my_config.txt      # use a custom config file
============================================================================= """
import argparse
import ctypes
import math
import os
import subprocess
import time
from itertools import product

import numpy as np
from scipy.fft import irfftn, rfftn
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.spatial import cKDTree
from scipy.special import erf

from config_io import load_config

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("OMP_NUM_THREADS", "8")

# =============================================================================
# 1. PHYSICAL UNITS AND CONSTANTS
# =============================================================================
# Cluster simulation units: G = 1, length = 1 parsec, mass = 10^4 solar masses.
CLUSTER_MASS_SOLAR = 1.0e4
CLUSTER_VEL_KMS = 6.55813          # sqrt(G * 10^4 M_sun / 1 pc)
CLUSTER_TIME_MYR = 0.149095        # 1 pc / CLUSTER_VEL_KMS
SOLAR_RADIUS_IN_PC = 2.25461e-8    # 1 R_sun expressed in parsecs

# Two-species stellar population: (fraction, mass in M_sun, radius in R_sun).
STELLAR_SPECIES = [
    (0.60, 1.0, 1.00),             # Sun-like stars
    (0.40, 0.5, 0.37),             # Half-mass main-sequence stars
]

# Two-level FFT Poisson grid geometry (in parsecs).
COARSE_BOX_PC = 8.0
COARSE_CELLS = 96                  # 0.0833 pc per coarse cell
FINE_BOX_PC = 1.92                 # Wide enough that unpadded wrap-around error is < 0.07%
FINE_CELLS = 192                   # 0.0100 pc per fine cell (192 = 2^6 * 3, fast FFT)
SPLIT_LENGTH_PC = 1.25 * (COARSE_BOX_PC / COARSE_CELLS)
CLUSTER_SOFTENING_PC = FINE_BOX_PC / FINE_CELLS
FINE_INNER_PC = 0.55               # Full short-range force inside 0.55 pc (erfc < 0.02%)
FINE_OUTER_PC = 0.78               # Smoothly fades to zero by 0.78 pc (inside 0.96 pc half-box)
FFT_THREADS = min(8, os.cpu_count() or 1)

# 3D SPH star-collision units: G = 1, mass = 1 M_sun, length = 1 R_sun.
SPH_TIME_HOURS = 0.4425            # 1 SPH time unit in hours
SPH_VEL_KMS = 436.8                # 1 SPH velocity unit in km/s
SPH_GAMMA = 5.0 / 3.0              # Monatomic ideal gas adiabatic index
SPH_ETA = 1.814                    # Smoothing scale (~200 neighbors in 3D)
SPH_H_MAX = 1.0                    # Maximum smoothing radius (solar radii)
SPH_SOFTENING = 0.02               # Gravitational softening (solar radii)
SPH_VISCOSITY = 1.0                # Monaghan artificial viscosity coefficient
SPH_COURANT = 0.3                  # CFL safety factor
SPH_MASS_RATIO = 30.0              # Max core-to-surface parcel mass ratio
SPH_MIN_POINTS = 1000              # Minimum allowed points/star for valid SPH runs
SPH_MAX_ENERGY_DRIFT = 0.01        # Abort SPH replay if energy drift exceeds 1%
SPH_MERGED_SEP_SOLAR = 0.35        # Core separation threshold for a completed merger
SPH_SEPARATED_STOP_SOLAR = 6.0     # Stop unmerged grazing flyby once separating past 6 R_sun
SPH_SETTLING_STAGES = [(4.0, 0.3), (16.0, 1.0), (20.0, 3.0)]
POLYTROPE_MODELS = {
    1.0: (1.00, 3.0),              # 1.0 M_sun: radius 1.00 R_sun, n = 3 (radiative core)
    0.5: (0.37, 1.5),              # 0.5 M_sun: radius 0.37 R_sun, n = 1.5 (convective)
}


# =============================================================================
# 2. INITIAL CONDITIONS: EQUILIBRIUM PLUMMER STAR CLUSTERS
# =============================================================================
def sample_plummer_speeds(n_stars, rng):
    """Sample dimensionless speeds q = v / v_escape from g(q) ~ q^2 (1 - q^2)^(7/2)."""
    accepted = []
    remaining = n_stars
    upper_bound = 0.1  # Exact peak is ~0.09245 at q = sqrt(2/9)

    while remaining > 0:
        batch_size = int(remaining * 3.5) + 64
        q_trial = rng.uniform(0.0, 1.0, batch_size)
        y_trial = rng.uniform(0.0, upper_bound, batch_size)
        pdf_val = (q_trial ** 2) * ((1.0 - q_trial ** 2) ** 3.5)
        kept = q_trial[y_trial < pdf_val]
        take = kept[:remaining]
        accepted.append(take)
        remaining -= len(take)

    return np.concatenate(accepted)


def random_unit_vectors(count, rng):
    """Draw isotropic 3D unit vectors uniformly distributed on the sphere."""
    cos_theta = rng.uniform(-1.0, 1.0, count)
    sin_theta = np.sqrt(1.0 - cos_theta ** 2)
    phi = rng.uniform(0.0, 2.0 * np.pi, count)
    return np.column_stack([
        sin_theta * np.cos(phi),
        sin_theta * np.sin(phi),
        cos_theta,
    ])


def build_plummer_cluster(n_stars, scale_a, r_max, seed=0, radius_scale=1.0):
    """Create one equilibrium Plummer sphere of n_stars real stars at rest."""
    rng = np.random.default_rng(seed)

    # Assign stellar masses and physical radii according to STELLAR_SPECIES.
    mass_chunks = []
    radius_chunks = []
    assigned = 0
    for idx, (fraction, mass_solar, rad_solar) in enumerate(STELLAR_SPECIES):
        if idx == len(STELLAR_SPECIES) - 1:
            count = n_stars - assigned
        else:
            count = round(fraction * n_stars)
            assigned += count
        mass_chunks.append(np.full(count, mass_solar))
        radius_chunks.append(np.full(count, rad_solar))

    order = rng.permutation(n_stars)
    masses = np.concatenate(mass_chunks)[order] / CLUSTER_MASS_SOLAR
    radii = np.concatenate(radius_chunks)[order] * SOLAR_RADIUS_IN_PC * radius_scale
    total_mass = float(masses.sum())

    # Invert the truncated Plummer enclosed-mass CDF: M(<r)/M_inf = (r^2 / (r^2 + a^2))^(3/2).
    max_fraction = (r_max ** 2 / (r_max ** 2 + scale_a ** 2)) ** 1.5
    u = rng.uniform(0.0, max_fraction, n_stars)
    radii_3d = scale_a / np.sqrt(u ** (-2.0 / 3.0) - 1.0)
    positions = radii_3d[:, None] * random_unit_vectors(n_stars, rng)

    # Draw isotropic equilibrium speeds from the Plummer distribution function.
    v_escape = np.sqrt(2.0 * total_mass / np.sqrt(radii_3d ** 2 + scale_a ** 2))
    speeds = sample_plummer_speeds(n_stars, rng) * v_escape
    velocities = speeds[:, None] * random_unit_vectors(n_stars, rng)

    # Shift to exact center-of-mass position and velocity.
    positions -= np.average(positions, axis=0, weights=masses)
    velocities -= np.average(velocities, axis=0, weights=masses)
    return positions, velocities, masses, radii


def build_two_cluster_merger(n_each, scale_a, r_max, separation, pericenter,
                             speed_fraction, seed=0, radius_scale=1.0):
    """Place two equal Plummer clusters on a bound grazing orbit in the CM frame."""
    pos_a, vel_a, mass_a, rad_a = build_plummer_cluster(
        n_each, scale_a, r_max, seed=seed, radius_scale=radius_scale
    )
    pos_b, vel_b, mass_b, rad_b = build_plummer_cluster(
        n_each, scale_a, r_max, seed=seed + 1, radius_scale=radius_scale
    )

    if pericenter <= 0.0 or pericenter >= separation:
        raise ValueError(f"pericenter ({pericenter}) must satisfy 0 < pericenter < separation ({separation}).")

    total_mass = float(mass_a.sum() + mass_b.sum())
    v_escape = math.sqrt(2.0 * total_mass / separation)
    v_rel = speed_fraction * v_escape

    # Tangential speed that gives exact point-mass closest approach = pericenter.
    v_tan_sq = (pericenter / separation) ** 2 * (
        v_rel ** 2 - 2.0 * total_mass / separation + 2.0 * total_mass / pericenter
    )
    if v_tan_sq < 0.0 or v_tan_sq > v_rel ** 2:
        raise ValueError(
            f"Orbit parameters incompatible (pericenter={pericenter}, separation={separation}, "
            f"speed_fraction={speed_fraction}): v_tan^2={v_tan_sq:.6g} outside [0, v_rel^2={v_rel**2:.6g}]."
        )
    v_tan = math.sqrt(v_tan_sq)
    v_rad = math.sqrt(v_rel ** 2 - v_tan_sq)

    offset = np.array([separation, 0.0, 0.0])
    rel_velocity = np.array([-v_rad, v_tan, 0.0])
    frac_b = float(mass_b.sum()) / total_mass
    frac_a = float(mass_a.sum()) / total_mass

    positions = np.vstack([pos_a + frac_b * offset, pos_b - frac_a * offset])
    velocities = np.vstack([vel_a + frac_b * rel_velocity, vel_b - frac_a * rel_velocity])
    masses = np.concatenate([mass_a, mass_b])
    radii = np.concatenate([rad_a, rad_b])
    cluster_id = np.concatenate([
        np.zeros(n_each, dtype=np.int8),
        np.ones(n_each, dtype=np.int8),
    ])
    return positions, velocities, masses, radii, cluster_id


# =============================================================================
# 3. TWO-LEVEL 3D FFT POISSON PDE SOLVER
# =============================================================================
def long_range_kernel(r):
    """Smooth Ewald-like long-range potential: -erf(r / (2s)) / r."""
    return -erf(r / (2.0 * SPLIT_LENGTH_PC)) / r


def short_range_kernel(r):
    """Short-range residual: exact softened -1/sqrt(r^2 + eps^2) minus long-range part."""
    return -1.0 / np.sqrt(r ** 2 + CLUSTER_SOFTENING_PC ** 2) - long_range_kernel(r)


class FFTGravityGrid:
    """Solves 3D Poisson's equation (grad^2 Phi = 4*pi*G*rho) on a cubic grid via FFT."""

    def __init__(self, box_size, n_cells, kernel_fn=None, zero_pad=True,
                 deconvolve_cic=True, periodic_kspace=False, ewald_split=False):
        self.box_size = box_size
        self.n_cells = n_cells
        self.cell_size = box_size / n_cells
        self.periodic_kspace = periodic_kspace

        if periodic_kspace:
            # True periodic Poisson solver: Phi_hat(k) = -4*pi*G / (k^2 * dx^3) * M_hat(k)
            # with k = 0 zeroed. When ewald_split=True, multiply by exp(-k^2 * s^2) so it
            # gives the exact long-range complement to the short-range FINE_GRID.
            self.fft_shape = (n_cells, n_cells, n_cells)
            kx = 2.0 * np.pi * np.fft.fftfreq(n_cells, d=self.cell_size)
            kz = 2.0 * np.pi * np.fft.rfftfreq(n_cells, d=self.cell_size)
            k_squared = kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2
            with np.errstate(divide="ignore"):
                if ewald_split:
                    kernel = -4.0 * np.pi * np.exp(-k_squared * (SPLIT_LENGTH_PC ** 2)) / (
                        k_squared * (self.cell_size ** 3)
                    )
                else:
                    kernel = -4.0 * np.pi / (k_squared * (self.cell_size ** 3))
            kernel[0, 0, 0] = 0.0
            self.kernel_hat = kernel.astype(np.float32)
        else:
            # Isolated boundary condition (Phi -> 0 at infinity) via 2x zero-padding
            # or unpadded short-range box (where kernel vanishes before box boundary).
            fft_n = 2 * n_cells if zero_pad else n_cells
            self.fft_shape = (fft_n, fft_n, fft_n)
            idx = np.arange(fft_n, dtype=np.float32)
            dist_1d = np.minimum(idx, fft_n - idx) * self.cell_size
            x, y, z = np.meshgrid(dist_1d, dist_1d, dist_1d, sparse=True)
            radius = np.maximum(np.sqrt(x ** 2 + y ** 2 + z ** 2), 1.0e-6)
            real_kernel = kernel_fn(radius).astype(np.float32)
            self.kernel_hat = rfftn(real_kernel, workers=FFT_THREADS).real.copy()

        if deconvolve_cic:
            # Undo the smoothing caused by Cloud-In-Cell (CIC) deposition + interpolation.
            sinc_1d = np.sinc(np.fft.fftfreq(self.fft_shape[0])).astype(np.float32) ** 4
            sinc_z = sinc_1d[:self.kernel_hat.shape[2]]
            self.kernel_hat /= sinc_1d[:, None, None] * sinc_1d[None, :, None] * sinc_z

    def self_potential_factor(self, positions, center=0.0):
        """Potential each particle feels from its OWN unit mass on this grid: the same 8-corner CIC spread
        and the same (deconvolved) grid kernel as solve(), so it depends on where the particle sits in its cell."""
        if not hasattr(self, "_g_offsets"):
            g = irfftn(self.kernel_hat, self.fft_shape, workers=FFT_THREADS)   # real-space kernel the grid applies
            N = self.fft_shape[0]
            self._g_offsets = np.array([[[float(g[dx % N, dy % N, dz % N]) for dz in (-1, 0, 1)]
                                         for dy in (-1, 0, 1)] for dx in (-1, 0, 1)])
        grid_coords = (positions - center) / self.cell_size + (self.n_cells / 2.0)
        frac = grid_coords - np.floor(grid_coords)
        w1 = [1.0 - frac, frac]
        total = np.zeros(len(positions))
        for ox, oy, oz in product([0, 1], repeat=3):
            wa = w1[ox][:, 0] * w1[oy][:, 1] * w1[oz][:, 2]
            for px, py, pz in product([0, 1], repeat=3):
                wb = w1[px][:, 0] * w1[py][:, 1] * w1[pz][:, 2]
                total += wa * wb * self._g_offsets[ox - px + 1, oy - py + 1, oz - pz + 1]
        return total

    def cic_corners(self, grid_coords):
        """Compute the 8 Cloud-In-Cell corner indices and trilinear weights once."""
        n = self.n_cells
        lower = np.floor(grid_coords).astype(np.int64)
        frac = grid_coords - lower
        weights_1d = [1.0 - frac, frac]

        corners = []
        for ox, oy, oz in product([0, 1], repeat=3):
            ix = lower[:, 0] + ox
            iy = lower[:, 1] + oy
            iz = lower[:, 2] + oz
            if self.periodic_kspace:
                ix = ix % n
                iy = iy % n
                iz = iz % n
            weight = weights_1d[ox][:, 0] * weights_1d[oy][:, 1] * weights_1d[oz][:, 2]
            corners.append((ix, iy, iz, weight))
        return corners

    def deposit_mass_cic(self, corners, masses):
        """Deposit particle masses onto the 8 nearest grid corners (Cloud-In-Cell)."""
        n = self.n_cells
        flat_indices = []
        flat_masses = []
        for ix, iy, iz, weight in corners:
            flat_indices.append((ix * n + iy) * n + iz)
            flat_masses.append(masses * weight)

        density_flat = np.bincount(
            np.concatenate(flat_indices),
            weights=np.concatenate(flat_masses),
            minlength=n ** 3,
        )
        return density_flat.reshape(n, n, n).astype(np.float32)

    def solve(self, positions, masses, center=0.0):
        """Compute gravitational acceleration and potential on all particles."""
        n = self.n_cells
        grid_coords = (positions - center) / self.cell_size + (n / 2.0)

        if self.periodic_kspace:
            grid_coords = np.mod(grid_coords, n)
            on_grid = np.ones(len(positions), dtype=bool)
        else:
            on_grid = np.all((grid_coords >= 2.0) & (grid_coords < n - 3.0), axis=1)
            grid_coords = grid_coords[on_grid]

        potential = np.zeros(len(positions))
        accelerations = np.zeros_like(positions)
        if not on_grid.any():
            return accelerations, potential, on_grid

        corners = self.cic_corners(grid_coords)
        mass_grid = self.deposit_mass_cic(corners, masses[on_grid])

        phi_hat = rfftn(mass_grid, self.fft_shape, workers=FFT_THREADS)
        phi_hat *= self.kernel_hat
        phi_full = irfftn(phi_hat, self.fft_shape, workers=FFT_THREADS, overwrite_x=True)
        phi_grid = phi_full[:n, :n, :n]

        # Gather potential and 4th-order central-difference acceleration (-grad Phi)
        # directly on the 8 CIC corners (cuts core force bias ~9x vs 2-point FD).
        inv_12dx = 1.0 / (12.0 * self.cell_size)
        n_on = int(on_grid.sum())
        pot_on = np.zeros(n_on)
        ax_on = np.zeros(n_on)
        ay_on = np.zeros(n_on)
        az_on = np.zeros(n_on)

        if self.periodic_kspace:
            phi_pad = np.ascontiguousarray(np.pad(phi_grid, 2, mode="wrap")).ravel()
            m = n + 4
            sx, sy, sz = m * m, m, 1
            for ix, iy, iz, weight in corners:
                idx = ((ix + 2) * m + (iy + 2)) * m + (iz + 2)
                pot_on += weight * phi_pad[idx]
                ax_on -= weight * (
                    -phi_pad[idx + 2 * sx] + 8.0 * phi_pad[idx + sx]
                    - 8.0 * phi_pad[idx - sx] + phi_pad[idx - 2 * sx]
                ) * inv_12dx
                ay_on -= weight * (
                    -phi_pad[idx + 2 * sy] + 8.0 * phi_pad[idx + sy]
                    - 8.0 * phi_pad[idx - sy] + phi_pad[idx - 2 * sy]
                ) * inv_12dx
                az_on -= weight * (
                    -phi_pad[idx + 2 * sz] + 8.0 * phi_pad[idx + sz]
                    - 8.0 * phi_pad[idx - sz] + phi_pad[idx - 2 * sz]
                ) * inv_12dx
        else:
            phi_flat = np.ascontiguousarray(phi_grid).ravel()
            sx, sy, sz = n * n, n, 1
            for ix, iy, iz, weight in corners:
                idx = (ix * n + iy) * n + iz
                pot_on += weight * phi_flat[idx]
                ax_on -= weight * (
                    -phi_flat[idx + 2 * sx] + 8.0 * phi_flat[idx + sx]
                    - 8.0 * phi_flat[idx - sx] + phi_flat[idx - 2 * sx]
                ) * inv_12dx
                ay_on -= weight * (
                    -phi_flat[idx + 2 * sy] + 8.0 * phi_flat[idx + sy]
                    - 8.0 * phi_flat[idx - sy] + phi_flat[idx - 2 * sy]
                ) * inv_12dx
                az_on -= weight * (
                    -phi_flat[idx + 2 * sz] + 8.0 * phi_flat[idx + sz]
                    - 8.0 * phi_flat[idx - sz] + phi_flat[idx - 2 * sz]
                ) * inv_12dx

        potential[on_grid] = pot_on
        accelerations[on_grid, 0] = ax_on
        accelerations[on_grid, 1] = ay_on
        accelerations[on_grid, 2] = az_on
        return accelerations, potential, on_grid


# Lazily initialized global FFT grids so unused solvers consume zero startup time/RAM.
_GRID_CACHE = {}


def get_grid(kind):
    """Return (and cache) the 'coarse', 'fine', or 'periodic' FFT gravity grid."""
    if kind not in _GRID_CACHE:
        if kind == "coarse":
            _GRID_CACHE[kind] = FFTGravityGrid(
                COARSE_BOX_PC, COARSE_CELLS, kernel_fn=long_range_kernel,
                zero_pad=True, deconvolve_cic=True
            )
        elif kind == "fine":
            _GRID_CACHE[kind] = FFTGravityGrid(
                FINE_BOX_PC, FINE_CELLS, kernel_fn=short_range_kernel,
                zero_pad=False, deconvolve_cic=True
            )
        elif kind == "periodic":
            _GRID_CACHE[kind] = FFTGravityGrid(
                COARSE_BOX_PC, COARSE_CELLS, periodic_kspace=True,
                deconvolve_cic=True, ewald_split=True
            )
        elif kind == "periodic_unsplit":
            _GRID_CACHE[kind] = FFTGravityGrid(
                COARSE_BOX_PC, COARSE_CELLS, periodic_kspace=True,
                deconvolve_cic=False, ewald_split=False
            )
        else:
            raise ValueError(f"Unknown grid kind: '{kind}'")
    return _GRID_CACHE[kind]


def smooth_radial_window(positions, center, periodic_box=None):
    """C^2 quintic window: 1 inside FINE_INNER_PC, smoothly fading to 0 at FINE_OUTER_PC."""
    offset = positions - center
    if periodic_box is not None:
        offset = (offset + 0.5 * periodic_box) % periodic_box - 0.5 * periodic_box
    radius = np.linalg.norm(offset, axis=1)
    u = np.clip((radius - FINE_INNER_PC) / (FINE_OUTER_PC - FINE_INNER_PC), 0.0, 1.0)

    weight = 1.0 - (u ** 3) * (10.0 - 15.0 * u + 6.0 * u ** 2)
    in_taper = (radius > FINE_INNER_PC) & (radius < FINE_OUTER_PC)

    gradient = np.zeros_like(positions)
    if in_taper.any():
        dw_dr = -30.0 * (u[in_taper] ** 2) * ((1.0 - u[in_taper]) ** 2) / (
            FINE_OUTER_PC - FINE_INNER_PC
        )
        gradient[in_taper] = (dw_dr / radius[in_taper])[:, None] * offset[in_taper]

    return weight, gradient


def compute_cluster_gravity(positions, masses, cluster_centers, boundary_mode="isolated"):
    """Compute gravitational accelerations and potentials for all cluster stars.

    Both 'isolated' and 'periodic' modes use the same two-level Ewald split so
    short-range cluster resolution is identical and comparing modes isolates the
    effect of the boundary condition alone.
    """
    if boundary_mode not in ("isolated", "periodic"):
        raise ValueError(
            f"Invalid boundary_mode '{boundary_mode}'. Must be 'isolated' or 'periodic'."
        )

    is_periodic = (boundary_mode == "periodic")
    periodic_box = COARSE_BOX_PC if is_periodic else None

    # 1. Long-range force on the global coarse grid.
    if is_periodic:
        if not cluster_centers:
            # No fine grid requested (e.g. two-point BC test): use unsplit periodic kernel.
            acc, pot, _ = get_grid("periodic_unsplit").solve(positions, masses, center=0.0)
            return acc, pot
        acc, pot, on_grid = get_grid("periodic").solve(positions, masses, center=0.0)
    else:
        acc, pot, on_grid = get_grid("coarse").solve(positions, masses, center=0.0)

        # 2. Equal-and-opposite monopole gravity for any stars outside the coarse box.
        off_grid = ~on_grid
        if off_grid.any() and on_grid.any():
            inside_mass = float(masses[on_grid].sum())
            inside_cm = np.average(positions[on_grid], axis=0, weights=masses[on_grid])
            gap = positions[off_grid] - inside_cm
            dist = np.sqrt(np.sum(gap ** 2, axis=1, keepdims=True) + CLUSTER_SOFTENING_PC ** 2)
            pull = -inside_mass * gap / (dist ** 3)

            acc[off_grid] = pull
            pot[off_grid] = -inside_mass / dist[:, 0]
            # Reaction pull on inside stars preserves total linear momentum.
            acc[on_grid] -= (masses[off_grid, None] * pull).sum(axis=0) / inside_mass
            pot[on_grid] -= float((masses[off_grid] / dist[:, 0]).sum())

    if not cluster_centers:
        return acc, pot

    # 3. Combine smooth radial windows around each cluster center: W = 1 - prod(1 - w_k).
    windows = []
    window_grads = []
    for center in cluster_centers:
        w_k, grad_k = smooth_radial_window(positions, center, periodic_box=periodic_box)
        windows.append(w_k)
        window_grads.append(grad_k)

    complement = np.ones(len(positions))
    for w_k in windows:
        complement *= (1.0 - w_k)
    total_weight = 1.0 - complement

    # Product-rule gradient of total_weight.
    total_grad = np.zeros_like(positions)
    for k, grad_k in enumerate(window_grads):
        other_product = np.ones(len(positions))
        for j, w_j in enumerate(windows):
            if j != k:
                other_product *= (1.0 - w_j)
        total_grad += other_product[:, None] * grad_k

    active_fine = (total_weight > 0.0) & on_grid
    if active_fine.any():
        # 4. Short-range fine-grid solve (only active-window stars need to be passed in).
        fine_grid = get_grid("fine")
        pos_act = positions[active_fine]
        wmass_act = masses[active_fine] * total_weight[active_fine]
        phi_short_act = np.zeros(len(pos_act))
        acc_short_act = np.zeros_like(pos_act)

        def solve_fine_centered(center):
            if is_periodic:
                rel = (pos_act - center + 0.5 * periodic_box) % periodic_box - 0.5 * periodic_box
                a_f, p_f, og = fine_grid.solve(rel, wmass_act, center=0.0)
                p_self = wmass_act * fine_grid.self_potential_factor(rel, 0.0)
            else:
                a_f, p_f, og = fine_grid.solve(pos_act, wmass_act, center)
                p_self = wmass_act * fine_grid.self_potential_factor(pos_act, center)
            # A star cannot pull on itself: remove its own mass from its fine-grid potential before it
            # enters the W * phi potential and the -phi * grad(W) fade force.
            return a_f, np.where(og, p_f - p_self, p_f), og

        # Use a single midpoint fine grid once the two cluster cores have coalesced (< 0.05 pc).
        center_sep = np.inf
        if len(cluster_centers) == 2:
            diff_c = cluster_centers[0] - cluster_centers[1]
            if is_periodic:
                diff_c = (diff_c + 0.5 * periodic_box) % periodic_box - 0.5 * periodic_box
            center_sep = float(np.linalg.norm(diff_c))

        if len(cluster_centers) == 2 and center_sep < 0.05:
            midpoint = cluster_centers[1] + 0.5 * diff_c
            a_fine, p_fine, _ = solve_fine_centered(midpoint)
            phi_short_act = p_fine
            acc_short_act = a_fine
        else:
            w_act_list = [w_k[active_fine] for w_k in windows]
            w_sum_act = sum(w_act_list)
            for center, w_act in zip(cluster_centers, w_act_list):
                use = w_act > 0.0
                if not use.any():
                    continue
                a_fine, p_fine, _ = solve_fine_centered(center)
                share = w_act[use] / w_sum_act[use]
                phi_short_act[use] += share * p_fine[use]
                acc_short_act[use] += share[:, None] * a_fine[use]

        # Symmetric potential energy U_short = 0.5 * sum(m_i m_j W_i W_j K_short)
        # gives conservative force a_i = -grad_i(W_i * phi_short_i).
        pot[active_fine] += total_weight[active_fine] * phi_short_act
        acc[active_fine] += (
            total_weight[active_fine, None] * acc_short_act
            - phi_short_act[:, None] * total_grad[active_fine]
        )

    # Remove tiny residual net force from the fine-grid fade zone (applied only to
    # on-grid stars so weak far-field off-grid monopole forces are not perturbed).
    on_mass = on_grid & (masses > 0.0)
    if on_mass.any():
        pos_mass = masses > 0.0
        net_force = (masses[pos_mass, None] * acc[pos_mass]).sum(axis=0)
        acc[on_mass] -= net_force / float(masses[on_mass].sum())

    return acc, pot


# =============================================================================
# 4. O(N) 3D SPATIAL-HASH COLLISION DETECTOR (PURE PYTHON / NUMPY)
# =============================================================================
def kepler_collision_time(r, contact_dist, mu, energy, ang_mom, rv_dot=-1.0):
    """Exact closed-form two-body transit time from separation r down to contact_dist.

    Handles both approaching pairs (rv_dot <= 0, including free-fall from rest) and
    bound outward pairs (rv_dot > 0, E < 0) that reach apocenter and return to contact.
    Returns (t_hit, pericenter_dist) if the orbit reaches contact_dist, else (-1.0, 0.0).
    """
    if contact_dist <= 0.0 or mu <= 0.0:
        return -1.0, 0.0
    if r <= contact_dist:
        return 0.0, r
    if rv_dot > 0.0 and energy >= 0.0:
        return -1.0, 0.0

    ang_mom_sq = ang_mom * ang_mom
    radial_speed_sq_at_d = 2.0 * energy + 2.0 * mu / contact_dist - ang_mom_sq / (contact_dist ** 2)
    if radial_speed_sq_at_d < 0.0:
        return -1.0, 0.0

    # Eccentricity and exact closest-approach distance (valid for E < 0, E = 0, E > 0).
    disc = 1.0 + 2.0 * energy * ang_mom_sq / (mu * mu)
    ecc = math.sqrt(disc) if disc > 0.0 else 0.0
    pericenter = ang_mom_sq / (mu * (1.0 + ecc))
    if pericenter > contact_dist:
        return -1.0, 0.0

    # Near-parabolic Barker formula avoids floating-point cancellation when |2*E*r/mu| << 1.
    if abs(2.0 * energy * r / mu) < 1.0e-7:
        if rv_dot > 0.0:
            return -1.0, 0.0
        wr = math.sqrt(max(0.0, r - pericenter))
        wd = math.sqrt(max(0.0, contact_dist - pericenter))
        t_hit = math.sqrt(2.0 / mu) * (
            (pericenter * wr + (wr ** 3) / 3.0) - (pericenter * wd + (wd ** 3) / 3.0)
        )
        return t_hit, pericenter

    if energy < 0.0:
        # Circular orbit (r > contact_dist already checked above) never reaches contact.
        if ecc < 1.0e-12:
            return -1.0, 0.0
        # Elliptic orbit (Kepler's equation).
        semi_major = -mu / (2.0 * energy)
        cos_r = max(-1.0, min(1.0, (1.0 - r / semi_major) / ecc))
        cos_d = max(-1.0, min(1.0, (1.0 - contact_dist / semi_major) / ecc))
        psi_r = math.acos(cos_r)
        psi_d = math.acos(cos_d)
        scale = math.sqrt((semi_major ** 3) / mu)
        t_r = scale * (psi_r - ecc * math.sin(psi_r))
        t_d = scale * (psi_d - ecc * math.sin(psi_d))
        if rv_dot <= 0.0:
            return t_r - t_d, pericenter
        period = 2.0 * math.pi * scale
        return period - t_r - t_d, pericenter

    # Hyperbolic orbit (E > 0, inward only).
    semi_major = mu / (2.0 * energy)
    cosh_r = max(1.0, (1.0 + r / semi_major) / ecc)
    cosh_d = max(1.0, (1.0 + contact_dist / semi_major) / ecc)
    hyp_r = math.acosh(cosh_r)
    hyp_d = math.acosh(cosh_d)
    t_hit = math.sqrt((semi_major ** 3) / mu) * (
        (ecc * math.sinh(hyp_r) - hyp_r) - (ecc * math.sinh(hyp_d) - hyp_d)
    )
    return t_hit, pericenter


def check_star_pair(pos0, vel0, pos1, masses, radii, i, j, dt, use_gravity=True):
    """Exact check for whether stars i and j collide during [0, dt].

    Returns (t_hit, pericenter) if they collide, or None otherwise.
    """
    rx = float(pos0[j, 0] - pos0[i, 0])
    ry = float(pos0[j, 1] - pos0[i, 1])
    rz = float(pos0[j, 2] - pos0[i, 2])
    contact_dist = float(radii[i] + radii[j])
    r_sq = rx * rx + ry * ry + rz * rz

    if r_sq <= contact_dist * contact_dist:
        return 0.0, math.sqrt(r_sq)

    mu = float(masses[i] + masses[j])  # G = 1
    if (not use_gravity) or mu <= 0.0:
        # Exact straight-line capsule-segment intersection on s in [0, 1].
        wx = float((pos1[j, 0] - pos0[j, 0]) - (pos1[i, 0] - pos0[i, 0]))
        wy = float((pos1[j, 1] - pos0[j, 1]) - (pos1[i, 1] - pos0[i, 1]))
        wz = float((pos1[j, 2] - pos0[j, 2]) - (pos1[i, 2] - pos0[i, 2]))
        w_sq = wx * wx + wy * wy + wz * wz
        s = -(rx * wx + ry * wy + rz * wz) / w_sq if w_sq > 0.0 else 0.0
        s = max(0.0, min(1.0, s))
        dx = rx + s * wx
        dy = ry + s * wy
        dz = rz + s * wz
        min_sq = dx * dx + dy * dy + dz * dz
        if min_sq <= contact_dist * contact_dist:
            return s * dt, math.sqrt(min_sq)
        return None

    # Exact gravitational two-body check (approaching, at rest, or bound turnaround).
    vx = float(vel0[j, 0] - vel0[i, 0])
    vy = float(vel0[j, 1] - vel0[i, 1])
    vz = float(vel0[j, 2] - vel0[i, 2])
    rv_dot = rx * vx + ry * vy + rz * vz
    r = math.sqrt(r_sq)
    energy = 0.5 * (vx * vx + vy * vy + vz * vz) - mu / r
    if rv_dot > 0.0 and energy >= 0.0:
        return None

    lx = ry * vz - rz * vy
    ly = rz * vx - rx * vz
    lz = rx * vy - ry * vx
    ang_mom = math.sqrt(lx * lx + ly * ly + lz * lz)

    t_hit, pericenter = kepler_collision_time(r, contact_dist, mu, energy, ang_mom, rv_dot)
    if 0.0 <= t_hit <= dt:
        return t_hit, pericenter
    return None


def detect_collisions(pos0, vel0, pos1, masses, radii, dt, active=None, use_gravity=True):
    """Per-star cKDTree midpoint-sphere broad phase + exact two-body Kepler check.

    Each active star's drifted segment [pos0, pos1] (where pos1 = pos0 + vel0*dt) is
    enclosed by a bounding sphere at mid = 0.5*(pos0 + pos1) of radius
    rad = 0.5*||pos1 - pos0|| + R_i + 0.55*r_ff. A single cKDTree queries every star
    at its own radius 2*rad[i] and keeps neighbors with rad[j] < rad[i] (breaking ties
    by index), so every overlapping pair (||mid_j - mid_i|| <= rad_i + rad_j <=
    2*max(rad_i, rad_j)) is emitted exactly once with no arbitrary cutoff.

    Returns (hits, n_candidates) where each hit is (i, j, t_hit, pericenter).
    """
    active_ids = np.arange(len(masses), dtype=np.int64) if active is None else np.flatnonzero(active)
    if len(active_ids) < 2:
        return [], 0

    p0 = pos0[active_ids]
    p1 = pos1[active_ids]
    r_act = radii[active_ids]

    if use_gravity:
        max_mass = float(masses[active_ids].max())
        free_fall_reach = ((8.0 / (math.pi ** 2)) * (2.0 * max_mass) * (dt ** 2)) ** (1.0 / 3.0)
        epsilon_fattening = 0.55 * free_fall_reach
        search_margin = r_act + epsilon_fattening
    else:
        search_margin = r_act

    mid = 0.5 * (p0 + p1)
    rad = 0.5 * np.linalg.norm(p1 - p0, axis=1) + search_margin

    # Query every star at its own radius 2*rad[i] on one cKDTree.
    tree_workers = FFT_THREADS if len(mid) >= 2000 else 1
    neighbors_list = cKDTree(mid).query_ball_point(mid, r=2.0 * rad, workers=tree_workers)
    counts = np.fromiter((len(nb) for nb in neighbors_list), dtype=np.int64, count=len(mid))
    total_nbrs = int(counts.sum())
    if total_nbrs <= len(mid):
        return [], 0

    flat_j = np.fromiter((j for nb in neighbors_list for j in nb), dtype=np.int64, count=total_nbrs)
    flat_i = np.repeat(np.arange(len(mid), dtype=np.int64), counts)
    # Emit each pair once from its larger-sphere star (tie-breaking by index).
    keep = (rad[flat_j] < rad[flat_i]) | ((rad[flat_j] == rad[flat_i]) & (flat_j < flat_i))
    if not keep.any():
        return [], 0

    loc_i = flat_i[keep]
    loc_j = flat_j[keep]

    # Exact bounding-sphere overlap filter: ||mid_j - mid_i||^2 <= (rad_i + rad_j)^2.
    dmid = mid[loc_j] - mid[loc_i]
    sphere_ok = np.sum(dmid * dmid, axis=1) <= (rad[loc_i] + rad[loc_j]) ** 2
    if not sphere_ok.any():
        return [], 0

    raw_i = active_ids[loc_i[sphere_ok]]
    raw_j = active_ids[loc_j[sphere_ok]]
    cand_i = np.minimum(raw_i, raw_j)
    cand_j = np.maximum(raw_i, raw_j)
    n_candidates = len(cand_i)

    # Vectorized narrow-phase pre-filter before exact scalar transit-time checks.
    r_vec = pos0[cand_j] - pos0[cand_i]
    r_sq = np.sum(r_vec * r_vec, axis=1)
    contact_d = radii[cand_i] + radii[cand_j]
    d_sq = contact_d * contact_d
    already_touching = r_sq <= d_sq

    if not use_gravity:
        w_vec = (pos1[cand_j] - pos0[cand_j]) - (pos1[cand_i] - pos0[cand_i])
        w_sq = np.sum(w_vec * w_vec, axis=1)
        dot_rw = np.sum(r_vec * w_vec, axis=1)
        s_param = np.where(w_sq > 0.0, np.clip(-dot_rw / np.where(w_sq > 0.0, w_sq, 1.0), 0.0, 1.0), 0.0)
        closest = r_vec + s_param[:, None] * w_vec
        surv = already_touching | (np.sum(closest * closest, axis=1) <= d_sq)
    else:
        v_vec = vel0[cand_j] - vel0[cand_i]
        r_dist = np.sqrt(np.maximum(r_sq, 1.0e-30))
        mu_vec = masses[cand_i] + masses[cand_j]
        energy_vec = 0.5 * np.sum(v_vec * v_vec, axis=1) - mu_vec / r_dist
        rv_dot = np.sum(r_vec * v_vec, axis=1)
        possible = (~already_touching) & ((rv_dot <= 0.0) | (energy_vec < 0.0))
        surv = already_touching.copy()
        if possible.any():
            ang_vec = np.cross(r_vec[possible], v_vec[possible])
            ang_sq = np.sum(ang_vec * ang_vec, axis=1)
            d_p = contact_d[possible]
            reaches = (2.0 * energy_vec[possible] + 2.0 * mu_vec[possible] / d_p - ang_sq / (d_p * d_p)) >= 0.0
            surv[np.flatnonzero(possible)[reaches]] = True

    hits = []
    for idx in np.flatnonzero(surv):
        i_val = int(cand_i[idx])
        j_val = int(cand_j[idx])
        result = check_star_pair(pos0, vel0, pos1, masses, radii, i_val, j_val, dt, use_gravity=use_gravity)
        if result is not None:
            t_hit, pericenter = result
            hits.append((i_val, j_val, t_hit, pericenter))

    return hits, n_candidates


# =============================================================================
# 5. GLOBULAR CLUSTER MERGER DRIVER
# =============================================================================
def cluster_centers(positions, active, cluster_id):
    """Median 3D position of the active stars belonging to each original cluster."""
    mask_a = active & (cluster_id == 0)
    mask_b = active & (cluster_id == 1)
    return [np.median(positions[mask_a], axis=0), np.median(positions[mask_b], axis=0)]


def compute_remnant_shape_and_spin(positions, velocities, masses, active):
    """Compute unbiased flattening (1 - c/a) via iterative ellipsoidal shape tensor
    (Dubinski & Carlberg 1991) and ordered rotation v_rot / sigma.
    """
    p = positions[active]
    v = velocities[active]
    m = masses[active]

    center = np.median(p, axis=0)
    v_cm = np.average(v, axis=0, weights=m)
    dp = p - center
    dv = v - v_cm

    r = np.linalg.norm(dp, axis=1)
    r_cut = max(2.0 * float(np.median(r)), 0.1)
    selected = r < r_cut
    if selected.sum() < 50:
        return 0.0, 0.0

    # Iteratively reshape the selection ellipsoid to match the cluster's own axes
    # so a spherical aperture does not bias the measured flattening toward round.
    flattening = 0.0
    for _ in range(12):
        weights = m[selected] / m[selected].sum()
        covariance = (dp[selected] * weights[:, None]).T @ dp[selected]
        evals, evecs = np.linalg.eigh(covariance)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 1.0e-12)
        evecs = evecs[:, order]

        axis_a = math.sqrt(float(evals[0]))
        axis_b = math.sqrt(float(evals[1]))
        axis_c = math.sqrt(float(evals[2]))
        q_ratio = max(axis_b / axis_a, 0.05)
        s_ratio = max(axis_c / axis_a, 0.05)
        new_flat = 1.0 - s_ratio

        if abs(new_flat - flattening) < 1.0e-4:
            flattening = new_flat
            break
        flattening = new_flat

        proj = dp @ evecs
        vol_scale = (q_ratio * s_ratio) ** (1.0 / 3.0)
        r_ell = vol_scale * np.sqrt(
            proj[:, 0] ** 2 + (proj[:, 1] / q_ratio) ** 2 + (proj[:, 2] / s_ratio) ** 2
        )
        next_sel = r_ell < r_cut
        if next_sel.sum() < 50:
            break
        selected = next_sel

    # Ordered rotation around the orbital z-axis compared to 1D random velocity dispersion.
    dp_sel = dp[selected]
    m_sel = m[selected]
    v_sel_cm = np.average(v[selected], axis=0, weights=m_sel)
    dv_sel = v[selected] - v_sel_cm

    cyl_r = np.hypot(dp_sel[:, 0], dp_sel[:, 1])
    ring = cyl_r > 0.02
    if ring.sum() < 20:
        return flattening, 0.0

    dp_ring = dp_sel[ring]
    dv_ring = dv_sel[ring]
    m_ring = m_sel[ring]
    inv_r = 1.0 / cyl_r[ring]
    e_phi_x = -dp_ring[:, 1] * inv_r
    e_phi_y = dp_ring[:, 0] * inv_r

    v_phi = dv_ring[:, 0] * e_phi_x + dv_ring[:, 1] * e_phi_y
    v_rot_signed = float(np.average(v_phi, weights=m_ring))
    v_rot = abs(v_rot_signed)

    # Subtract ordered mean rotation before measuring random 1D velocity dispersion.
    dv_rand = dv_ring.copy()
    dv_rand[:, 0] -= v_rot_signed * e_phi_x
    dv_rand[:, 1] -= v_rot_signed * e_phi_y
    sigma_1d = math.sqrt(float(np.average(np.sum(dv_rand ** 2, axis=1), weights=m_ring)) / 3.0)
    return flattening, v_rot / max(sigma_1d, 1.0e-12)


def run_cluster_merger(config, output_dir):
    """Integrate the two-cluster merger and write frames, diagnostics, and collisions."""
    label = str(config["run_name"])
    n_each = int(config["stars_per_cluster"])
    scale_a = float(config["plummer_scale_pc"])
    r_max = float(config["cluster_cutoff_pc"])
    separation = float(config["initial_separation_pc"])
    pericenter = float(config["pericenter_pc"])
    speed_frac = float(config["approach_speed_fraction"])
    duration_myr = float(config["duration_myr"])
    dt = float(config["time_step_code"])
    frame_every = int(config["save_frame_every"])
    boundary_mode = str(config["boundary_mode"])
    seed = int(config["random_seed"])

    os.makedirs(output_dir, exist_ok=True)
    n_steps = round(duration_myr / CLUSTER_TIME_MYR / dt)
    n_frames = n_steps // frame_every + 1 + (1 if (n_steps % frame_every) != 0 else 0)

    positions, velocities, masses, radii, cluster_id = build_two_cluster_merger(
        n_each=n_each, scale_a=scale_a, r_max=r_max, separation=separation,
        pericenter=pericenter, speed_fraction=speed_frac, seed=seed,
    )
    n_stars = len(masses)
    active = np.ones(n_stars, dtype=bool)
    merged_step = np.full(n_stars, -1, dtype=np.int32)
    removed_step = np.full(n_stars, -1, dtype=np.int32)
    initial_masses = masses.copy()

    frames_path = os.path.join(output_dir, f"frames_{label}.npy")
    history_path = os.path.join(output_dir, f"history_{label}.csv")
    collisions_path = os.path.join(output_dir, f"collisions_{label}.csv")
    meta_path = os.path.join(output_dir, f"meta_{label}.npz")

    frames = np.lib.format.open_memmap(
        frames_path, mode="w+", dtype=np.float32, shape=(n_frames, n_stars, 3)
    )
    hist_file = open(history_path, "w", encoding="utf-8")
    hist_file.write(
        "step,time_myr,separation_pc,kinetic,potential,energy_drift,momentum,"
        "flattening,vrot_sigma,hits\n"
    )
    coll_file = open(collisions_path, "w", encoding="utf-8")
    coll_file.write(
        "hit_id,step,time_myr,i,j,m1_solar,m2_solar,r1_solar,r2_solar,"
        "rx_pc,ry_pc,rz_pc,vx_kms,vy_kms,vz_kms,rp_solar,rp_over_d,v_inf_kms,"
        "x_cm_pc,y_cm_pc,z_cm_pc,vx_cm_kms,vy_cm_kms,vz_cm_kms,two_e_kms2\n"
    )

    centers = cluster_centers(positions, active, cluster_id)
    acc, pot = compute_cluster_gravity(positions, masses * active, centers, boundary_mode)
    initial_energy = float(
        0.5 * np.sum(masses[active] * np.sum(velocities[active] ** 2, axis=1))
        + 0.5 * np.sum(masses[active] * pot[active])
    )
    energy_ref = initial_energy

    total_hits = 0
    frame_cursor = 0
    started_at = time.time()

    def record_snapshot(step_idx, current_centers):
        nonlocal frame_cursor
        frames[frame_cursor] = positions.astype(np.float32)
        frame_cursor += 1
        c_a, c_b = current_centers
        sep_pc = float(np.linalg.norm(c_a - c_b))
        ke = float(0.5 * np.sum(masses[active] * np.sum(velocities[active] ** 2, axis=1)))
        pe = float(0.5 * np.sum(masses[active] * pot[active]))
        drift = abs((ke + pe) - energy_ref) / abs(initial_energy)
        net_mom = float(np.linalg.norm((masses[active, None] * velocities[active]).sum(axis=0)))
        flat, vrot = compute_remnant_shape_and_spin(positions, velocities, masses, active)
        t_myr = step_idx * dt * CLUSTER_TIME_MYR
        hist_file.write(
            f"{step_idx},{t_myr:.6f},{sep_pc:.6f},{ke:.8f},{pe:.8f},"
            f"{drift:.6e},{net_mom:.3e},{flat:.4f},{vrot:.4f},{total_hits}\n"
        )
        hist_file.flush()
        return t_myr, sep_pc, drift, flat, vrot

    record_snapshot(0, centers)
    print(
        f"Starting cluster merger '{label}': {n_stars} stars, {n_steps} steps "
        f"({duration_myr:.1f} Myr), boundary={boundary_mode}, r_c={0.6436*scale_a:.3f} pc",
        flush=True,
    )

    for step_idx in range(1, n_steps + 1):
        # Symplectic Kick-Drift-Kick leapfrog step.
        pos_old = positions.copy()
        velocities = velocities + acc * (0.5 * dt)
        vel_half = velocities.copy()
        positions = positions + velocities * dt

        # Detect any physical star-star collisions during this step.
        hits, _ = detect_collisions(
            pos_old, vel_half, positions, masses, radii, dt, active=active, use_gravity=True
        )
        if hits:
            hits.sort(key=lambda item: item[2])  # Process earliest hit first
            already_handled = set()
            valid_hits = []
            for i, j, t_hit, rp_pc in hits:
                if i in already_handled or j in already_handled or not (active[i] and active[j]):
                    continue
                already_handled.add(i)
                already_handled.add(j)
                valid_hits.append((i, j, t_hit, rp_pc))

            if valid_hits:
                # Measure exact pre-merger total energy so placeholder mass/KE loss
                # is separated cleanly from numerical integration energy_drift.
                centers_pre = cluster_centers(positions, active, cluster_id)
                _, pot_pre = compute_cluster_gravity(positions, masses * active, centers_pre, boundary_mode)
                e_pre_merger = float(
                    0.5 * np.sum(masses[active] * np.sum(velocities[active] ** 2, axis=1))
                    + 0.5 * np.sum(masses[active] * pot_pre[active])
                )

                for i, j, t_hit, rp_pc in valid_hits:
                    total_hits += 1

                    # Record exact relative orbital parameters for 3D SPH replay.
                    m1 = float(masses[i] * CLUSTER_MASS_SOLAR)
                    m2 = float(masses[j] * CLUSTER_MASS_SOLAR)
                    r1 = float(radii[i] / SOLAR_RADIUS_IN_PC)
                    r2 = float(radii[j] / SOLAR_RADIUS_IN_PC)
                    rel_r = pos_old[j] - pos_old[i]
                    rel_v = vel_half[j] - vel_half[i]
                    dist_now = float(np.linalg.norm(rel_r))
                    mu_pair = float(masses[i] + masses[j])
                    # Subtract softened potential matching the cluster gravity field (CLUSTER_SOFTENING_PC)
                    # so arrival speeds are not biased low by unsoftened 1/r at r << eps.
                    rel_energy = 0.5 * float(np.dot(rel_v, rel_v)) - mu_pair / math.sqrt(
                        dist_now * dist_now + CLUSTER_SOFTENING_PC ** 2
                    )
                    two_e_kms2 = 2.0 * rel_energy * (CLUSTER_VEL_KMS ** 2)
                    v_inf_kms = math.sqrt(max(two_e_kms2, 0.0))
                    rp_solar = rp_pc / SOLAR_RADIUS_IN_PC
                    rp_over_d = rp_solar / (r1 + r2)

                    m_sum = float(masses[i] + masses[j])
                    pos_cm = (masses[i] * positions[i] + masses[j] * positions[j]) / m_sum
                    vel_cm = (masses[i] * velocities[i] + masses[j] * velocities[j]) / m_sum
                    t_hit_myr = ((step_idx - 1) * dt + t_hit) * CLUSTER_TIME_MYR

                    coll_file.write(
                        f"{total_hits},{step_idx},{t_hit_myr:.6f},{i},{j},"
                        f"{m1:.4f},{m2:.4f},{r1:.4f},{r2:.4f},"
                        f"{rel_r[0]:.6e},{rel_r[1]:.6e},{rel_r[2]:.6e},"
                        f"{rel_v[0]*CLUSTER_VEL_KMS:.3f},{rel_v[1]*CLUSTER_VEL_KMS:.3f},{rel_v[2]*CLUSTER_VEL_KMS:.3f},"
                        f"{rp_solar:.5f},{rp_over_d:.5f},{v_inf_kms:.3f},"
                        f"{pos_cm[0]:.6f},{pos_cm[1]:.6f},{pos_cm[2]:.6f},"
                        f"{vel_cm[0]*CLUSTER_VEL_KMS:.3f},{vel_cm[1]*CLUSTER_VEL_KMS:.3f},{vel_cm[2]*CLUSTER_VEL_KMS:.3f},"
                        f"{two_e_kms2:.4f}\n"
                    )
                    coll_file.flush()

                    # Placeholder merger in the N-body cluster run (detailed 3D gas
                    # physics is computed afterwards from collisions.csv).
                    positions[i] = pos_cm
                    velocities[i] = vel_cm
                    masses[i] = 0.95 * m_sum
                    radii[i] = ((0.95 * (m1 + m2)) ** 0.7) * SOLAR_RADIUS_IN_PC
                    active[j] = False
                    merged_step[i] = step_idx
                    removed_step[j] = step_idx

                    print(
                        f"  [Collision #{total_hits}] t={t_hit_myr:.3f} Myr: "
                        f"{m1:.1f}+{m2:.1f} M_sun, r_p={rp_solar:.2f} R_sun "
                        f"({100.0*rp_over_d:.0f}% of contact), v_inf={v_inf_kms:.1f} km/s, "
                        f"2E={two_e_kms2:.1f} (km/s)^2",
                        flush=True,
                    )

                centers_post = cluster_centers(positions, active, cluster_id)
                _, pot_post = compute_cluster_gravity(positions, masses * active, centers_post, boundary_mode)
                e_post_merger = float(
                    0.5 * np.sum(masses[active] * np.sum(velocities[active] ** 2, axis=1))
                    + 0.5 * np.sum(masses[active] * pot_post[active])
                )
                energy_ref += (e_post_merger - e_pre_merger)

        # Recompute gravity at new positions and finish the second half-kick.
        centers = cluster_centers(positions, active, cluster_id)
        acc, pot = compute_cluster_gravity(positions, masses * active, centers, boundary_mode)
        velocities = velocities + acc * (0.5 * dt)

        if step_idx % frame_every == 0 or step_idx == n_steps:
            t_myr, sep_pc, drift, flat, vrot = record_snapshot(step_idx, centers)
            if step_idx % (frame_every * 25) == 0 or step_idx == n_steps:
                elapsed = time.time() - started_at
                print(
                    f"  step {step_idx:5d}/{n_steps}  t={t_myr:5.2f} Myr  "
                    f"sep={sep_pc:5.2f} pc  flat={flat:.3f}  v/sigma={vrot:.3f}  "
                    f"drift={100.0*drift:.2f}%  hits={total_hits}  ({elapsed:.0f}s)",
                    flush=True,
                )

    hist_file.close()
    coll_file.close()
    del frames

    np.savez(
        meta_path,
        cluster_id=cluster_id,
        initial_masses_solar=initial_masses * CLUSTER_MASS_SOLAR,
        final_masses_solar=masses * CLUSTER_MASS_SOLAR,
        active=active,
        merged_step=merged_step,
        removed_step=removed_step,
        dt=dt,
        frame_every=frame_every,
        boundary_mode=boundary_mode,
        scale_a=scale_a,
        random_seed=seed,
    )
    print(
        f"Cluster merger done in {time.time() - started_at:.1f}s. "
        f"Total real collisions logged: {total_hits}.",
        flush=True,
    )
    return collisions_path


# =============================================================================
# 6. 3D SPH STAR-COLLISION REPLAY (USES THE ONE C KERNEL: sph_forces.c)
# =============================================================================
_SPH_LIB = None


def load_sph_library():
    """Compile sph_forces.c on first use and return the loaded ctypes library."""
    global _SPH_LIB
    if _SPH_LIB is not None:
        return _SPH_LIB

    source_path = os.path.join(HERE, "sph_forces.c")
    lib_path = os.path.join(HERE, "sph_forces.so")
    needs_compile = (
        not os.path.exists(lib_path)
        or os.path.getmtime(lib_path) < os.path.getmtime(source_path)
    )
    if needs_compile:
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp",
             "-shared", "-fPIC", source_path, "-o", lib_path, "-lm"],
            check=True,
        )

    _SPH_LIB = ctypes.CDLL(lib_path)
    return _SPH_LIB


def compute_sph_forces_wrapper(state, velocities, energy, softening=SPH_SOFTENING):
    """Call compute_sph_forces() in sph_forces.c and update state arrays in-place."""
    lib = load_sph_library()
    n_particles = len(state["mass"])
    dt_out = ctypes.c_double()

    pos_c = np.ascontiguousarray(state["positions"], dtype=np.float64)
    vel_c = np.ascontiguousarray(velocities, dtype=np.float64)
    mass_c = np.ascontiguousarray(state["mass"], dtype=np.float64)
    eng_c = np.ascontiguousarray(energy, dtype=np.float64)

    def ptr(arr):
        return arr.ctypes.data_as(ctypes.c_void_p)

    lib.compute_sph_forces(
        ctypes.c_int(n_particles),
        ctypes.c_double(SPH_ETA),
        ctypes.c_double(SPH_H_MAX),
        ctypes.c_double(softening),
        ctypes.c_double(SPH_GAMMA),
        ctypes.c_double(SPH_VISCOSITY),
        ctypes.c_double(SPH_COURANT),
        ptr(pos_c),
        ptr(vel_c),
        ptr(mass_c),
        ptr(eng_c),
        ptr(state["h"]),
        ptr(state["density"]),
        ptr(state["acceleration"]),
        ptr(state["heating"]),
        ptr(state["potential"]),
        ctypes.byref(dt_out),
    )
    state["dt"] = dt_out.value


def make_sph_state(positions, velocities, energy, mass, softening=SPH_SOFTENING):
    """Allocate contiguous SPH particle arrays and evaluate initial forces."""
    n = len(mass)
    state = {
        "positions": np.ascontiguousarray(positions, dtype=np.float64),
        "velocities": np.ascontiguousarray(velocities, dtype=np.float64),
        "energy": np.ascontiguousarray(energy, dtype=np.float64),
        "mass": np.ascontiguousarray(mass, dtype=np.float64),
        "h": np.full(n, 0.05, dtype=np.float64),
        "density": np.empty(n, dtype=np.float64),
        "acceleration": np.empty((3, n), dtype=np.float64),
        "heating": np.empty(n, dtype=np.float64),
        "potential": np.empty(n, dtype=np.float64),
        "dt": 0.0,
    }
    compute_sph_forces_wrapper(state, state["velocities"], state["energy"], softening=softening)
    return state


def step_sph_state(state, dt, softening=SPH_SOFTENING):
    """Kick-Drift-Kick leapfrog step for 3D SPH gas particles."""
    vel_half = state["velocities"] + state["acceleration"] * (0.5 * dt)
    eng_half = state["energy"] + state["heating"] * (0.5 * dt)
    state["positions"] += vel_half * dt

    # Predict end-of-step velocity and energy for the shock-viscosity force call.
    vel_pred = vel_half + state["acceleration"] * (0.5 * dt)
    eng_pred = np.maximum(eng_half + state["heating"] * (0.5 * dt), 1.0e-8)
    compute_sph_forces_wrapper(state, vel_pred, eng_pred, softening=softening)

    state["velocities"] = vel_half + state["acceleration"] * (0.5 * dt)
    state["energy"] = np.maximum(eng_half + state["heating"] * (0.5 * dt), 1.0e-8)


def solve_lane_emden(polytrope_index):
    """Solve the hydrostatic Lane-Emden ODE for a spherical polytropic star."""
    def rhs(xi, y):
        theta = max(y[0], 0.0)
        return [y[1], -(theta ** polytrope_index) - 2.0 * y[1] / xi]

    def hit_surface(xi, y):
        return y[0]
    hit_surface.terminal = True

    sol = solve_ivp(rhs, [1.0e-6, 20.0], [1.0, 0.0], events=hit_surface,
                    rtol=1.0e-10, atol=1.0e-12, max_step=0.01)
    xi = sol.t
    theta = np.clip(sol.y[0], 0.0, None)
    enclosed_mass = cumulative_trapezoid(4.0 * np.pi * (xi ** 2) * (theta ** polytrope_index), xi, initial=0.0)
    rho_center = (xi[-1] ** 3) / enclosed_mass[-1]
    p_center = 4.0 * np.pi * (rho_center ** 2) / ((xi[-1] ** 2) * (polytrope_index + 1.0))

    r_norm = xi / xi[-1]
    m_norm = enclosed_mass / enclosed_mass[-1]
    density = rho_center * (theta ** polytrope_index)
    pressure = p_center * (theta ** (polytrope_index + 1.0))
    return r_norm, m_norm, density, pressure


def fibonacci_sphere(count, rng):
    """Place count points evenly on a unit sphere with a random 3D rotation."""
    idx = np.arange(count, dtype=np.float64)
    z = 1.0 - (2.0 * idx + 1.0) / count
    angle = math.pi * (3.0 - math.sqrt(5.0)) * idx
    ring = np.sqrt(1.0 - z ** 2)
    pts = np.vstack([ring * np.cos(angle), ring * np.sin(angle), z])
    rot_matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return rot_matrix @ pts


def build_settled_star(n_points, star_mass, cache_dir):
    """Build (or load from cache) a hydrostatically settled 3D SPH star."""
    os.makedirs(cache_dir, exist_ok=True)
    tag = f"{n_points}" if abs(star_mass - 1.0) < 1e-6 else f"{n_points}_mass{star_mass:.1f}"
    cache_path = os.path.join(cache_dir, f"star_{tag}.npz")
    if os.path.exists(cache_path):
        saved = np.load(cache_path)
        return saved["positions"], saved["energy"], saved["mass"]

    radius, poly_index = POLYTROPE_MODELS[star_mass]
    r_prof, m_prof, rho_prof, p_prof = solve_lane_emden(poly_index)

    # Use nested concentric shells with lighter parcels near the surface.
    parcel_weight = np.sqrt(np.maximum(rho_prof / rho_prof[0], SPH_MASS_RATIO ** (-2)))
    number_density = rho_prof / parcel_weight
    total_int = float(np.trapezoid(4.0 * np.pi * (r_prof ** 2) * number_density, r_prof))
    number_density *= n_points / total_int

    shell_coord = cumulative_trapezoid(number_density ** (1.0 / 3.0), r_prof, initial=0.0)
    cum_points = cumulative_trapezoid(4.0 * np.pi * (r_prof ** 2) * number_density, r_prof, initial=0.0)
    shell_edges = np.interp(np.arange(int(shell_coord[-1]) + 1), shell_coord, r_prof)
    shell_edges[-1] = 1.0

    rng = np.random.default_rng(0)
    pos_list, mass_list, entropy_list = [], [], []
    for r_in, r_out in zip(shell_edges[:-1], shell_edges[1:]):
        n_shell = max(1, round(float(np.interp(r_out, r_prof, cum_points) - np.interp(r_in, r_prof, cum_points))))
        m_low = float(np.interp(r_in, r_prof, m_prof))
        m_high = float(np.interp(r_out, r_prof, m_prof))
        r_mid = float(np.interp(0.5 * (m_low + m_high), m_prof, r_prof))
        ent_mid = float(np.interp(r_mid, r_prof, p_prof / (np.maximum(rho_prof, 1.0e-30) ** SPH_GAMMA)))

        pos_list.append(r_mid * fibonacci_sphere(n_shell, rng))
        mass_list.append(np.full(n_shell, (m_high - m_low) / n_shell))
        entropy_list.append(np.full(n_shell, ent_mid))

    positions = np.concatenate(pos_list, axis=1)
    mass = np.concatenate(mass_list)
    entropy = np.concatenate(entropy_list)

    # Settle in unit mass & unit radius with gentle friction until velocities vanish.
    scaled_soft = SPH_SOFTENING / radius
    state = make_sph_state(positions, np.zeros_like(positions), entropy, mass, softening=scaled_soft)
    state["energy"] = entropy * (state["density"] ** (SPH_GAMMA - 1.0)) / (SPH_GAMMA - 1.0)
    compute_sph_forces_wrapper(state, state["velocities"], state["energy"], softening=scaled_soft)

    print(f"  Settling new {star_mass:.1f} M_sun star ({len(mass)} points)...", flush=True)
    for stage_duration, friction_time in SPH_SETTLING_STAGES:
        t_cur = 0.0
        while t_cur < stage_duration:
            dt = state["dt"]
            step_sph_state(state, dt, softening=scaled_soft)
            state["velocities"] *= math.exp(-dt / friction_time)
            state["energy"] = entropy * (state["density"] ** (SPH_GAMMA - 1.0)) / (SPH_GAMMA - 1.0)
            t_cur += dt

    # Center on CM and scale to physical solar units.
    pos_centered = state["positions"] - (state["mass"] * state["positions"]).sum(axis=1, keepdims=True)
    pos_phys = pos_centered * radius
    eng_phys = state["energy"] * (star_mass / radius)
    mass_phys = mass * star_mass

    np.savez(cache_path, positions=pos_phys, energy=eng_phys, mass=mass_phys)
    return pos_phys, eng_phys, mass_phys


def measure_sph_remnant(state, is_merged=True):
    """Iteratively remove unbound gas (KE_rel + gamma*u + Phi >= 0) to measure remnant.

    Uses total Bernoulli specific energy including enthalpy u + P/rho = gamma*u
    (5/3 * u for monatomic gas), matching convergence_study/ and Lombardi et al.
    Also computes ballistic escaped fraction (KE_rel + Phi >= 0) for reference.
    If is_merged is False, returns NaN for r90_solar rather than a fake single-star radius.
    """
    pos = state["positions"].T      # shape (N, 3)
    vel = state["velocities"].T     # shape (N, 3)
    mass = state["mass"]
    thermal_u = state["energy"]
    pot = state["potential"]

    bound = np.ones(len(mass), dtype=bool)
    pot_bound = pot
    rel_ke = np.zeros(len(mass))
    for _ in range(15):
        if not bound.any():
            return 0.0, 1.0, 1.0, np.zeros(3), float("nan")
        v_cm = np.average(vel[bound], axis=0, weights=mass[bound])
        rel_ke = 0.5 * np.sum((vel - v_cm) ** 2, axis=1)

        # Remove gravitational pull of unbound particles from the potential.
        unbound = ~bound
        if unbound.any():
            pot_removed = np.zeros(len(mass))
            u_pos = pos[unbound]
            u_mass = mass[unbound]
            for start in range(0, len(mass), 500):
                chunk = slice(start, start + 500)
                diff = pos[chunk, None, :] - u_pos[None, :, :]
                dist = np.sqrt(np.sum(diff ** 2, axis=2) + SPH_SOFTENING ** 2)
                pot_removed[chunk] = -(u_mass / dist).sum(axis=1)
            pot_removed[unbound] += mass[unbound] / SPH_SOFTENING
            pot_bound = pot - pot_removed
        else:
            pot_bound = pot

        new_bound = (rel_ke + SPH_GAMMA * thermal_u + pot_bound) < 0.0
        if np.array_equal(new_bound, bound):
            break
        bound = new_bound

    if not bound.any():
        return 0.0, 1.0, 1.0, np.zeros(3), float("nan")

    total_mass = float(mass.sum())
    m_rem = float(mass[bound].sum())
    escaped_frac = 1.0 - m_rem / total_mass
    escaped_ballistic = float(mass[(rel_ke + pot_bound) >= 0.0].sum()) / total_mass
    v_rem_kms = np.average(vel[bound], axis=0, weights=mass[bound]) * SPH_VEL_KMS

    if not is_merged:
        return m_rem, escaped_frac, escaped_ballistic, v_rem_kms, float("nan")

    # Density-weighted center and 90% enclosed mass radius of the merged star.
    weights = mass[bound] * state["density"][bound]
    center = np.average(pos[bound], axis=0, weights=weights)
    radii = np.linalg.norm(pos[bound] - center, axis=1)
    order = np.argsort(radii)
    cum_mass = np.cumsum(mass[bound][order]) / m_rem
    r90_solar = float(np.interp(0.90, cum_mass, radii[order]))
    return m_rem, escaped_frac, escaped_ballistic, v_rem_kms, r90_solar


def load_or_scale_star(n_points, m_raw, r_raw, cache_dir):
    """Load a settled base star (0.5 or 1.0 M_sun), scaling homologously for merged stars."""
    if abs(m_raw - 0.5) < 0.02:
        pos, eng, mass = build_settled_star(n_points, 0.5, cache_dir)
        return pos, eng, mass, 0.5, POLYTROPE_MODELS[0.5][0]

    pos, eng, mass = build_settled_star(n_points, 1.0, cache_dir)
    if abs(m_raw - 1.0) < 0.02:
        return pos, eng, mass, 1.0, POLYTROPE_MODELS[1.0][0]

    # Sequential (2nd-generation) merger: scale the n=3 polytrope homologously to (m_raw, r_raw).
    print(f"  Note: scaling settled n=3 star homologously to {m_raw:.2f} M_sun, {r_raw:.2f} R_sun", flush=True)
    return pos * r_raw, eng * (m_raw / r_raw), mass * m_raw, m_raw, r_raw


def run_star_collision_replay(hit_row, n_points, max_hours, post_merge_hours,
                              frame_hours, output_dir, label, random_seed=-1):
    """Replay one logged cluster collision in 3D SPH until merged + settled,
    separated grazing flyby (> 6 R_sun and receding), or max_hours.
    """
    if n_points < SPH_MIN_POINTS:
        raise ValueError(
            f"sph_points_per_star = {n_points} is too low (minimum is {SPH_MIN_POINTS})."
        )

    hit_id = int(hit_row["hit_id"])
    prefix = os.path.join(output_dir, f"sph_{label}_hit{hit_id}")
    # Remove any stale replay files from earlier runs before starting so a failed
    # replay can never leave outdated outputs behind for the movie renderer.
    for stale in (f"{prefix}_frames.npy", f"{prefix}_mass.npy", f"{prefix}_meta.npz"):
        if os.path.exists(stale):
            os.remove(stale)
    m1_raw, m2_raw = float(hit_row["m1_solar"]), float(hit_row["m2_solar"])
    r1_raw, r2_raw = float(hit_row["r1_solar"]), float(hit_row["r2_solar"])
    rp_solar = float(hit_row["rp_solar"])
    v_inf_kms = float(hit_row["v_inf_kms"])
    names = getattr(hit_row.dtype, "names", None) or ()
    two_e_kms2 = float(hit_row["two_e_kms2"]) if "two_e_kms2" in names else (v_inf_kms ** 2)

    cache_dir = os.path.join(output_dir, "settled_stars")
    pos1, eng1, mass1, m1, r1_rad = load_or_scale_star(n_points, m1_raw, r1_raw, cache_dir)
    pos2, eng2, mass2, m2, r2_rad = load_or_scale_star(n_points, m2_raw, r2_raw, cache_dir)
    first_count = len(mass1)

    # Start two stars at D_0 = 2 * (R1 + R2) (clamped inside apocenter for tight bound orbits)
    # on the exact two-body orbit matching the cluster-logged pericenter rp_solar and 2*E.
    start_sep = 2.0 * (r1_rad + r2_rad)
    m_tot = m1 + m2
    two_e_code = two_e_kms2 / (SPH_VEL_KMS ** 2)
    rp_safe = max(rp_solar, 1.0e-4)
    v_peri_sq = two_e_code + 2.0 * m_tot / rp_safe
    if v_peri_sq < 0.0:
        two_e_code = -2.0 * m_tot / rp_safe + 1.0e-8
        v_peri_sq = 1.0e-8
    if two_e_code < 0.0:
        L_sq = (rp_safe ** 2) * v_peri_sq
        disc = max(0.0, 1.0 + two_e_code * L_sq / (m_tot ** 2))
        ecc = math.sqrt(disc)
        semi_major = -m_tot / two_e_code
        r_apo = semi_major * (1.0 + ecc)
        if r_apo > rp_safe:
            start_sep = min(start_sep, max(rp_safe * 1.02, 0.95 * r_apo))
    v_rel_sq = max(two_e_code + 2.0 * m_tot / start_sep, 0.0)
    v_rel = math.sqrt(v_rel_sq)
    v_tan = (rp_solar / start_sep) * math.sqrt(v_peri_sq)
    v_rad = math.sqrt(max(v_rel_sq - v_tan ** 2, 0.0))

    offset = np.array([[start_sep], [0.0], [0.0]])
    rel_vel = np.array([[-v_rad], [v_tan], [0.0]])
    frac2 = m2 / m_tot
    frac1 = m1 / m_tot

    positions = np.hstack([pos1 + frac2 * offset, pos2 - frac1 * offset])
    velocities = np.hstack([
        np.broadcast_to(frac2 * rel_vel, pos1.shape).copy(),
        np.broadcast_to(-frac1 * rel_vel, pos2.shape).copy(),
    ])
    energy = np.concatenate([eng1, eng2])
    mass = np.concatenate([mass1, mass2])

    state = make_sph_state(positions, velocities, energy, mass)
    e0 = float(
        0.5 * np.sum(mass * np.sum(state["velocities"] ** 2, axis=0))
        + np.sum(mass * state["energy"])
        + 0.5 * np.sum(mass * state["potential"])
    )

    max_time = max_hours / SPH_TIME_HOURS
    post_merge_time = post_merge_hours / SPH_TIME_HOURS
    frame_dt = frame_hours / SPH_TIME_HOURS

    def pack_frame():
        return np.column_stack([
            state["positions"].T,
            state["velocities"].T,
            state["energy"],
            state["density"],
            state["h"],
        ]).astype(np.float32)

    def core_separation_and_energy():
        w1 = mass[:first_count] * state["density"][:first_count]
        w2 = mass[first_count:] * state["density"][first_count:]
        c1 = np.average(state["positions"][:, :first_count], axis=1, weights=w1)
        c2 = np.average(state["positions"][:, first_count:], axis=1, weights=w2)
        vc1 = np.average(state["velocities"][:, :first_count], axis=1, weights=w1)
        vc2 = np.average(state["velocities"][:, first_count:], axis=1, weights=w2)
        sep = float(np.linalg.norm(c2 - c1))
        vrel_sq = float(np.sum((vc2 - vc1) ** 2))
        e_orb = 0.5 * vrel_sq - m_tot / max(sep, 1.0e-6)
        return sep, e_orb

    frames = [pack_frame()]
    sep0, e_orb_now = core_separation_and_energy()
    separations = [sep0]
    t_now = 0.0
    next_frame = frame_dt
    merged_since = None
    max_drift = 0.0
    steps = 0
    started_at = time.time()

    print(
        f"Replaying Collision #{hit_id} ({m1:.2f}+{m2:.2f} M_sun, r_p={rp_solar:.2f} R_sun, "
        f"v_inf={v_inf_kms:.1f} km/s, 2E={two_e_kms2:.1f}) up to {max_hours:.1f} h at {n_points} pts/star...",
        flush=True,
    )

    while t_now < max_time - 1.0e-9:
        dt = min(state["dt"], next_frame - t_now, max_time - t_now)
        if dt <= 0.0:
            break
        step_sph_state(state, dt)
        t_now += dt
        steps += 1

        if t_now >= next_frame - 1.0e-10 or t_now >= max_time - 1.0e-9:
            frames.append(pack_frame())
            sep_now, e_orb_now = core_separation_and_energy()
            separations.append(sep_now)

            e_now = float(
                0.5 * np.sum(mass * np.sum(state["velocities"] ** 2, axis=0))
                + np.sum(mass * state["energy"])
                + 0.5 * np.sum(mass * state["potential"])
            )
            drift_now = abs(e_now - e0) / abs(e0)
            max_drift = max(max_drift, drift_now)
            if max_drift > SPH_MAX_ENERGY_DRIFT:
                raise RuntimeError(
                    f"SPH replay Hit #{hit_id} aborted: energy drift reached "
                    f"{100.0 * max_drift:.2f}% (limit {100.0 * SPH_MAX_ENERGY_DRIFT:.1f}%)."
                )

            if sep_now < SPH_MERGED_SEP_SOLAR:
                if merged_since is None:
                    merged_since = t_now
            else:
                merged_since = None

            if merged_since is not None and (t_now - merged_since) >= post_merge_time:
                break
            # Stop early ONLY for genuinely unbound receding flybys (E_orb >= 0);
            # keep integrating bound tidal-capture binaries so they can turn around and merge.
            if (
                len(separations) >= 2
                and sep_now > SPH_SEPARATED_STOP_SOLAR
                and sep_now > separations[-2]
                and e_orb_now >= 0.0
                and (t_now * SPH_TIME_HOURS) > 1.5
            ):
                break
            next_frame = min(next_frame + frame_dt, max_time)

    min_merge_persist = min(post_merge_time, 0.5 / SPH_TIME_HOURS)
    is_merged = (
        (merged_since is not None)
        and (separations[-1] < SPH_MERGED_SEP_SOLAR)
        and ((t_now - merged_since) >= min_merge_persist)
    )
    if is_merged:
        outcome = "merged"
    elif separations[-1] < SPH_MERGED_SEP_SOLAR:
        outcome = "merging"
    elif e_orb_now < 0.0:
        outcome = "bound_binary"
    else:
        outcome = "unbound_flyby"
    actual_hours = t_now * SPH_TIME_HOURS
    m_rem, escaped_frac, escaped_ballistic, v_rem_kms, r90_solar = measure_sph_remnant(
        state, is_merged=is_merged
    )
    v_kick_mag = float(np.linalg.norm(v_rem_kms))

    np.save(f"{prefix}_frames.npy", np.array(frames, dtype=np.float32))
    np.save(f"{prefix}_mass.npy", mass)
    np.savez(
        f"{prefix}_meta.npz",
        hit_id=hit_id,
        random_seed=random_seed,
        m1=m1,
        m2=m2,
        rp_solar=rp_solar,
        rp_over_d=float(hit_row["rp_over_d"]),
        v_inf_kms=v_inf_kms,
        two_e_kms2=two_e_kms2,
        merged=is_merged,
        outcome=outcome,
        end_e_orb=e_orb_now,
        duration_hours=actual_hours,
        end_separation_solar=float(separations[-1]),
        m_remnant=m_rem,
        escaped_frac=escaped_frac,
        escaped_ballistic=escaped_ballistic,
        v_kick_kms=v_rem_kms,
        v_kick_mag_kms=v_kick_mag,
        r90_solar=r90_solar,
        energy_drift=max_drift,
        frame_interval=frame_dt,
        first_count=first_count,
        separations=np.array(separations),
    )

    if is_merged:
        print(
            f"  Done Hit #{hit_id} [MERGED at {actual_hours:.1f} h] in {time.time() - started_at:.0f}s "
            f"({steps} steps): M_rem={m_rem:.3f} M_sun (esc {100.0*escaped_frac:.2f}%), "
            f"r90={r90_solar:.2f} R_sun, kick={v_kick_mag:.2f} km/s, drift={100.0*max_drift:.3f}%",
            flush=True,
        )
    else:
        tag = {"merging": "MERGING AT CAP", "bound_binary": "BOUND BINARY"}.get(outcome, "UNBOUND FLYBY")
        print(
            f"  Done Hit #{hit_id} [{tag} after {actual_hours:.1f} h, end sep={separations[-1]:.2f} R_sun, "
            f"E_orb={e_orb_now:.3f}] in {time.time() - started_at:.0f}s ({steps} steps): "
            f"esc={100.0*escaped_frac:.2f}%, drift={100.0*max_drift:.3f}%",
            flush=True,
        )


def replay_all_collisions(config, output_dir, collisions_path):
    """Read collisions_<label>.csv and run 3D SPH replays for every logged hit."""
    label = str(config["run_name"])
    n_points = int(config["sph_points_per_star"])
    max_hours = float(config.get("sph_max_hours", config.get("sph_duration_hours", 20.0)))
    post_merge_hours = float(config.get("sph_post_merge_hours", 2.5))
    frame_hours = float(config["sph_frame_interval_hours"])
    random_seed = int(config.get("random_seed", -1))

    if n_points < SPH_MIN_POINTS:
        raise ValueError(
            f"sph_points_per_star = {n_points} is too low (minimum is {SPH_MIN_POINTS})."
        )
    if not os.path.exists(collisions_path):
        raise FileNotFoundError(f"Collisions file not found: {collisions_path}")

    data = np.genfromtxt(collisions_path, delimiter=",", names=True)
    if data.size == 0:
        print("No star collisions occurred; skipping SPH replay.")
        return

    rows = [data] if data.ndim == 0 else list(data)
    failures = []
    for row in rows:
        hit_id = int(row["hit_id"])
        try:
            run_star_collision_replay(
                row, n_points, max_hours, post_merge_hours, frame_hours,
                output_dir, label, random_seed=random_seed,
            )
        except Exception as exc:
            print(f"  [ERROR] Hit #{hit_id} failed ({exc}); continuing with remaining replays.", flush=True)
            failures.append((hit_id, str(exc)))

    if failures:
        print(f"Completed replays with {len(failures)} failure(s): {[h for h, _ in failures]}", flush=True)


def validate_config(config, run_replays=True):
    """Fail fast on invalid config settings before starting a long cluster run."""
    mode = str(config["boundary_mode"])
    if mode not in ("isolated", "periodic"):
        raise ValueError(f"Invalid boundary_mode '{mode}'. Must be 'isolated' or 'periodic'.")
    if int(config["stars_per_cluster"]) < 100:
        raise ValueError("stars_per_cluster must be at least 100.")
    if run_replays and int(config["sph_points_per_star"]) < SPH_MIN_POINTS:
        raise ValueError(
            f"sph_points_per_star = {config['sph_points_per_star']} is too low "
            f"(minimum is {SPH_MIN_POINTS})."
        )


def main():
    arg_parser = argparse.ArgumentParser(description="Globular cluster merger + 3D SPH collision engine")
    arg_parser.add_argument("config", nargs="?", default=os.path.join(HERE, "config.txt"),
                            help="Path to plain-text config file (default: config.txt)")
    arg_parser.add_argument("--cluster-only", action="store_true",
                            help="Run only the globular cluster merger (skip SPH replays)")
    arg_parser.add_argument("--replay-only", action="store_true",
                            help="Replay SPH collisions from saved output/collisions_<run_name>.csv")
    args = arg_parser.parse_args()

    if args.cluster_only and args.replay_only:
        raise ValueError("Cannot specify both --cluster-only and --replay-only.")

    config = load_config(args.config)
    validate_config(config, run_replays=not args.cluster_only)
    output_dir = os.path.join(HERE, "output")
    label = str(config["run_name"])
    collisions_path = os.path.join(output_dir, f"collisions_{label}.csv")

    if not args.replay_only:
        collisions_path = run_cluster_merger(config, output_dir)
    if not args.cluster_only:
        replay_all_collisions(config, output_dir, collisions_path)


if __name__ == "__main__":
    main()
