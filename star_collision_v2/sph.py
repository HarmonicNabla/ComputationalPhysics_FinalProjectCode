"""Moves the gas forward in time. The forces themselves are in forces.c.

Units: G = solar mass = solar radius = 1. All positions, velocities and forces are 3D.
"""
import ctypes
import os
import subprocess
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("OMP_NUM_THREADS", "8")

ETA = {1: 2.0, 3: 1.814}    # ball size h in units of the local spacing (3D: about 200 neighbours)
LARGEST_BALL = 1.0          # solar radii; stops a lone escaping parcel from growing without limit
SOFTENING = 0.02            # solar radii
VISCOSITY = 1.0
COURANT = 0.3


def load_c_code():
    source, library = f"{HERE}/forces.c", f"{HERE}/forces.so"
    if not os.path.exists(library) or os.path.getmtime(library) < os.path.getmtime(source):
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC",
                        source, "-o", library, "-lm"], check=True)
    return ctypes.CDLL(library)


C_CODE = load_c_code()


def make_gas(positions, velocities, energy, mass, gamma=5 / 3, gravity=True, dim=3):
    """positions, velocities: shape (3, parcels). energy: heat per unit mass."""
    n = len(mass)
    gas = SimpleNamespace(positions=np.array(positions, float), velocities=np.array(velocities, float),
                          energy=np.array(energy, float), mass=np.array(mass, float), gamma=gamma,
                          gravity=gravity, dim=dim, h=np.full(n, 0.05), density=np.empty(n),
                          acceleration=np.empty((3, n)), heating=np.empty(n), potential=np.empty(n))
    compute_forces(gas, gas.velocities, gas.energy)
    return gas


def compute_forces(gas, velocities, energy):
    time_step = ctypes.c_double()
    arrays = [gas.positions, velocities, gas.mass, energy, gas.h, gas.density, gas.acceleration,
              gas.heating, gas.potential]
    number = ctypes.c_double
    C_CODE.compute(len(gas.mass), gas.dim, number(ETA[gas.dim]), number(LARGEST_BALL), number(SOFTENING),
                   int(gas.gravity), number(gas.gamma), number(VISCOSITY), number(COURANT),
                   *[np.ascontiguousarray(a).ctypes.data_as(ctypes.c_void_p) for a in arrays],
                   ctypes.byref(time_step))
    gas.time_step = time_step.value


def step(gas, dt):
    """Leapfrog: half a push, a full move, half a push."""
    velocities = gas.velocities + gas.acceleration * dt / 2
    energy = gas.energy + gas.heating * dt / 2
    gas.positions += velocities * dt
    # Shock heating needs the velocity at the new time, so estimate it for the force call.
    compute_forces(gas, velocities + gas.acceleration * dt / 2,
                   np.maximum(energy + gas.heating * dt / 2, 1e-8))
    gas.velocities = velocities + gas.acceleration * dt / 2
    gas.energy = np.maximum(energy + gas.heating * dt / 2, 1e-8)


def energies(gas):
    """Total kinetic, thermal and gravitational energy."""
    return (0.5 * (gas.mass * gas.velocities**2).sum(), (gas.mass * gas.energy).sum(),
            0.5 * (gas.mass * gas.potential).sum())
