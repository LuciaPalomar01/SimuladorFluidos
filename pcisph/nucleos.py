import numpy as np
from numba import njit

@njit
def W_poly6(r, h):
    if 0.0 <= r <= h:
        hr2 = h*h - r*r
        return (315.0 / (64.0 * np.pi * h**9)) * hr2 * hr2 * hr2
    return 0.0


@njit
def gradW_spiky(rijx, rijy, rijz, r, h):
    if 0.0 < r <= h:
        coef = -45.0 / (np.pi * h**6) * (h - r)**2 / r
        return coef*rijx, coef*rijy, coef*rijz
    return 0.0, 0.0, 0.0


@njit
def lapW_visc(r, h):
    if 0.0 <= r <= h:
        return 45.0 / (np.pi * h**6) * (h - r)
    return 0.0
