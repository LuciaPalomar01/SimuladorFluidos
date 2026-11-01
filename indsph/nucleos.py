# -------------------------------------------------------------------------
# Kernels SPH para INDSPH
# -------------------------------------------------------------------------
# El artículo (Sección 3.2) cita la cubic spline como kernel W.
# Usamos cubic spline para densidad numérica y gradiente de presión.
# Se mantienen Poly6/Spiky/lapVisc por compatibilidad con el resto.
#
# Cubic spline (Monaghan 1992):
#   q = r/h,  σ_3D = 1/(π h³),  soporte = 2h
#   W = σ * (1 - 1.5q² + 0.75q³)   si 0 ≤ q < 1
#   W = σ * 0.25*(2-q)³              si 1 ≤ q < 2
# -------------------------------------------------------------------------

import numpy as np
from numba import njit


@njit
def W_cubic(r, h):
    q     = r / h
    sigma = 1.0 / (np.pi * h * h * h)
    if q < 1.0:
        return sigma * (1.0 - 1.5*q*q + 0.75*q*q*q)
    elif q < 2.0:
        t = 2.0 - q
        return sigma * 0.25 * t * t * t
    return 0.0


@njit
def gradW_cubic(rijx, rijy, rijz, r, h):
    if r < 1e-12 or r >= 2.0 * h:
        return 0.0, 0.0, 0.0
    q     = r / h
    sigma = 1.0 / (np.pi * h * h * h)
    if q < 1.0:
        dWdr = sigma * (-3.0*q + 2.25*q*q) / h
    else:
        t    = 2.0 - q
        dWdr = sigma * (-0.75 * t * t) / h
    c = dWdr / r
    return c*rijx, c*rijy, c*rijz


@njit
def lapW_cubic(r, h):
    if r < 1e-12:
        q = 0.0
    else:
        q = r / h
    if q < 1.0:
        sigma = 1.0 / (np.pi * h * h * h)
        return (sigma / (h * h)) * (-9.0 + 9.0 * q)
    elif q < 2.0:
        sigma = 1.0 / (np.pi * h * h * h)
        t = 2.0 - q
        return (sigma / (h * h)) * (1.5 * t - 1.5 * t * t / q)
    return 0.0


@njit
def lapW_visc_2h(r, h):
    if r < 0.0 or r >= 2.0 * h:
        return 0.0
    q = r / h
    return 45.0 / (np.pi * h**5) * (1.0 - 0.5 * q)


