# -------------------------------------------------------------------------
# Presión PCISPH
# -------------------------------------------------------------------------

import numpy as np
from numba import njit, prange
from .nucleos import gradW_spiky


def calcular_delta(dt, masa, rho0, h, separacion):

    beta = dt * dt * masa * masa * 2.0 / (rho0 * rho0)  # β = Δt²m²(2/ρ0²)

    suma_grad  = np.zeros(3)    # Σ_j ∇W_ij
    suma_grad2 = 0.0            # Σ_j |∇W_ij|²

    for ix in range(-2, 3):
        for iy in range(-2, 3):
            for iz in range(-2, 3):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                rx = ix * separacion
                ry = iy * separacion
                rz = iz * separacion
                r  = np.sqrt(rx*rx + ry*ry + rz*rz)
                if 1e-12 < r < h:
                    gx, gy, gz = gradW_spiky(rx, ry, rz, r, h)
                    suma_grad[0] += gx
                    suma_grad[1] += gy
                    suma_grad[2] += gz
                    suma_grad2   += gx*gx + gy*gy + gz*gz

    denom = beta * (-float(np.dot(suma_grad, suma_grad)) - suma_grad2) # denominador de δ = -1/β(Σ_j ∇W_ij)² + Σ_j |∇W_ij|²

    if abs(denom) < 1e-12:
        print("[PCISPH] aviso: denominador de delta casi cero, usando 1.0")
        return 1.0

    return float(-1.0 / denom)


@njit(parallel=True)
def actualizar_presion(densidad_pred, rho0, delta, presion, p_max, N):
    for i in prange(N):
        presion[i] += delta * (densidad_pred[i] - rho0)
        if presion[i] < 0.0:
            presion[i] = 0.0
        if presion[i] > p_max:
            presion[i] = p_max


@njit
def error_densidad_max(densidad_pred, rho0, N):
    err = 0.0
    for i in range(N):
        e = abs(densidad_pred[i] - rho0) / rho0
        if e > err:
            err = e
    return err
