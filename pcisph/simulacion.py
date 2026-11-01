
import numpy as np
from numba import njit, prange


@njit(parallel=True)
def _predecir(pos, vel, masa, fvg, fp, dt, N, vel_pred, pos_pred):
    # Prediccion posiciones y velocidades con Euler explícito
    for i in prange(N):
        invm = 1.0 / masa[i] if masa[i] > 1e-12 else 0.0
        vx = vel[i,0] + (fvg[i,0] + fp[i,0]) * invm * dt
        vy = vel[i,1] + (fvg[i,1] + fp[i,1]) * invm * dt
        vz = vel[i,2] + (fvg[i,2] + fp[i,2]) * invm * dt
        vel_pred[i,0] = vx;  vel_pred[i,1] = vy;  vel_pred[i,2] = vz
        pos_pred[i,0] = pos[i,0] + vx * dt
        pos_pred[i,1] = pos[i,1] + vy * dt
        pos_pred[i,2] = pos[i,2] + vz * dt


