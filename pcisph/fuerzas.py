# -------------------------------------------------------------------------
# Fuerzas PCISPH
# -------------------------------------------------------------------------

import numpy as np
from numba import njit, prange
from .nucleos import gradW_spiky, lapW_visc


@njit(parallel=True)
def fuerzas_no_presion(posicion, velocidad, masa, densidad, vecinas, n_vecinas,
                       h, viscosidad, gravedad_y, fuerza_salida, N):

    rho_min = 1e-6

    for i in prange(N):
        mi   = masa[i]
        rhoi = max(densidad[i], rho_min)

        fx = 0.0
        fy = mi * gravedad_y                                # gravedad
        fz = 0.0

        xi0 = posicion[i,0]; xi1 = posicion[i,1]; xi2 = posicion[i,2]
        vi0 = velocidad[i,0]; vi1 = velocidad[i,1]; vi2 = velocidad[i,2]
        nv  = n_vecinas[i]

        for k in range(nv):
            j  = vecinas[i, k]
            mj = masa[j]
            rhoj = max(densidad[j], rho_min)

            rijx = xi0 - posicion[j,0]
            rijy = xi1 - posicion[j,1]
            rijz = xi2 - posicion[j,2]
            r2   = rijx*rijx + rijy*rijy + rijz*rijz
            if r2 < 1e-12:
                continue
            r = np.sqrt(r2)
            if r >= h:
                continue

            if viscosidad > 0.0:
                lap = lapW_visc(r, h)
                w   = mi * viscosidad * (mj / rhoj) * lap
                fx += w * (velocidad[j,0] - vi0)
                fy += w * (velocidad[j,1] - vi1)
                fz += w * (velocidad[j,2] - vi2)

        fuerza_salida[i,0] = fx
        fuerza_salida[i,1] = fy
        fuerza_salida[i,2] = fz


@njit(parallel=True)
def fuerzas_presion(posicion, masa, densidad, presion, vecinas, n_vecinas,
                    h, fuerza_p_salida, N):
    rho_min = 1e-6

    for i in prange(N):
        mi   = masa[i]
        rhoi = max(densidad[i], rho_min)
        pi   = presion[i]

        fpx = 0.0; fpy = 0.0; fpz = 0.0

        xi0 = posicion[i,0]; xi1 = posicion[i,1]; xi2 = posicion[i,2]
        nv  = n_vecinas[i]

        for k in range(nv):
            j    = vecinas[i, k]
            rhoj = max(densidad[j], rho_min)
            pj   = presion[j]

            rijx = xi0 - posicion[j,0]
            rijy = xi1 - posicion[j,1]
            rijz = xi2 - posicion[j,2]

            r2   = rijx*rijx + rijy*rijy + rijz*rijz 

            if r2 < 1e-12:
                continue
            r = np.sqrt(r2)
            if r >= h:
                continue

            gx, gy, gz = gradW_spiky(rijx, rijy, rijz, r, h)
            coef = mi * masa[j] * (pi/(rhoi*rhoi) + pj/(rhoj*rhoj)) # gradW simétrico

            # La fuerza de presión es negativa porque el gradiente apunta hacia fuera del vecino,
            # pero la fuerza es hacia dentro (atractiva) — por eso restamos.
            fpx -= coef * gx 
            fpy -= coef * gy  
            fpz -= coef * gz

        fuerza_p_salida[i,0] = fpx
        fuerza_p_salida[i,1] = fpy
        fuerza_p_salida[i,2] = fpz
