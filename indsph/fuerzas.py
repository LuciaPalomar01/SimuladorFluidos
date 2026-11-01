import numpy as np
from numba import njit, prange
from .nucleos import lapW_visc_2h


@njit(parallel=True)
def fuerzas_adveccion(posicion, velocidad, masa, densidad, vecinas, n_vecinas, h, viscosidad_particulas, gravedad_y, fuerza_salida, N):
    rho_min = 1e-6

    for i in prange(N):
        mi   = masa[i]
        rhoi = max(densidad[i], rho_min)
        mui  = viscosidad_particulas[i]

        fx = 0.0
        fy = mi * gravedad_y
        fz = 0.0

        xi0 = posicion[i,0]; xi1 = posicion[i,1]; xi2 = posicion[i,2]
        vi0 = velocidad[i,0]; vi1 = velocidad[i,1]; vi2 = velocidad[i,2]
        nv  = n_vecinas[i]

        for k in range(nv):
            j    = vecinas[i, k]
            mj   = masa[j]
            rhoj = max(densidad[j], rho_min)

            rijx = xi0 - posicion[j,0]
            rijy = xi1 - posicion[j,1]
            rijz = xi2 - posicion[j,2]
            r2   = rijx*rijx + rijy*rijy + rijz*rijz
            if r2 < 1e-12:
                continue
            r = np.sqrt(r2)
            if r >= 2.0 * h:
                continue

            # Viscosidad media i-j (formulación estándar multifase)
            muj     = viscosidad_particulas[j]
            mu_ij   = 0.5 * (mui + muj)

            if mu_ij > 0.0:
                lap = lapW_visc_2h(r, h)
                w   = mi * mu_ij * (mj / rhoj) * lap
                fx += w * (velocidad[j,0] - vi0)
                fy += w * (velocidad[j,1] - vi1)
                fz += w * (velocidad[j,2] - vi2)

        fuerza_salida[i,0] = fx
        fuerza_salida[i,1] = fy
        fuerza_salida[i,2] = fz
