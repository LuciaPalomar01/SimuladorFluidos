import numpy as np
from numba import njit, prange
from .nucleos import W_cubic


@njit(parallel=True)
def densidad_numerica(posicion, vecinas, n_vecinas, h, delta_salida, N):

    for i in prange(N):
        delta = W_cubic(0.0, h)                             # autocontribución

        xi0 = posicion[i,0]
        xi1 = posicion[i,1]
        xi2 = posicion[i,2]
        nv  = n_vecinas[i]

        for k in range(nv):
            j  = vecinas[i, k]
            dx = xi0 - posicion[j,0]
            dy = xi1 - posicion[j,1]
            dz = xi2 - posicion[j,2]
            r  = np.sqrt(dx*dx + dy*dy + dz*dz)
            if r < 2.0 * h:                                 # soporte cúbico = 2h
                delta += W_cubic(r, h)

        delta_salida[i] = max(delta, 1e-12)


@njit(parallel=True)
def densidad_masa(masa, posicion, vecinas, n_vecinas, h, densidad_salida, N):
    for i in prange(N):
        rho = masa[i] * W_cubic(0.0, h)

        xi0 = posicion[i,0]
        xi1 = posicion[i,1]
        xi2 = posicion[i,2]
        nv  = n_vecinas[i]

        for k in range(nv):
            j  = vecinas[i, k]
            dx = xi0 - posicion[j,0]
            dy = xi1 - posicion[j,1]
            dz = xi2 - posicion[j,2]
            r  = np.sqrt(dx*dx + dy*dy + dz*dz)
            if r < 2.0 * h:
                rho += masa[j] * W_cubic(r, h)

        densidad_salida[i] = max(rho, 1e-6)
