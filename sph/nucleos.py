import numpy as np
from numba import njit

@njit
def W_poly6(distancia, h):
    
    if 0.0 <= distancia <= h:
        hr2 = (h*h - distancia*distancia)                # (h^2 - r^2)
        return (315.0/(64.0*np.pi*h**9)) * (hr2*hr2*hr2) # coef * (h^2-r^2)^3
    return 0.0

@njit
def gradW_spiky(rijx, rijy, rijz, distancia, h):

    if 0.0 < distancia <= h:
        # coeficiente (incluye (h-r)^2 / r)
        coef = -45.0/(np.pi*h**6) * (h - distancia)*(h - distancia) / distancia
        return coef*rijx, coef*rijy, coef*rijz
    return 0.0, 0.0, 0.0

@njit
def lapW_visc(distancia, h):

    if 0.0 <= distancia <= h:
        return 45.0/(np.pi*h**6) * (h - distancia)
    return 0.0
