import numpy as np
from numba import njit, prange

@njit(parallel=True)
def limitar_aceleracion(fuerza, masa, aceleracion_max, N):

    amax2 = aceleracion_max * aceleracion_max               # límite al cuadrado

    for i in prange(N):                       # para cada partícula
        invm = 1.0/masa[i] if masa[i] > 0 else 0.0          # inversa de masa (evita división repetida)

        ax = fuerza[i,0]*invm                               # a_x = F_x / m
        ay = fuerza[i,1]*invm                               # a_y
        az = fuerza[i,2]*invm                               # a_z

        a2 = ax*ax + ay*ay + az*az                          # |a|^2

        if a2 > amax2 and a2 > 0.0:                         # si excede límite
            s = aceleracion_max / np.sqrt(a2)               # factor para normalizar a acc_max
            ax *= s; ay *= s; az *= s                       # reescalar aceleración

            # Volver a convertir a fuerza: F = m a
            fuerza[i,0] = ax / (invm + 1e-12)               # dividir por invm ≈ multiplicar por m
            fuerza[i,1] = ay / (invm + 1e-12)
            fuerza[i,2] = az / (invm + 1e-12)
