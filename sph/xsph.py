import numpy as np
from numba import njit, prange
from .nucleos import W_poly6

@njit(parallel=True)
def xsph(velocidad, posicion, vecinas, n_vecinas, densidad, masa, h, epsilon, N, salida_dv):

    rho_min = 1e-6                                           # densidad mínima

    for i in prange(N):                                      # para cada partícula i
        dvx = 0.0; dvy = 0.0; dvz = 0.0                     # acumuladores Δv

        vi0 = velocidad[i,0]                                 # vxi
        vi1 = velocidad[i,1]                                 # vyi
        vi2 = velocidad[i,2]                                 # vzi

        xi0 = posicion[i,0]                                  # xi
        xi1 = posicion[i,1]                                  # yi
        xi2 = posicion[i,2]                                  # zi

        nv = n_vecinas[i]                                    # nº vecinas

        for k in range(nv):                                  # recorrer vecinas
            j = vecinas[i, k]                                # índice j

            dx = xi0 - posicion[j,0]                         # Δx
            dy = xi1 - posicion[j,1]                         # Δy
            dz = xi2 - posicion[j,2]                         # Δz

            r2 = dx*dx + dy*dy + dz*dz                       # r^2

            if r2 > 1e-12:                                   # evitar r=0
                r = np.sqrt(r2)                              # r

                if r < h:                                    # dentro del kernel
                    W = W_poly6(r, h)                        # kernel Poly6

                    rhoj = max(densidad[j], rho_min)         # ρ_j

                    vjx = velocidad[j,0]                     # v_xj
                    vjy = velocidad[j,1]                     # v_yj
                    vjz = velocidad[j,2]                     # v_zj

                    w = (masa[j] / rhoj) * W                 # peso (m_j/ρ_j) W

                    dvx += w * (vjx - vi0)                   # acumular Δv_x
                    dvy += w * (vjy - vi1)                   # acumular Δv_y
                    dvz += w * (vjz - vi2)                   # acumular Δv_z

        salida_dv[i,0] = epsilon * dvx                       # aplicar epsilon
        salida_dv[i,1] = epsilon * dvy
        salida_dv[i,2] = epsilon * dvz
