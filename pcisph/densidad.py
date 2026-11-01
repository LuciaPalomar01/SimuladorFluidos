# -------------------------------------------------------------------------
# Densidad SPH para PCISPH
# -------------------------------------------------------------------------
# Igual que sph/densidad.py pero con dos variantes:
#   densidad_sph      → usa posiciones actuales x(t), se llama una vez por paso
#   densidad_predicha → usa posiciones predichas x*, se llama en cada iteración
#                       del corrector para estimar ρ* con las posiciones adelantadas
# -------------------------------------------------------------------------

import numpy as np
from numba import njit, prange
from .nucleos import W_poly6


@njit(parallel=True)
def densidad_sph(masa, posicion, vecinas, n_vecinas, h, densidad_salida, N):
    """Densidad estándar: ρ_i = Σ_j m_j W(r_ij, h)"""
    rho_min = 1e-6

    for i in prange(N):
        rho = masa[i] * W_poly6(0.0, h)                    # autocontribución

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
            if r < h:
                rho += masa[j] * W_poly6(r, h)

        densidad_salida[i] = max(rho, rho_min)


@njit(parallel=True)
def densidad_predicha(masa, pos_pred, vecinas, n_vecinas, h, densidad_salida, N):
    rho_min = 1e-6

    for i in prange(N):
        rho = masa[i] * W_poly6(0.0, h)

        xi0 = pos_pred[i,0]
        xi1 = pos_pred[i,1]
        xi2 = pos_pred[i,2]
        nv  = n_vecinas[i]

        for k in range(nv):
            j  = vecinas[i, k]
            dx = xi0 - pos_pred[j,0]
            dy = xi1 - pos_pred[j,1]
            dz = xi2 - pos_pred[j,2]
            r  = np.sqrt(dx*dx + dy*dy + dz*dz)
            if r < h:
                rho += masa[j] * W_poly6(r, h)

        densidad_salida[i] = max(rho, rho_min)
