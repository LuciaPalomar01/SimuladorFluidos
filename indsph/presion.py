import numpy as np
from numba import njit, prange
from .nucleos import gradW_cubic


@njit(parallel=True)
def calcular_denominadores(posicion, masa, vecinas, n_vecinas, h, denom_salida, N):
    for i in prange(N):
        xi0 = posicion[i,0]; xi1 = posicion[i,1]; xi2 = posicion[i,2]
        mi  = masa[i]
        nv  = n_vecinas[i]

        sgx = 0.0; sgy = 0.0; sgz = 0.0    
        sg2 = 0.0                            

        for k in range(nv): # iterar sobre vecinas de i
            j  = vecinas[i, k]
            mj = masa[j]

            rijx = xi0 - posicion[j,0]
            rijy = xi1 - posicion[j,1]
            rijz = xi2 - posicion[j,2]
            r2   = rijx*rijx + rijy*rijy + rijz*rijz
            if r2 < 1e-12:
                continue
            r = np.sqrt(r2)
            if r >= 2.0 * h:
                continue

            gx, gy, gz = gradW_cubic(rijx, rijy, rijz, r, h)
            sgx += gx; sgy += gy; sgz += gz
            sg2 += (gx*gx + gy*gy + gz*gz) / mj

        # d^pi_i = |Σ∇W|² / m_i
        dpi_i = (sgx*sgx + sgy*sgy + sgz*sgz) / mi # contribución de la presión de i sobre sí misma

        denom_salida[i] = dpi_i + sg2         # denominador total 


@njit(parallel=True)
def calcular_delta_advec(posicion, vel_advec, vecinas, n_vecinas, h, delta, dt, delta_advec_salida, N):
    for i in prange(N):
        xi0 = posicion[i,0]; xi1 = posicion[i,1]; xi2 = posicion[i,2]
        vi0 = vel_advec[i,0]; vi1 = vel_advec[i,1]; vi2 = vel_advec[i,2]
        nv  = n_vecinas[i]

        div_v = 0.0    # Σ_j (v_i - v_j)·∇W_ij  = Dδ/Dt / δ_i  (Ec. 14)

        for k in range(nv):
            j  = vecinas[i, k]
            rijx = xi0 - posicion[j,0]
            rijy = xi1 - posicion[j,1]
            rijz = xi2 - posicion[j,2]
            r2   = rijx*rijx + rijy*rijy + rijz*rijz
            if r2 < 1e-12:
                continue
            r = np.sqrt(r2)
            if r >= 2.0 * h:
                continue

            gx, gy, gz = gradW_cubic(rijx, rijy, rijz, r, h)
            dvx = vi0 - vel_advec[j,0]
            dvy = vi1 - vel_advec[j,1]
            dvz = vi2 - vel_advec[j,2]
            div_v += dvx*gx + dvy*gy + dvz*gz

        delta_advec_salida[i] = delta[i] + dt * div_v


@njit(parallel=True)
def calcular_kappa(delta, delta_advec, delta0, denom, dt, kappa_salida, N):

    for i in prange(N):
        denom_i = denom[i]
        if abs(denom_i) < 1e-30:
            kappa_salida[i] = 0.0
            continue
        k = delta[i] * (delta_advec[i] - delta0[i]) / (dt * denom_i)
        kappa_salida[i] = k if k > 0.0 else 0.0   # clamp ≥ 0: evita tensile instability


@njit(parallel=True)
def calcular_fuerza_presion(posicion, vecinas, n_vecinas, h, kappa, delta, fuerza_p_salida, N):

    for i in prange(N):
        xi0 = posicion[i,0]; xi1 = posicion[i,1]; xi2 = posicion[i,2]
        ki_di = kappa[i] / delta[i]
        nv    = n_vecinas[i]

        fpx = 0.0; fpy = 0.0; fpz = 0.0

        for k in range(nv):
            j  = vecinas[i, k]
            rijx = xi0 - posicion[j,0]
            rijy = xi1 - posicion[j,1]
            rijz = xi2 - posicion[j,2]
            r2   = rijx*rijx + rijy*rijy + rijz*rijz
            if r2 < 1e-12:
                continue
            r = np.sqrt(r2)
            if r >= 2.0 * h:
                continue

            gx, gy, gz = gradW_cubic(rijx, rijy, rijz, r, h)

            # contribución de p_i sobre i (primer término, Ec. 11)
            fpx -= ki_di * gx
            fpy -= ki_di * gy
            fpz -= ki_di * gz

            # contribución de p_j sobre i (segundo término, Ec. 12)
            kj_dj = kappa[j] / delta[j]
            fpx -= kj_dj * gx
            fpy -= kj_dj * gy
            fpz -= kj_dj * gz

        # Clamp de seguridad: limitar fuerza de presión por partícula
        # para evitar NaN en el arranque cuando hay partículas con pocas vecinas.
        mag2 = fpx*fpx + fpy*fpy + fpz*fpz
        F_MAX = 1e8
        if mag2 > F_MAX*F_MAX:
            sc = F_MAX / np.sqrt(mag2)
            fpx *= sc; fpy *= sc; fpz *= sc

        fuerza_p_salida[i,0] = fpx
        fuerza_p_salida[i,1] = fpy
        fuerza_p_salida[i,2] = fpz


@njit
def error_compresion_medio(delta_advec, delta0, N):
    total = 0.0
    for i in range(N):
        if delta0[i] > 1e-12:
            total += abs(delta_advec[i] - delta0[i]) / delta0[i]
    return total / max(N, 1)


@njit(parallel=True)
def calcular_kappa_density(delta, delta0, denom, dt, kappa_salida, N):
    # Cálculo alternativo de κ_i usando solo el error de densidad sin advección.
    for i in prange(N):
        denom_i = denom[i]
        if abs(denom_i) < 1e-30:
            kappa_salida[i] = 0.0
            continue
        k = delta[i] * (delta[i] - delta0[i]) / (dt * dt * denom_i)
        # Clamp negativo para evitar tensiones no físicas en zonas de baja densidad.
        kappa_salida[i] = k if k > 0.0 else 0.0


@njit
def error_densidad_medio(delta, delta0, N):
    total = 0.0
    for i in range(N):
        if delta0[i] > 1e-12:
            total += abs(delta[i] - delta0[i]) / delta0[i]
    return total / max(N, 1)
