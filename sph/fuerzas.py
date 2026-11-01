import numpy as np
from numba import njit, prange
from .nucleos import gradW_spiky, lapW_visc
from .estado import presion_tait_limitada

@njit(parallel=True)
def fuerzas_sph(posicion, velocidad, masa, densidad, vecinas, n_vecinas, h,
                          rho0, c0, gamma_tait, viscosidad, amortiguacion_presion,
                          fuerza_salida, N, fuerza_par_max, gravedad_y):

    rho_min = 1e-6                                          # densidad mínima para estabilidad

    for i in prange(N):                                     # para cada partícula i
        rhoi = max(densidad[i], rho_min)                    # ρ_i (clamp)
        p_i = presion_tait_limitada(rhoi, rho0, c0, gamma_tait, amortiguacion_presion)  # p_i(ρ_i)
        #print("------------------------------")
        #print("particula =", i)
        #print("Presion I =", p_i)

        fx = 0.0; fy = 0.0; fz = 0.0                        # acumuladores de fuerza

        xi0 = posicion[i,0]                                 # x_i
        xi1 = posicion[i,1]                                 # y_i
        xi2 = posicion[i,2]                                 # z_i

        vi0 = velocidad[i,0]                                # vxi
        vi1 = velocidad[i,1]                                # vyi
        vi2 = velocidad[i,2]                                # vzi

        mi = masa[i]                                      # masa de i (para F = m a)

        nv = n_vecinas[i]                                   # nº vecinas

        for k in range(nv):                                 # recorrer vecinas j
            j = vecinas[i, k]                               # índice de j

            rijx = xi0 - posicion[j,0]                      # r_ij.x = x_i - x_j
            rijy = xi1 - posicion[j,1]                      # r_ij.y
            rijz = xi2 - posicion[j,2]                      # r_ij.z

            r2 = rijx*rijx + rijy*rijy + rijz*rijz          # |r_ij|^2

            if r2 > 1e-12:                                  # evitar división por cero
                r = np.sqrt(r2)                             # |r_ij|

                if r < h:                                   # dentro del soporte del kernel
                    # gradiente Spiky: dirección de fuerza de presión
                    gx, gy, gz = gradW_spiky(rijx, rijy, rijz, r, h)

                    rhoj = max(densidad[j], rho_min)        # ρ_j
                    p_j = presion_tait_limitada(rhoj, rho0, c0, gamma_tait, amortiguacion_presion)  # p_j
 
                    #print("Presion J =", p_j)

                    # Coeficiente simétrico de presión:
                    # -m_j * (p_i/ρ_i^2 + p_j/ρ_j^2)
                    coef = - mi * masa[j] * ((p_i/(rhoi*rhoi)) + (p_j/(rhoj*rhoj)))

                    # Fuerza de presión de j sobre i
                    fxij = coef * gx
                    fyij = coef * gy
                    fzij = coef * gz

                    # -------- Limitador par numérico --------
                    mag2 = fxij*fxij + fyij*fyij + fzij*fzij
                    if mag2 > fuerza_par_max*fuerza_par_max:
                        mag = np.sqrt(mag2)
                        s = fuerza_par_max / (mag + 1e-12)
                        fxij *= s; fyij *= s; fzij *= s

                    # Acumular presión
                    fx += fxij; fy += fyij; fz += fzij

                    # -------- Viscosidad (Navier–Stokes) --------
                    if viscosidad > 0.0:
                        lapW = lapW_visc(r, h)  # ∇²W
                        vjx = velocidad[j,0]                 # v_xj
                        vjy = velocidad[j,1]                 # v_yj
                        vjz = velocidad[j,2]                 # v_zj

                        # μ * (m_j/ρ_j) * ∇²W
                        escala = mi * viscosidad * lapW * (masa[j] / rhoj)

                        # Contribución viscosidad: tira v_i hacia v_j
                        fx += escala * (vjx - vi0)
                        fy += escala * (vjy - vi1)
                        fz += escala * (vjz - vi2)

        # -------- Gravedad (fuerza de volumen) --------
        fy += gravedad_y * mi                                      # F_y += m g

        # Guardar fuerza total
        fuerza_salida[i,0] = fx
        fuerza_salida[i,1] = fy
        fuerza_salida[i,2] = fz
