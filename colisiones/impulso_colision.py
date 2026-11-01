"""Colisión por impulso compartida.

Este módulo contiene `impulso_colision`, una función genérica de
respuesta de colisión por impulso con fricción cinética y límite de
velocidad. Se utiliza en varios módulos CCD (caja, esfera, cilindro, etc.)
para evitar duplicación de código y clarificar la lógica.

La función está decorada con `@njit` de Numba para que pueda ser
importada por otros módulos numba y compilada una sola vez.
"""


# ============================================================================
# impulso_colision: Calcula la respuesta de colisión (rebote + fricción)
# ============================================================================
# Entrada: velocidad antes del choque + normal de la superficie
# Proceso:
#   1. Separa velocidad en componentes normal y tangencial
#   2. Refleja normal según coeficiente de restitución (e)
#   3. Aplica fricción cinética (μ_k) a la componente tangencial
#   4. Limita cambio de velocidad total para evitar picos numéricos
# Salida: velocidad corregida tras el impulso

import numpy as np
from numba import njit


@njit
def impulso_colision(vx, vy, vz, normal_x, normal_y, normal_z, restitucion, friccion_cinetica, factor_tangencial_minimo, delta_velocidad_maxima):
    # Velocidades antes de la colision
    vx_prev = vx
    vy_prev = vy
    vz_prev = vz

    velocidad_normal = vx*normal_x + vy*normal_y + vz*normal_z

    if velocidad_normal < 0.0:
        # Componente normal de la velocidad
        vnx = velocidad_normal * normal_x
        vny = velocidad_normal * normal_y
        vnz = velocidad_normal * normal_z

        # Componentes tangenciales de la velocidad
        vtx = vx - vnx
        vty = vy - vny
        vtz = vz - vnz

        # Componente normal post-colisión (reflejada)
        vnx_post = -restitucion * vnx
        vny_post = -restitucion * vny
        vnz_post = -restitucion * vnz

        vel_tangencial = (vtx*vtx + vty*vty + vtz*vtz) ** 0.5

        # Aplicar fricción cinética a la componente tangencial
        if vel_tangencial > 1e-12: # 1e-12 para evitar división por cero
            vel_normal_entrante = -velocidad_normal
            factor = 1.0 - friccion_cinetica * (1.0 + restitucion) * (vel_normal_entrante / vel_tangencial)
            if factor < factor_tangencial_minimo:
                factor = factor_tangencial_minimo
            vtx *= factor
            vty *= factor
            vtz *= factor

        # Combinar componentes normal y tangencial para obtener la velocidad post-colisión
        vx = vnx_post + vtx
        vy = vny_post + vty
        vz = vnz_post + vtz

        # Limito el cambio de velocidad total par aque no haya cambios bruscos por tanto no habrá inestabilidad numérica
        dvx = vx - vx_prev
        dvy = vy - vy_prev
        dvz = vz - vz_prev

        delta_v2 = dvx*dvx + dvy*dvy + dvz*dvz
        max2 = delta_velocidad_maxima * delta_velocidad_maxima

        # Si el cambio de velocidad es mayor que el límite, será igual al límite. CLAMP
        if delta_v2 > max2:
            escala = delta_velocidad_maxima / (delta_v2 ** 0.5 + 1e-12)
            vx = vx_prev + dvx * escala
            vy = vy_prev + dvy * escala
            vz = vz_prev + dvz * escala

    return vx, vy, vz
