"""Colisiones CCD (Continuous Collision Detection) contra CAJA (AABB).
- Detecta impacto contra las 6 caras de una caja axis-aligned.
- Aplica respuesta por impulso con fricción.
"""

import numpy as np
from numba import njit, prange

# la implementación genérica de respuesta por impulso vive en su propio módulo
from .impulso_colision import impulso_colision


@njit
def toi_caja(x, y, z, vx, vy, vz,
             limx0, limx1, limy0, limy1, limz0, limz1, r):
    tiempo_impacto = 1e30
    normal_x = 0.0
    normal_y = 0.0
    normal_z = 0.0

    xmin = limx0 + r
    xmax = limx1 - r
    ymin = limy0 + r
    ymax = limy1 - r
    zmin = limz0 + r
    zmax = limz1 - r

    if abs(vx) > 1e-12:
        t = (xmin - x) / vx
        if 0.0 <= t < tiempo_impacto:
            yy = y + vy * t
            zz = z + vz * t
            if (ymin <= yy <= ymax) and (zmin <= zz <= zmax):
                tiempo_impacto = t
                normal_x, normal_y, normal_z = 1.0, 0.0, 0.0

    if abs(vx) > 1e-12:
        t = (xmax - x) / vx
        if 0.0 <= t < tiempo_impacto:
            yy = y + vy * t
            zz = z + vz * t
            if (ymin <= yy <= ymax) and (zmin <= zz <= zmax):
                tiempo_impacto = t
                normal_x, normal_y, normal_z = -1.0, 0.0, 0.0

    if abs(vy) > 1e-12:
        t = (ymin - y) / vy
        if 0.0 <= t < tiempo_impacto:
            xx = x + vx * t
            zz = z + vz * t
            if (xmin <= xx <= xmax) and (zmin <= zz <= zmax):
                tiempo_impacto = t
                normal_x, normal_y, normal_z = 0.0, 1.0, 0.0

    if abs(vy) > 1e-12:
        t = (ymax - y) / vy
        if 0.0 <= t < tiempo_impacto:
            xx = x + vx * t
            zz = z + vz * t
            if (xmin <= xx <= xmax) and (zmin <= zz <= zmax):
                tiempo_impacto = t
                normal_x, normal_y, normal_z = 0.0, -1.0, 0.0

    if abs(vz) > 1e-12:
        t = (zmin - z) / vz
        if 0.0 <= t < tiempo_impacto:
            xx = x + vx * t
            yy = y + vy * t
            if (xmin <= xx <= xmax) and (ymin <= yy <= ymax):
                tiempo_impacto = t
                normal_x, normal_y, normal_z = 0.0, 0.0, 1.0

    if abs(vz) > 1e-12:
        t = (zmax - z) / vz
        if 0.0 <= t < tiempo_impacto:
            xx = x + vx * t
            yy = y + vy * t
            if (xmin <= xx <= xmax) and (ymin <= yy <= ymax):
                tiempo_impacto = t
                normal_x, normal_y, normal_z = 0.0, 0.0, -1.0

    return tiempo_impacto, normal_x, normal_y, normal_z


@njit
def avanzar_ccd_particula_caja(x, y, z, vx, vy, vz,
                               limx0, limx1, limy0, limy1, limz0, limz1,
                               r, e, mu_k, min_tanfac, dvmax, delta_t_subpaso, slop, rest_v_eps, g_y):
    """Integra una partícula considerando solo colisiones con caja."""
    tiempo_restante = delta_t_subpaso
    iteraciones = 0

    while tiempo_restante > 1e-8 and iteraciones < 5:
        iteraciones += 1

        xmin = limx0 + r
        xmax = limx1 - r
        ymin = limy0 + r
        ymax = limy1 - r
        zmin = limz0 + r
        zmax = limz1 - r

        if x < xmin: x = xmin + slop
        elif x > xmax: x = xmax - slop
        if y < ymin: y = ymin + slop
        elif y > ymax: y = ymax - slop
        if z < zmin: z = zmin + slop
        elif z > zmax: z = zmax - slop

        tiempo_impacto, normal_x, normal_y, normal_z = toi_caja(
            x, y, z, vx, vy, vz, limx0, limx1, limy0, limy1, limz0, limz1, r
        )

        if tiempo_impacto > tiempo_restante or tiempo_impacto == 1e30:
            x += vx * tiempo_restante
            y += vy * tiempo_restante
            z += vz * tiempo_restante
            tiempo_restante = 0.0
            break

        x += vx * tiempo_impacto
        y += vy * tiempo_impacto
        z += vz * tiempo_impacto
        tiempo_restante -= tiempo_impacto

        x += normal_x * slop
        y += normal_y * slop
        z += normal_z * slop

        vx, vy, vz = impulso_colision(vx, vy, vz, normal_x, normal_y, normal_z, e, mu_k, min_tanfac, dvmax)

        if normal_y > 0.5 and -rest_v_eps < vy < rest_v_eps and g_y < 0.0:
            vy = 0.0
            vx *= max(0.0, 1.0 - 0.5*mu_k)
            vz *= max(0.0, 1.0 - 0.5*mu_k)

    return x, y, z, vx, vy, vz


# ============================================================================
# NUEVA FUNCIÓN: detectar_normal_caja
# Detecta penetración y devuelve normal de contacto SIN aplicar impulso.
# Usada por el orquestador combinado en ccd.py para resolver contactos múltiples.
# ============================================================================
@njit
def detectar_normal_caja(x, y, z, vx, vy, vz,
                          limx0, limx1, limy0, limy1, limz0, limz1, r, slop):
    """Detecta contacto con la caja, aplica push-out y devuelve la normal combinada.

    Si la partícula penetra una o más caras:
    - Aplica push-out mínimo para sacarla.
    - Devuelve la normal acumulada de todas las caras penetradas (sin normalizar).

    Si no hay penetración devuelve normal (0, 0, 0).
    NO aplica ningún impulso: eso lo hace el orquestador en ccd.py.
    """
    xmin, xmax = limx0 + r, limx1 - r
    ymin, ymax = limy0 + r, limy1 - r
    zmin, zmax = limz0 + r, limz1 - r

    nx, ny, nz = 0.0, 0.0, 0.0

    if x < xmin:
        x = xmin + slop
        if vx < 0.0:
            nx += 1.0
    elif x > xmax:
        x = xmax - slop
        if vx > 0.0:
            nx -= 1.0

    if y < ymin:
        y = ymin + slop
        if vy < 0.0:
            ny += 1.0
    elif y > ymax:
        y = ymax - slop
        if vy > 0.0:
            ny -= 1.0

    if z < zmin:
        z = zmin + slop
        if vz < 0.0:
            nz += 1.0
    elif z > zmax:
        z = zmax - slop
        if vz > 0.0:
            nz -= 1.0

    return x, y, z, nx, ny, nz


@njit(parallel=True)
def integrar_ccd_caja_numba(pos, vel, fuerzas, masa, delta_t_subpaso, vmax,
                            limx0, limx1, limy0, limy1, limz0, limz1,
                            r, e, mu_k, min_tanfac, dvmax, slop, rest_v_eps, g_y, acc_max, N):
    """Integración CCD para colisiones solo con caja (paralelizado con Numba)."""
    vmax2 = vmax * vmax

    for i in prange(N):
        invm = 1.0 / masa[i] if masa[i] > 0 else 0.0
        ax = fuerzas[i, 0] * invm
        ay = fuerzas[i, 1] * invm
        az = fuerzas[i, 2] * invm

        a2 = ax*ax + ay*ay + az*az
        if a2 > acc_max*acc_max and a2 > 0.0:
            s = acc_max / np.sqrt(a2)
            ax *= s
            ay *= s
            az *= s

        vx = vel[i, 0] + ax * delta_t_subpaso
        vy = vel[i, 1] + ay * delta_t_subpaso
        vz = vel[i, 2] + az * delta_t_subpaso

        s2 = vx*vx + vy*vy + vz*vz
        if s2 > vmax2:
            s = np.sqrt(s2)
            sc = vmax / s
            vx *= sc
            vy *= sc
            vz *= sc

        x, y, z = pos[i, 0], pos[i, 1], pos[i, 2]

        x, y, z, vx, vy, vz = avanzar_ccd_particula_caja(
            x, y, z, vx, vy, vz,
            limx0, limx1, limy0, limy1, limz0, limz1,
            r, e, mu_k, min_tanfac, dvmax, delta_t_subpaso, slop, rest_v_eps, g_y
        )

        pos[i, 0], pos[i, 1], pos[i, 2] = x, y, z
        vel[i, 0], vel[i, 1], vel[i, 2] = vx, vy, vz


def integrar_ccd_caja(posicion, velocidad, fuerza, masa, delta_t_subpaso, v_max,
                      lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
                      radio_particula, restitucion, friccion_cinetica, min_tanfac,
                      dv_col_max, slop, eps_reposo, gravedad_y, aceleracion_max, N):
    """Integración CCD para colisiones con caja (API en español)."""
    return integrar_ccd_caja_numba(
        posicion, velocidad, fuerza, masa, delta_t_subpaso, v_max,
        lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
        radio_particula, restitucion, friccion_cinetica, min_tanfac,
        dv_col_max, slop, eps_reposo, gravedad_y, aceleracion_max, N
    )
