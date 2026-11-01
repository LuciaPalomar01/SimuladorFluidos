"""colisiones/ccd_esfera.py

Colisiones CCD (Continuous Collision Detection) contra ESFERA.
- Detecta impacto contra una esfera expandida (contiene obstáculo + tamaño partícula).
- Aplica respuesta por impulso con fricción.
- Optimizado para colisiones solo con esfera (sin caja).
"""

import numpy as np
from numba import njit, prange

# usar el impulso de colisión centralizado
from .impulso_colision import impulso_colision


@njit
def toi_esfera(x, y, z, vx, vy, vz, cx, cy, cz, R):
    dx = x - cx
    dy = y - cy
    dz = z - cz

    A = vx*vx + vy*vy + vz*vz
    if A < 1e-18:
        return 1e30, 0.0, 0.0, 0.0

    B = 2.0 * (dx*vx + dy*vy + dz*vz)
    C = dx*dx + dy*dy + dz*dz - R*R

    if C < 0.0:
        return 1e30, 0.0, 0.0, 0.0

    disc = B*B - 4.0*A*C
    if disc < 0.0:
        return 1e30, 0.0, 0.0, 0.0

    sqrt_disc = np.sqrt(max(0.0, disc))
    t0 = (-B - sqrt_disc) / (2.0*A)

    if t0 < 0.0:
        return 1e30, 0.0, 0.0, 0.0

    xi = x + vx*t0
    yi = y + vy*t0
    zi = z + vz*t0

    nx = xi - cx
    ny = yi - cy
    nz = zi - cz
    nlen = np.sqrt(nx*nx + ny*ny + nz*nz)
    if nlen > 1e-12:
        nx /= nlen
        ny /= nlen
        nz /= nlen
    else:
        return 1e30, 0.0, 0.0, 0.0

    return t0, nx, ny, nz


@njit
def avanzar_ccd_particula_esfera(x, y, z, vx, vy, vz, cx, cy, cz, Rexp, r, e, mu_k, min_tanfac, dvmax, delta_t_subpaso, slop, rest_v_eps, g_y):
    """Integra una partícula considerando solo colisiones con esfera."""
    tiempo_restante = delta_t_subpaso
    iteraciones = 0
    dx = x - cx; dy = y - cy; dz = z - cz
    d2 = dx*dx + dy*dy + dz*dz
    R2 = Rexp*Rexp

    if d2 < R2:
        d = np.sqrt(d2) + 1e-12
        nx = dx / d; ny = dy / d; nz = dz / d

        x = cx + nx * (Rexp + slop)
        y = cy + ny * (Rexp + slop)
        z = cz + nz * (Rexp + slop)

        vn = vx*nx + vy*ny + vz*nz
        if vn < 0.0:
            vx -= vn * nx
            vy -= vn * ny
            vz -= vn * nz

    while tiempo_restante > 1e-8 and iteraciones < 5:
        iteraciones += 1

        tiempo_impacto, normal_x, normal_y, normal_z = toi_esfera(
            x, y, z, vx, vy, vz, cx, cy, cz, Rexp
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
# NUEVA FUNCIÓN: detectar_normal_esfera
# Detecta penetración y devuelve normal de contacto SIN aplicar impulso.
# Usada por el orquestador combinado en ccd.py para resolver contactos múltiples.
# ============================================================================
@njit
def detectar_normal_esfera(x, y, z, vx, vy, vz,
                            cx, cy, cz, Rexp, slop):
    """Detecta contacto con la esfera, aplica push-out y devuelve la normal.

    Si la partícula está dentro de la esfera expandida:
    - Aplica push-out para colocarla en la superficie.
    - Devuelve la normal radial exterior en el punto de contacto.
    - Si la partícula ya se aleja (vn >= 0) devuelve normal (0,0,0).

    Si no hay penetración devuelve normal (0, 0, 0).
    NO aplica ningún impulso: eso lo hace el orquestador en ccd.py.
    """
    dx = x - cx
    dy = y - cy
    dz = z - cz
    d2 = dx*dx + dy*dy + dz*dz

    if d2 < Rexp * Rexp:
        d = np.sqrt(d2) + 1e-12
        nx = dx / d
        ny = dy / d
        nz = dz / d

        # push-out a la superficie
        x = cx + nx * (Rexp + slop)
        y = cy + ny * (Rexp + slop)
        z = cz + nz * (Rexp + slop)

        # solo hay contacto si la partícula se mueve hacia dentro
        vn = vx*nx + vy*ny + vz*nz
        if vn >= 0.0:
            return x, y, z, 0.0, 0.0, 0.0

        return x, y, z, nx, ny, nz

    return x, y, z, 0.0, 0.0, 0.0


@njit(parallel=True)
def integrar_ccd_esfera_numba(pos, vel, fuerzas, masa, delta_t_subpaso, vmax,
                              cx, cy, cz, Rexp,
                              r, e, mu_k, min_tanfac, dvmax, slop, rest_v_eps, g_y, acc_max, N):
    """Integración CCD para colisiones solo con esfera (paralelizado con Numba)."""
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

        x, y, z, vx, vy, vz = avanzar_ccd_particula_esfera(
            x, y, z, vx, vy, vz,
            cx, cy, cz, Rexp,
            r, e, mu_k, min_tanfac, dvmax, delta_t_subpaso, slop, rest_v_eps, g_y
        )

        pos[i, 0], pos[i, 1], pos[i, 2] = x, y, z
        vel[i, 0], vel[i, 1], vel[i, 2] = vx, vy, vz


def integrar_ccd_esfera(posicion, velocidad, fuerza, masa, delta_t_subpaso, v_max,
                        cx, cy, cz, radio_expandido,
                        radio_particula, restitucion, friccion_cinetica, min_tanfac,
                        dv_col_max, slop, eps_reposo, gravedad_y, aceleracion_max, N):
    """Integración CCD para colisiones con esfera (API en español)."""
    return integrar_ccd_esfera_numba(
        posicion, velocidad, fuerza, masa, delta_t_subpaso, v_max,
        cx, cy, cz, radio_expandido,
        radio_particula, restitucion, friccion_cinetica, min_tanfac,
        dv_col_max, slop, eps_reposo, gravedad_y, aceleracion_max, N
    )
