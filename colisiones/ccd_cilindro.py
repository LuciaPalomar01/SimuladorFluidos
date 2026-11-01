"""
colisiones/ccd_cilindro.py

CCD contra cilindro finito orientado arbitrariamente.
- Detecta impacto contra lateral y tapas.
- Respuesta por impulso con fricción.
- Soporta cilindro definido por:
    * centro de base inferior (bx, by, bz)
    * eje unitario (ox, oy, oz)
    * radio y altura
"""

import numpy as np
from numba import njit, prange

INF = 1e30
EPS = 1e-12

# usar la implementación centralizada de impulso de colisión
from .impulso_colision import impulso_colision


@njit
def _componentes_relativas(x, y, z, vx, vy, vz, bx, by, bz, ox, oy, oz):
    wx = x - bx
    wy = y - by
    wz = z - bz

    s = wx*ox + wy*oy + wz*oz
    v_s = vx*ox + vy*oy + vz*oz

    rx = wx - s*ox
    ry = wy - s*oy
    rz = wz - s*oz

    vrx = vx - v_s*ox
    vry = vy - v_s*oy
    vrz = vz - v_s*oz

    return s, v_s, rx, ry, rz, vrx, vry, vrz


@njit
def toi_cilindro(x, y, z, vx, vy, vz,
                 bx, by, bz,
                 ox, oy, oz,
                 r_cilindro, h_cilindro, r_part):
    tiempo = INF
    nx = 0.0
    ny = 0.0
    nz = 0.0

    R = r_cilindro + r_part
    R2 = R * R
    smin = r_part
    smax = h_cilindro - r_part

    if smax <= smin:
        return INF, 0.0, 0.0, 0.0

    s, v_s, rx, ry, rz, vrx, vry, vrz = _componentes_relativas(
        x, y, z, vx, vy, vz, bx, by, bz, ox, oy, oz
    )

    if abs(v_s) > EPS:
        t = (smin - s) / v_s
        if 0.0 <= t < tiempo:
            rix = rx + vrx * t
            riy = ry + vry * t
            riz = rz + vrz * t
            if rix*rix + riy*riy + riz*riz <= R2:
                tiempo = t
                nx, ny, nz = -ox, -oy, -oz

        t = (smax - s) / v_s
        if 0.0 <= t < tiempo:
            rix = rx + vrx * t
            riy = ry + vry * t
            riz = rz + vrz * t
            if rix*rix + riy*riy + riz*riz <= R2:
                tiempo = t
                nx, ny, nz = ox, oy, oz

    A = vrx*vrx + vry*vry + vrz*vrz
    if A > 1e-18:
        B = 2.0 * (rx*vrx + ry*vry + rz*vrz)
        C = rx*rx + ry*ry + rz*rz - R2

        if C > 0.0:
            disc = B*B - 4.0*A*C
            if disc >= 0.0:
                sqrt_disc = np.sqrt(disc)
                inv2A = 0.5 / A

                t0 = (-B - sqrt_disc) * inv2A
                t1 = (-B + sqrt_disc) * inv2A
                if t0 > t1:
                    tmp = t0
                    t0 = t1
                    t1 = tmp

                if t0 >= 0.0:
                    s_hit = s + v_s * t0
                    if smin <= s_hit <= smax and t0 < tiempo:
                        nx = rx + vrx * t0
                        ny = ry + vry * t0
                        nz = rz + vrz * t0
                        norm = np.sqrt(nx*nx + ny*ny + nz*nz)
                        if norm > EPS:
                            tiempo = t0
                            nx /= norm
                            ny /= norm
                            nz /= norm

                elif t1 >= 0.0:
                    s_hit = s + v_s * t1
                    if smin <= s_hit <= smax and t1 < tiempo:
                        nx = rx + vrx * t1
                        ny = ry + vry * t1
                        nz = rz + vrz * t1
                        norm = np.sqrt(nx*nx + ny*ny + nz*nz)
                        if norm > EPS:
                            tiempo = t1
                            nx /= norm
                            ny /= norm
                            nz /= norm

    return tiempo, nx, ny, nz


@njit
def pushout_cilindro(x, y, z, vx, vy, vz,
                     bx, by, bz,
                     ox, oy, oz,
                     r_cilindro, h_cilindro, r, slop):
    R = r_cilindro + r
    smin = r
    smax = h_cilindro - r

    if smax <= smin:
        return x, y, z, vx, vy, vz

    s, v_s, rx, ry, rz, _, _, _ = _componentes_relativas(
        x, y, z, vx, vy, vz, bx, by, bz, ox, oy, oz
    )
    radial2 = rx*rx + ry*ry + rz*rz

    if (radial2 < R*R) and (smin < s < smax):
        radial = np.sqrt(radial2) + EPS

        pen_lat = R - radial
        pen_bot = s - smin
        pen_top = smax - s

        if pen_lat <= pen_bot and pen_lat <= pen_top:
            nx = rx / radial
            ny = ry / radial
            nz = rz / radial

            x = bx + ox*s + nx*(R + slop)
            y = by + oy*s + ny*(R + slop)
            z = bz + oz*s + nz*(R + slop)

            vn = vx*nx + vy*ny + vz*nz
            if vn < 0.0:
                vx -= vn * nx
                vy -= vn * ny
                vz -= vn * nz

        elif pen_bot <= pen_top:
            ds = (smin - slop) - s
            x += ox * ds
            y += oy * ds
            z += oz * ds

            if v_s < 0.0:
                vx -= v_s * ox
                vy -= v_s * oy
                vz -= v_s * oz

        else:
            ds = (smax + slop) - s
            x += ox * ds
            y += oy * ds
            z += oz * ds

            if v_s > 0.0:
                vx -= v_s * ox
                vy -= v_s * oy
                vz -= v_s * oz

    return x, y, z, vx, vy, vz


@njit
def avanzar_ccd_particula_cilindro(x, y, z, vx, vy, vz,
                                   bx, by, bz,
                                   ox, oy, oz,
                                   r_cilindro, h_cilindro,
                                   r, e, mu_k, min_tanfac, dvmax,
                                   delta_t_subpaso, slop, rest_v_eps):
    tiempo_restante = delta_t_subpaso
    iteraciones = 0

    while tiempo_restante > 1e-8 and iteraciones < 5:
        iteraciones += 1

        x, y, z, vx, vy, vz = pushout_cilindro(
            x, y, z, vx, vy, vz,
            bx, by, bz,
            ox, oy, oz,
            r_cilindro, h_cilindro, r, slop
        )

        t, nx, ny, nz = toi_cilindro(
            x, y, z, vx, vy, vz,
            bx, by, bz,
            ox, oy, oz,
            r_cilindro, h_cilindro, r
        )

        if t == INF or t > tiempo_restante:
            x += vx * tiempo_restante
            y += vy * tiempo_restante
            z += vz * tiempo_restante
            break

        x += vx * t
        y += vy * t
        z += vz * t
        tiempo_restante -= t

        x += nx * slop
        y += ny * slop
        z += nz * slop

        vx, vy, vz = impulso_colision(
            vx, vy, vz, nx, ny, nz,
            e, mu_k, min_tanfac, dvmax
        )

        ndotaxis = nx*ox + ny*oy + nz*oz
        if ndotaxis > 0.9:
            v_s = vx*ox + vy*oy + vz*oz
            if -rest_v_eps < v_s < rest_v_eps:
                vx -= v_s * ox
                vy -= v_s * oy
                vz -= v_s * oz

    return x, y, z, vx, vy, vz


# ============================================================================
# NUEVA FUNCIÓN: detectar_normal_cilindro
# Detecta penetración y devuelve normal de contacto SIN aplicar impulso.
# Usada por el orquestador combinado en ccd.py para resolver contactos múltiples.
# ============================================================================
@njit
def detectar_normal_cilindro(x, y, z, vx, vy, vz,
                              bx, by, bz, ox, oy, oz,
                              r_cilindro, h_cilindro, r, slop):
    """Detecta contacto con el cilindro, aplica push-out y devuelve la normal.

    Si la partícula penetra el cilindro:
    - Determina la cara más cercana (lateral, tapa inferior o tapa superior).
    - Aplica push-out mínimo para sacarla.
    - Devuelve la normal de esa cara.
    - Si la partícula ya se aleja (vn >= 0) devuelve normal (0,0,0).

    Si no hay penetración devuelve normal (0, 0, 0).
    NO aplica ningún impulso: eso lo hace el orquestador en ccd.py.
    """
    R = r_cilindro + r
    smin = r
    smax = h_cilindro - r

    if smax <= smin:
        return x, y, z, 0.0, 0.0, 0.0

    s, v_s, rx, ry, rz, _, _, _ = _componentes_relativas(
        x, y, z, vx, vy, vz, bx, by, bz, ox, oy, oz
    )
    radial2 = rx*rx + ry*ry + rz*rz

    if radial2 < R*R and smin < s < smax:
        radial = np.sqrt(radial2) + EPS
        pen_lat = R - radial
        pen_bot = s - smin
        pen_top = smax - s

        if pen_lat <= pen_bot and pen_lat <= pen_top:
            # penetración lateral
            nx = rx / radial
            ny = ry / radial
            nz = rz / radial
            x = bx + ox*s + nx*(R + slop)
            y = by + oy*s + ny*(R + slop)
            z = bz + oz*s + nz*(R + slop)

        elif pen_bot <= pen_top:
            # penetración por tapa inferior
            nx, ny, nz = -ox, -oy, -oz
            ds = (smin - slop) - s
            x += ox*ds
            y += oy*ds
            z += oz*ds

        else:
            # penetración por tapa superior
            nx, ny, nz = ox, oy, oz
            ds = (smax + slop) - s
            x += ox*ds
            y += oy*ds
            z += oz*ds

        # solo hay contacto activo si la partícula se mueve hacia dentro
        vn = vx*nx + vy*ny + vz*nz
        if vn >= 0.0:
            return x, y, z, 0.0, 0.0, 0.0

        return x, y, z, nx, ny, nz

    return x, y, z, 0.0, 0.0, 0.0


@njit(parallel=True)
def integrar_ccd_cilindro_numba(pos, vel, fuerzas, masa, delta_t_subpaso, vmax,
                                bx, by, bz,
                                ox, oy, oz,
                                r_cilindro, h_cilindro,
                                r, e, mu_k, min_tanfac, dvmax,
                                slop, rest_v_eps, acc_max, N):
    vmax2 = vmax * vmax

    for i in prange(N):
        invm = 1.0 / masa[i] if masa[i] > 0.0 else 0.0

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

        x = pos[i, 0]
        y = pos[i, 1]
        z = pos[i, 2]

        x, y, z, vx, vy, vz = avanzar_ccd_particula_cilindro(
            x, y, z, vx, vy, vz,
            bx, by, bz,
            ox, oy, oz,
            r_cilindro, h_cilindro,
            r, e, mu_k, min_tanfac, dvmax,
            delta_t_subpaso, slop, rest_v_eps
        )

        pos[i, 0] = x
        pos[i, 1] = y
        pos[i, 2] = z
        vel[i, 0] = vx
        vel[i, 1] = vy
        vel[i, 2] = vz


def integrar_ccd_cilindro(posicion, velocidad, fuerza, masa, delta_t_subpaso, v_max,
                          bx, by, bz,
                          ox, oy, oz,
                          radio_cilindro, altura_cilindro,
                          radio_particula, restitucion, friccion_cinetica, min_tanfac,
                          dv_col_max, slop, eps_reposo, gravedad_y, aceleracion_max, N):
    eje = np.array([ox, oy, oz], dtype=np.float64)
    norma = np.linalg.norm(eje)
    if norma < 1e-12:
        raise ValueError("El eje del cilindro no puede ser nulo.")
    eje /= norma
    ox, oy, oz = eje[0], eje[1], eje[2]

    return integrar_ccd_cilindro_numba(
        posicion, velocidad, fuerza, masa, delta_t_subpaso, v_max,
        bx, by, bz,
        ox, oy, oz,
        radio_cilindro, altura_cilindro,
        radio_particula, restitucion, friccion_cinetica, min_tanfac,
        dv_col_max, slop, eps_reposo, aceleracion_max, N
    )
