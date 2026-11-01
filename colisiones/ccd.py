"""
MÓDULO: Colisiones CCD combinadas (caja + esfera + cilindro + mallas OBJ).

FILOSOFÍA DE DISEÑO:
- La integración física (aceleración → velocidad) ocurre UNA SOLA VEZ por subpaso.
- Cada geometría expone detectar_normal_* que hace push-out y devuelve la normal
  SIN aplicar impulso.
- Las mallas OBJ se pasan como arrays Numba (preparados por ccd_obj.preparar_arrays_obj).
- El orquestador acumula TODAS las normales activas (caja + esfera + cilindro + OBJ)
  en un único acumulador, normaliza y aplica UN SOLO IMPULSO por partícula.
  Esto resuelve correctamente contactos simultáneos entre cualquier combinación
  de geometrías.
"""

import numpy as np
from numba import njit, prange

from .ccd_caja     import integrar_ccd_caja,     detectar_normal_caja
from .ccd_esfera   import integrar_ccd_esfera,   detectar_normal_esfera
from .ccd_cilindro import integrar_ccd_cilindro, detectar_normal_cilindro
from .impulso_colision import impulso_colision


# ============================================================================
# Núcleo Numba: integración + detección combinada + impulso único
# Incluye caja, esfera, cilindro y mallas OBJ en el mismo acumulador.
# ============================================================================
@njit(parallel=True)
def _integrar_combinado_numba(
    pos, vel, fuerzas, masa, dt, vmax, acc_max, usar_aabb,
        # caja
        lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
        # esfera
        sx, sy, sz, radio_expandido,
        # cilindro
        usar_cilindro, bx, by, bz, ox, oy, oz, cyl_r, cyl_h,
        # mallas OBJ (arrays aplanados; shape (0,...) si no hay mallas)
        tri_all,    # (T, 3, 3) float32
        nrm_all,    # (T, 3)    float32
        aabb_mins,  # (M, 3)    float32
        aabb_maxs,  # (M, 3)    float32
        offsets,    # (M+1,)    int32
        # física de colisión
        r, e, mu_k, min_tanfac, dvmax, slop, rest_v_eps, g_y,
        N):
    """Integra física + resuelve contactos múltiples con impulso único.

    Para cada partícula (en paralelo):
    1. Aplica aceleración y actualiza velocidad (una sola vez).
    2. Llama a detectar_normal_* para caja, esfera y cilindro.
    3. Recorre mallas OBJ: AABB → plano → baricéntrico → acumula normal.
    4. Normaliza la normal combinada y aplica UN ÚNICO IMPULSO.
    5. Avanza la posición con la velocidad ya corregida.
    """
    vmax2 = vmax * vmax
    num_mallas = aabb_mins.shape[0]
    hay_obj    = tri_all.shape[0] > 0

    xmin_box = 0.0
    xmax_box = 0.0
    ymin_box = 0.0
    ymax_box = 0.0
    zmin_box = 0.0
    zmax_box = 0.0

    sx_min = 0.0
    sx_max = 0.0
    sy_min = 0.0
    sy_max = 0.0
    sz_min = 0.0
    sz_max = 0.0

    cyl_minx = 0.0
    cyl_maxx = 0.0
    cyl_miny = 0.0
    cyl_maxy = 0.0
    cyl_minz = 0.0
    cyl_maxz = 0.0

    if usar_aabb:
        # Precomputar límites AABB/broad-phase para geometrías simples
        xmin_box = lim_x0 + r
        xmax_box = lim_x1 - r
        ymin_box = lim_y0 + r
        ymax_box = lim_y1 - r
        zmin_box = lim_z0 + r
        zmax_box = lim_z1 - r

        # Esfera: usar radio_exp directamente para AABB
        sx_min = sx - radio_expandido
        sx_max = sx + radio_expandido
        sy_min = sy - radio_expandido
        sy_max = sy + radio_expandido
        sz_min = sz - radio_expandido
        sz_max = sz + radio_expandido

        # Cilindro: AABB ajustado usando los dos extremos del eje + radio lateral
        if usar_cilindro:
            ex = bx + ox * cyl_h
            ey = by + oy * cyl_h
            ez = bz + oz * cyl_h

            # componente mínima/máxima entre base y extremo del eje
            cyl_minx = bx if bx < ex else ex
            cyl_maxx = ex if ex > bx else bx
            cyl_miny = by if by < ey else ey
            cyl_maxy = ey if ey > by else by
            cyl_minz = bz if bz < ez else ez
            cyl_maxz = ez if ez > bz else bz

            # expandir por el radio lateral del cilindro y por el radio de partícula
            pad = cyl_r + r
            cyl_minx -= pad; cyl_maxx += pad
            cyl_miny -= pad; cyl_maxy += pad
            cyl_minz -= pad; cyl_maxz += pad

    for i in prange(N):

        # ── 1. Integración física (única) ────────────────────────────────
        invm = 1.0 / masa[i] if masa[i] > 0.0 else 0.0
        ax = fuerzas[i, 0] * invm
        ay = fuerzas[i, 1] * invm
        az = fuerzas[i, 2] * invm

        a2 = ax*ax + ay*ay + az*az
        if a2 > acc_max*acc_max and a2 > 0.0:
            sc = acc_max / np.sqrt(a2)
            ax *= sc; ay *= sc; az *= sc

        vx = vel[i, 0] + ax * dt
        vy = vel[i, 1] + ay * dt
        vz = vel[i, 2] + az * dt

        s2 = vx*vx + vy*vy + vz*vz
        if s2 > vmax2:
            sc = vmax / np.sqrt(s2)
            vx *= sc; vy *= sc; vz *= sc

        x = pos[i, 0]
        y = pos[i, 1]
        z = pos[i, 2]

        # ── 2. Acumulador de normales ────────────────────────────────────
        nx_total    = 0.0
        ny_total    = 0.0
        nz_total    = 0.0
        hay_contacto = False

        # ── 2a. Caja ────────────────────────────────────────────────────
        nx = 0.0; ny = 0.0; nz = 0.0
        # si AABB está activo, solo llamar al detector cuando haya posibilidad real
        if (not usar_aabb) or (x < xmin_box) or (x > xmax_box) or (y < ymin_box) or (y > ymax_box) or (z < zmin_box) or (z > zmax_box):
            x, y, z, nx, ny, nz = detectar_normal_caja(
                x, y, z, vx, vy, vz,
                lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
                r, slop)
            if nx != 0.0 or ny != 0.0 or nz != 0.0:
                nx_total += nx; ny_total += ny; nz_total += nz
                hay_contacto = True

        # ── 2b. Esfera ──────────────────────────────────────────────────
        nx = 0.0; ny = 0.0; nz = 0.0
        if (not usar_aabb) or not (x < sx_min or x > sx_max or y < sy_min or y > sy_max or z < sz_min or z > sz_max):
            x, y, z, nx, ny, nz = detectar_normal_esfera(
                x, y, z, vx, vy, vz,
                sx, sy, sz, radio_expandido, slop)
            if nx != 0.0 or ny != 0.0 or nz != 0.0:
                nx_total += nx; ny_total += ny; nz_total += nz
                hay_contacto = True

        # ── 2c. Cilindro ───────────────────────────────────────────────
        if usar_cilindro and cyl_r > 0.0 and cyl_h > 0.0:
            nx = 0.0; ny = 0.0; nz = 0.0
            if (not usar_aabb) or not (x < cyl_minx or x > cyl_maxx or y < cyl_miny or y > cyl_maxy or z < cyl_minz or z > cyl_maxz):
                x, y, z, nx, ny, nz = detectar_normal_cilindro(
                    x, y, z, vx, vy, vz,
                    bx, by, bz, ox, oy, oz,
                    cyl_r, cyl_h, r, slop)
                if nx != 0.0 or ny != 0.0 or nz != 0.0:
                    nx_total += nx; ny_total += ny; nz_total += nz
                    hay_contacto = True

        # ── 2d. Mallas OBJ ───────────────────────────────────────────────
        if hay_obj:
            for m in range(num_mallas):
                if usar_aabb:
                    # test AABB de la malla
                    if (x < aabb_mins[m, 0] - r or x > aabb_maxs[m, 0] + r or
                            y < aabb_mins[m, 1] - r or y > aabb_maxs[m, 1] + r or
                            z < aabb_mins[m, 2] - r or z > aabb_maxs[m, 2] + r):
                        continue

                t_ini = offsets[m]
                t_fin = offsets[m + 1]

                for t in range(t_ini, t_fin):
                    # normal CORREGIDA (orientada hacia fuera) y vértice A
                    ax_t = tri_all[t, 0, 0]
                    ay_t = tri_all[t, 0, 1]
                    az_t = tri_all[t, 0, 2]
                    tnx  = nrm_all[t, 0]
                    tny  = nrm_all[t, 1]
                    tnz  = nrm_all[t, 2]

                    # distancia al plano usando la normal corregida
                    d = (x - ax_t)*tnx + (y - ay_t)*tny + (z - az_t)*tnz
                    if d < -r or d > r:
                        continue

                    # proyección sobre el plano
                    ppx = x - d * tnx
                    ppy = y - d * tny
                    ppz = z - d * tnz

                    bx_t = tri_all[t, 1, 0]; by_t = tri_all[t, 1, 1]; bz_t = tri_all[t, 1, 2]
                    cx_t = tri_all[t, 2, 0]; cy_t = tri_all[t, 2, 1]; cz_t = tri_all[t, 2, 2]

                    ab_x = bx_t - ax_t; ab_y = by_t - ay_t; ab_z = bz_t - az_t
                    bc_x = cx_t - bx_t; bc_y = cy_t - by_t; bc_z = cz_t - bz_t
                    ca_x = ax_t - cx_t; ca_y = ay_t - cy_t; ca_z = az_t - cz_t

                    ap_x = ppx - ax_t; ap_y = ppy - ay_t; ap_z = ppz - az_t
                    bp_x = ppx - bx_t; bp_y = ppy - by_t; bp_z = ppz - bz_t
                    cp_x = ppx - cx_t; cp_y = ppy - cy_t; cp_z = ppz - cz_t

                    # Test baricéntrico con la normal RAW (AB×AC) calculada inline.
                    # CRÍTICO: el test depende del signo de la normal usada.
                    # nrm_all puede haber sido INVERTIDA por orientar_normales_hacia_fuera.
                    # Si se usa la normal invertida, c0/c1/c2 cambian de signo y el test
                    # siempre falla → cara invisible para colisiones.
                    # Solución: calcular AB×AC inline (winding original del OBJ) y
                    # usarlo SOLO para el test baricéntrico.
                    # nrm_all se sigue usando para distancia al plano, push-out e impulso.
                    raw_nx = ab_y*(cz_t - az_t) - ab_z*(cy_t - ay_t)
                    raw_ny = ab_z*(cx_t - ax_t) - ab_x*(cz_t - az_t)
                    raw_nz = ab_x*(cy_t - ay_t) - ab_y*(cx_t - ax_t)

                    c0 = ((ab_y*ap_z - ab_z*ap_y)*raw_nx +
                          (ab_z*ap_x - ab_x*ap_z)*raw_ny +
                          (ab_x*ap_y - ab_y*ap_x)*raw_nz)
                    c1 = ((bc_y*bp_z - bc_z*bp_y)*raw_nx +
                          (bc_z*bp_x - bc_x*bp_z)*raw_ny +
                          (bc_x*bp_y - bc_y*bp_x)*raw_nz)
                    c2 = ((ca_y*cp_z - ca_z*cp_y)*raw_nx +
                          (ca_z*cp_x - ca_x*cp_z)*raw_ny +
                          (ca_x*cp_y - ca_y*cp_x)*raw_nz)

                    if c0 < -1e-6 or c1 < -1e-6 or c2 < -1e-6:
                        continue

                    # Contacto confirmado.
                    # sign_d: +1 si la partícula está en el lado exterior (d>0)
                    #         -1 si ha penetrado (d<0) → empujar en -nrm para sacarla
                    sign_d = 1.0 if d >= 0.0 else -1.0

                    nx_total += tnx * sign_d
                    ny_total += tny * sign_d
                    nz_total += tnz * sign_d
                    hay_contacto = True

                    pen = r - abs(d)
                    if pen > 0.0:
                        x += tnx * sign_d * (pen + slop)
                        y += tny * sign_d * (pen + slop)
                        z += tnz * sign_d * (pen + slop)

        # ── 3. Impulso único con normal combinada ────────────────────────
        if hay_contacto:
            norm = np.sqrt(nx_total*nx_total + ny_total*ny_total + nz_total*nz_total)
            if norm > 1e-12:
                nx_total /= norm
                ny_total /= norm
                nz_total /= norm

            vx, vy, vz = impulso_colision(
                vx, vy, vz,
                nx_total, ny_total, nz_total,
                e, mu_k, min_tanfac, dvmax)

            # resting contact en suelo de caja o tapa superior de cilindro
            if ny_total > 0.5 and -rest_v_eps < vy < rest_v_eps and g_y < 0.0:
                vy = 0.0
                vx *= max(0.0, 1.0 - 0.5*mu_k)
                vz *= max(0.0, 1.0 - 0.5*mu_k)

        # ── 4. Avanzar posición ──────────────────────────────────────────
        x += vx * dt
        y += vy * dt
        z += vz * dt

        pos[i, 0] = x;  pos[i, 1] = y;  pos[i, 2] = z
        vel[i, 0] = vx; vel[i, 1] = vy; vel[i, 2] = vz



def integrar_ccd(posicion, velocidad, fuerza, masa, delta_t_subpaso, v_max,
                 lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
                 cyl_cx, cyl_cy0, cyl_cz,
                 cyl_ox, cyl_oy, cyl_oz,
                 cyl_radio, cyl_altura, usar_cilindro,
                 sx, sy, sz, radio_expandido,
                 radio_particula, restitucion, friccion_cinetica, min_tanfac,
                 dv_col_max, slop, eps_reposo, gravedad_y, aceleracion_max, N,
                 usar_aabb=True,
                 # arrays OBJ (opcionales; pasar None si no hay mallas)
                 tri_all=None, nrm_all=None,
                 aabb_mins=None, aabb_maxs=None, offsets=None):
    """Orquestador de colisiones CCD con impulso único combinado.

    Resuelve correctamente contactos simultáneos entre cualquier combinación
    de geometrías: caja, esfera, cilindro y mallas OBJ.  Todas las normales
    activas se acumulan y se aplica un solo impulso por partícula.

    Los parámetros OBJ (tri_all … offsets) se obtienen con
    ccd_obj.preparar_arrays_obj() y se pasan aquí.  Si son None se usan
    arrays vacíos y el código OBJ dentro de Numba se salta sin coste.
    """
    # Normalizar eje del cilindro en Python
    eje = np.array([cyl_ox, cyl_oy, cyl_oz], dtype=np.float64)
    norma = np.linalg.norm(eje)
    eje = eje / norma if norma > 1e-12 else np.array([0.0, 1.0, 0.0])
    ox, oy, oz = eje[0], eje[1], eje[2]

    # Arrays OBJ vacíos si no se pasan (Numba necesita tipos concretos)
    if tri_all is None or tri_all.shape[0] == 0:
        tri_all   = np.zeros((0, 3, 3), dtype=np.float32)
        nrm_all   = np.zeros((0, 3),    dtype=np.float32)
        aabb_mins = np.zeros((0, 3),    dtype=np.float32)
        aabb_maxs = np.zeros((0, 3),    dtype=np.float32)
        offsets   = np.zeros(1,         dtype=np.int32)

    _integrar_combinado_numba(
        posicion, velocidad, fuerza, masa,
        delta_t_subpaso, v_max, aceleracion_max, bool(usar_aabb),
        lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
        sx, sy, sz, radio_expandido,
        bool(usar_cilindro), cyl_cx, cyl_cy0, cyl_cz,
        ox, oy, oz, cyl_radio, cyl_altura,
        tri_all, nrm_all, aabb_mins, aabb_maxs, offsets,
        radio_particula, restitucion, friccion_cinetica, min_tanfac,
        dv_col_max, slop, eps_reposo, gravedad_y,
        N,
    )
