"""colisiones/ccd_obj.py

Colisiones CCD partícula–malla OBJ, totalmente en Numba.

DISEÑO
------
Los datos geométricos (triángulos, normales, AABBs) se extraen de
_OBJ_COLLISION_DATA una sola vez en Python mediante
`preparar_arrays_obj()` y se pasan como arrays NumPy puros a la
función Numba `_integrar_obj_numba`, que corre en paralelo igual que
el resto de integradores CCD del proyecto.

El pipeline por partícula es idéntico al de caja/esfera/cilindro:
  1. Test AABB por malla       → descarte barato O(num_mallas)
  2. Test distancia-plano      → descarte si |d| > radio
  3. Test baricéntrico         → confirma que la proyección cae en el triángulo
  4. Acumulación de normales   → misma lógica que _integrar_combinado_numba
  5. Push-out                  → saca la partícula del sólido
  6. impulso_colision          → rebote + fricción

USO EN main.py
--------------
# Una vez, tras crear_geometrias():
    from colisiones.ccd_obj import preparar_arrays_obj, integrar_ccd_obj
    arrays_obj = preparar_arrays_obj()   # devuelve None si no hay mallas

# Dentro del bucle de subpasos, justo después de integrar_ccd():
    if arrays_obj is not None:
        integrar_ccd_obj(
            sistema.posicion, sistema.velocidad, N,
            *arrays_obj,
            cfg.RADIO_PARTICULA,
            cfg.RESTITUCION, cfg.FRICCION_CINETICA,
            cfg.MIN_TANFAC, cfg.DV_COL_MAX, cfg.SLOP,
        )
"""

import numpy as np
from numba import njit, prange

from .impulso_colision import impulso_colision


# ─────────────────────────────────────────────────────────────────────────────
# Núcleo Numba
# ─────────────────────────────────────────────────────────────────────────────

@njit(parallel=True)
def _integrar_obj_numba(
        pos, vel, N,
        # geometría aplanada de todas las mallas
        tri_all,      # (T_total, 3, 3)  float32  vértices de cada triángulo
        nrm_all,      # (T_total, 3)     float32  normal unitaria de cada triángulo
        aabb_mins,    # (M, 3)           float32  AABB mín de cada malla
        aabb_maxs,    # (M, 3)           float32  AABB máx de cada malla
        offsets,      # (M+1,)           int32    inicio de cada malla en tri_all
        # física
        radio, restitucion, friccion, min_tanfac, dv_max, slop,
        usar_aabb):
    """Detecta y resuelve colisiones de N partículas contra mallas OBJ."""

    for i in prange(N):
        px = pos[i, 0]
        py = pos[i, 1]
        pz = pos[i, 2]
        vx = vel[i, 0]
        vy = vel[i, 1]
        vz = vel[i, 2]

        nx_total = np.float32(0.0)
        ny_total = np.float32(0.0)
        nz_total = np.float32(0.0)
        hay_contacto = False
        penetracion_max = np.float32(0.0)

        num_mallas = aabb_mins.shape[0]

        for m in range(num_mallas):
            if usar_aabb:
                # ── 1. Test AABB de la malla ──────────────────────────────
                if (px < aabb_mins[m, 0] - radio or px > aabb_maxs[m, 0] + radio or
                        py < aabb_mins[m, 1] - radio or py > aabb_maxs[m, 1] + radio or
                        pz < aabb_mins[m, 2] - radio or pz > aabb_maxs[m, 2] + radio):
                    continue

            t_ini = offsets[m]
            t_fin = offsets[m + 1]

            for t in range(t_ini, t_fin):
                # ── 2. Test distancia al plano ────────────────────────────
                ax = tri_all[t, 0, 0]
                ay = tri_all[t, 0, 1]
                az = tri_all[t, 0, 2]

                nx = nrm_all[t, 0]
                ny = nrm_all[t, 1]
                nz = nrm_all[t, 2]

                d = (px - ax) * nx + (py - ay) * ny + (pz - az) * nz

                if d < -radio or d > radio:
                    continue

                # ── 3. Proyección + test baricéntrico ─────────────────────
                ppx = px - d * nx
                ppy = py - d * ny
                ppz = pz - d * nz

                bx = tri_all[t, 1, 0]
                by = tri_all[t, 1, 1]
                bz = tri_all[t, 1, 2]
                cx = tri_all[t, 2, 0]
                cy = tri_all[t, 2, 1]
                cz = tri_all[t, 2, 2]

                # vectores arista
                ab_x = bx - ax;  ab_y = by - ay;  ab_z = bz - az
                bc_x = cx - bx;  bc_y = cy - by;  bc_z = cz - bz
                ca_x = ax - cx;  ca_y = ay - cy;  ca_z = az - cz

                ap_x = ppx - ax;  ap_y = ppy - ay;  ap_z = ppz - az
                bp_x = ppx - bx;  bp_y = ppy - by;  bp_z = ppz - bz
                cp_x = ppx - cx;  cp_y = ppy - cy;  cp_z = ppz - cz

                # producto cruzado proyectado sobre la normal (signo)
                c0 = ((ab_y*ap_z - ab_z*ap_y)*nx +
                      (ab_z*ap_x - ab_x*ap_z)*ny +
                      (ab_x*ap_y - ab_y*ap_x)*nz)
                c1 = ((bc_y*bp_z - bc_z*bp_y)*nx +
                      (bc_z*bp_x - bc_x*bp_z)*ny +
                      (bc_x*bp_y - bc_y*bp_x)*nz)
                c2 = ((ca_y*cp_z - ca_z*cp_y)*nx +
                      (ca_z*cp_x - ca_x*cp_z)*ny +
                      (ca_x*cp_y - ca_y*cp_x)*nz)

                if c0 < -1e-6 or c1 < -1e-6 or c2 < -1e-6:
                    continue

                # ── 4. Contacto confirmado ────────────────────────────────
                hay_contacto = True
                nx_total += nx
                ny_total += ny
                nz_total += nz

                pen = radio - abs(d)
                if pen > penetracion_max:
                    penetracion_max = pen

        if not hay_contacto:
            continue

        # ── 5. Normalizar normal combinada ────────────────────────────────
        norma = (nx_total*nx_total + ny_total*ny_total + nz_total*nz_total) ** 0.5
        if norma < 1e-12:
            continue
        nx_total /= norma
        ny_total /= norma
        nz_total /= norma

        # ── 6. Push-out ───────────────────────────────────────────────────
        if penetracion_max > 0.0:
            d_out = penetracion_max + slop
            pos[i, 0] += nx_total * d_out
            pos[i, 1] += ny_total * d_out
            pos[i, 2] += nz_total * d_out

        # ── 7. Impulso ────────────────────────────────────────────────────
        vx, vy, vz = impulso_colision(
            vx, vy, vz,
            nx_total, ny_total, nz_total,
            restitucion, friccion, min_tanfac, dv_max,
        )
        vel[i, 0] = vx
        vel[i, 1] = vy
        vel[i, 2] = vz



def preparar_arrays_obj():
    """Extrae los arrays Numba-compatibles de _OBJ_COLLISION_DATA.

    Llama a esta función UNA SOLA VEZ después de crear_geometrias() y
    guarda el resultado.  Devuelve None si no hay ninguna malla registrada.

    Retorna una tupla (tri_all, nrm_all, aabb_mins, aabb_maxs, offsets)
    que se pasa directamente a integrar_ccd_obj con el operador *.
    """
    from .colisiones_OBJ import obtener_datos_colision_obj
    datos = obtener_datos_colision_obj()

    if not datos:
        return None

    triangulos_lista = []
    normales_lista   = []
    aabb_mins_lista  = []
    aabb_maxs_lista  = []
    offset = 0
    offsets_lista = [0]

    for d in datos:
        tri = d['triangles']   # (T, 3, 3) float32
        nrm = d['normals']     # (T, 3)    float32
        if tri.shape[0] == 0:
            offsets_lista.append(offset)
            continue
        triangulos_lista.append(tri)
        normales_lista.append(nrm)
        aabb_mins_lista.append(d['aabb_min'])
        aabb_maxs_lista.append(d['aabb_max'])
        offset += tri.shape[0]
        offsets_lista.append(offset)

    if not triangulos_lista:
        return None

    tri_all   = np.ascontiguousarray(np.concatenate(triangulos_lista, axis=0), dtype=np.float32)
    nrm_all   = np.ascontiguousarray(np.concatenate(normales_lista,   axis=0), dtype=np.float32)
    aabb_mins = np.ascontiguousarray(np.stack(aabb_mins_lista),               dtype=np.float32)
    aabb_maxs = np.ascontiguousarray(np.stack(aabb_maxs_lista),               dtype=np.float32)
    offsets   = np.array(offsets_lista, dtype=np.int32)

    return tri_all, nrm_all, aabb_mins, aabb_maxs, offsets


def integrar_ccd_obj(posicion, velocidad, N,
                     tri_all, nrm_all, aabb_mins, aabb_maxs, offsets,
                     radio_particula,
                     restitucion, friccion_cinetica,
                     min_tanfac, dv_col_max, slop,
                     usar_aabb=True):
    """Aplica colisiones OBJ a las N partículas activas (Numba paralelo)."""
    if N == 0 or tri_all.shape[0] == 0:
        return
    _integrar_obj_numba(
        posicion, velocidad, N,
        tri_all, nrm_all, aabb_mins, aabb_maxs, offsets,
        np.float32(radio_particula),
        np.float32(restitucion),
        np.float32(friccion_cinetica),
        np.float32(min_tanfac),
        np.float32(dv_col_max),
        np.float32(slop),
        bool(usar_aabb),
    )
