"""Deteccion y preprocesado de colisiones contra mallas OBJ.

Este modulo solo prepara datos geometricos y hace estudio
de contactos particula-triangulo para depuracion o integracion posterior.
"""

import math
import os
from vpython import arrow, vector, color

import numpy as np

_OBJ_COLLISION_DATA = []


def _angulo_a_radianes(angulo):
    # Si parece estar en grados, convertir automaticamente.
    if abs(angulo) > (2.0 * math.pi + 1e-9):
        return math.radians(angulo)
    return angulo


def _normalizar_eje_np(eje):
    eje = np.array(eje, dtype=np.float64)
    n = np.linalg.norm(eje)
    if n > 1e-12:
        return eje / n
    return np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _rotar_punto_eje_angulo(p, eje, angulo):
    # Formula de Rodrigues. Para girar la malla al completo, no solo los vertices, se debe aplicar esta rotacion a cada vertice individualmente.
    if abs(angulo) <= 1e-15:
        return p
    c = math.cos(angulo)
    s = math.sin(angulo)
    return p * c + np.cross(eje, p) * s + eje * np.dot(eje, p) * (1.0 - c)


def limpiar_datos_colision_obj():
    _OBJ_COLLISION_DATA.clear()


def registrar_malla_obj(path, malla, pos=(0, 0, 0), axis=(0, 1, 0), angle=0.0):
    """Registra una malla OBJ transformada para deteccion de colisiones."""
    obj_offset = np.array(pos, dtype=np.float64)
    obj_axis = _normalizar_eje_np(axis)
    obj_angle = _angulo_a_radianes(float(angle))

    triangles = []
    normals = []

    for tri in malla.triangulos:
        va, vb, vc = tri.obtener_vertices(malla.vertices)
        pts = []
        for vert in (va, vb, vc):
            p = np.array([vert.x, vert.y, vert.z], dtype=np.float64)
            p = _rotar_punto_eje_angulo(p, obj_axis, obj_angle)
            p = p + obj_offset
            pts.append((float(p[0]), float(p[1]), float(p[2])))

        triangles.append(pts)

        a = np.array(pts[0], dtype=np.float64)
        b = np.array(pts[1], dtype=np.float64)
        c = np.array(pts[2], dtype=np.float64)
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn > 1e-12:
            n = n / nn
        else:
            n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        normals.append((float(n[0]), float(n[1]), float(n[2])))

    tri_arr = np.array(triangles, dtype=np.float32) if triangles else np.zeros((0, 3, 3), dtype=np.float32)
    nrm_arr = np.array(normals, dtype=np.float32) if normals else np.zeros((0, 3), dtype=np.float32)

    if tri_arr.shape[0] > 0:
        flat = tri_arr.reshape(-1, 3)
        aabb_min = flat.min(axis=0)
        aabb_max = flat.max(axis=0)
    else:
        aabb_min = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        aabb_max = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    datos_col = {
        'path': path,
        'triangles': tri_arr,
        'normals': nrm_arr,
        'aabb_min': aabb_min,
        'aabb_max': aabb_max,
    }
    _OBJ_COLLISION_DATA.append(datos_col)

    return {
        'angle_rad': obj_angle,
        'axis_unit': tuple(float(v) for v in obj_axis),
        'offset': tuple(float(v) for v in obj_offset),
        'triangle_count': int(tri_arr.shape[0]),
        'aabb_min': aabb_min,
        'aabb_max': aabb_max,
    }


def obtener_datos_colision_obj():
    """Devuelve los datos de colision OBJ preparados."""
    return _OBJ_COLLISION_DATA


def comprobar_orientacion_normales(idx_obj=0, tolerance=0.0, draw=True, fix=True,
                                   scene_centre=(0.0, 0.0, 0.0)):
    """Comprueba y (opcionalmente) corrige la orientación de las normales.

    Funciona para mallas CERRADAS y mallas ABIERTAS/PLANAS:

    Mallas cerradas (convexas)
    --------------------------
    Método del centroide: para cada cara se comprueba que el vector
    (centro_cara − centroide_malla) tenga producto escalar positivo con la
    normal. Si no, se invierte la normal.  Robusto ante cualquier rotación
    porque opera sobre vértices ya transformados al espacio mundo.

    Mallas abiertas / planas
    ------------------------
    El centroide cae sobre el mismo plano que todas las caras, haciendo que
    todos los dots sean ≈ 0 → el método anterior es un no-op.  En este caso
    se aplica un algoritmo de dos pasos:

      1. Consistencia: se toma la normal del primer triángulo como referencia
         y se invierten todas las que apuntan en sentido contrario. Así todas
         quedan coherentes entre sí.
      2. Orientación: se comprueba si el lado hacia el que apuntan mira hacia
         ``scene_centre`` (por defecto el origen, centro de la caja). Si no,
         se invierten todas. Esto asegura que las normales apunten hacia el
         interior de la escena, lo que es lo correcto para colisiones SPH.

    Parámetros
    ----------
    idx_obj      : índice del objeto en _OBJ_COLLISION_DATA.
    tolerance    : margen para considerar una normal "casi plana" (dot ≥ -tol).
    draw         : si True, dibuja flechas VPython (verde=OK, rojo=invertida).
    fix          : si True, modifica las normales en _OBJ_COLLISION_DATA.
    scene_centre : punto de referencia para mallas abiertas. Usar el centro
                   de la caja de la simulación para mejores resultados.

    Retorna lista de tuplas (tri_index, correcta, dot).
    """
    if idx_obj < 0 or idx_obj >= len(_OBJ_COLLISION_DATA):
        raise IndexError("obj_index fuera de rango")
    data  = _OBJ_COLLISION_DATA[idx_obj]
    tris  = data['triangles']          # (T, 3, 3) float32
    norms = data['normals']            # (T, 3)    float32
    if tris.shape[0] == 0:
        return []

    vert_flat  = tris.reshape(-1, 3)
    centroide  = vert_flat.mean(axis=0)

    # ── Detectar si la malla es plana / abierta ──────────────────────────
    # La malla es "plana" si todos los dots (face_cent - centroide) · normal
    # son casi cero.  Usamos el máximo absoluto como indicador.
    max_dot_abs = 0.0
    for t_idx in range(tris.shape[0]):
        face_cent = tris[t_idx].mean(axis=0)
        vec = face_cent - centroide
        d = abs(float(np.dot(vec, norms[t_idx])))
        if d > max_dot_abs:
            max_dot_abs = d

    # Umbral: si el mayor dot es menor que 1 % del tamaño de la malla,
    # la consideramos plana.
    malla_size = float(np.linalg.norm(vert_flat.max(axis=0) - vert_flat.min(axis=0)))
    es_plana   = max_dot_abs < 0.01 * max(malla_size, 1e-6)

    if fix and es_plana:
        # ── Corrección para mallas planas ─────────────────────────────────
        # Paso 1: consistencia interna (referencia = normal del tri 0)
        ref = norms[0].copy().astype(np.float64)
        ref_norm = np.linalg.norm(ref)
        if ref_norm > 1e-12:
            ref /= ref_norm
            for t_idx in range(1, tris.shape[0]):
                if float(np.dot(norms[t_idx], ref)) < 0:
                    norms[t_idx] = -norms[t_idx]

        # Paso 2: orientar hacia scene_centre
        sc = np.array(scene_centre, dtype=np.float64)
        toward = sc - centroide.astype(np.float64)
        toward_norm = np.linalg.norm(toward)
        if toward_norm > 1e-12:
            toward /= toward_norm
            if float(np.dot(norms[0].astype(np.float64), toward)) < 0:
                for t_idx in range(tris.shape[0]):
                    norms[t_idx] = -norms[t_idx]

        data['normals'] = norms

    # ── Construir resultados y dibujar ───────────────────────────────────
    resultados = []
    for t_idx in range(tris.shape[0]):
        a, b, c = tris[t_idx]
        face_cent = (a + b + c) / 3.0
        vec = face_cent - centroide
        dot = float(np.dot(vec, norms[t_idx]))

        if es_plana:
            # Para mallas planas dot siempre ≈ 0; marcamos como correcta
            # si ya se ha aplicado la corrección de scene_centre.
            correcta = True
        else:
            correcta = dot >= -tolerance

        resultados.append((t_idx, correcta, dot))

        # Corrección para mallas cerradas (método clásico)
        if fix and not es_plana and not correcta:
            norms[t_idx] = -norms[t_idx]
            data['normals'][t_idx] = norms[t_idx]

        if draw:
            try:
                start  = vector(face_cent[0], face_cent[1], face_cent[2])
                n      = norms[t_idx]
                dirvec = vector(float(n[0]), float(n[1]), float(n[2]))
                length = float(np.linalg.norm(b - a)) * 0.5
                arrow(pos=start, axis=dirvec * length,
                      color=color.red if (not correcta and not es_plana) else color.green)
            except ImportError:
                pass

    return resultados


def orientar_normales_hacia_fuera(idx_obj=0, tolerance=0.0, scene_centre=(0.0, 0.0, 0.0)):
    """Invierte las normales incorrectas para que apunten hacia fuera.

    Maneja mallas cerradas (método centroide) y mallas abiertas/planas
    (consistencia interna + orientación hacia scene_centre).

    Parámetros
    ----------
    idx_obj      : índice del objeto en _OBJ_COLLISION_DATA.
    tolerance    : margen de tolerancia para el test de orientación.
    scene_centre : centro de referencia para mallas planas; usar el centro
                   de la caja de simulación, p.ej. cfg.CAJA_CENTRO.
    """
    return comprobar_orientacion_normales(
        idx_obj, tolerance, draw=False, fix=True, scene_centre=scene_centre
    )


def estudiar_colision_obj_particula(px, py, pz, radio_particula):
    """Analiza contactos aproximados particula-triangulo en OBJ cargados."""
    p = np.array([px, py, pz], dtype=np.float32)
    # Lista de contactos con información de distancia al plano, normal, etc.
    contactos = []

    for obj_idx, data in enumerate(_OBJ_COLLISION_DATA):
        tri = data['triangles']
        nrm = data['normals']
        if tri.shape[0] == 0:
            continue
        # Primero, una prueba rápida contra el AABB expandido de la malla para descartar rápidamente partículas lejanas.
        aabb_min = data['aabb_min'] - radio_particula
        aabb_max = data['aabb_max'] + radio_particula
        if np.any(p < aabb_min) or np.any(p > aabb_max):
            continue

        # Luego, para cada triángulo, calcular la distancia al plano del triángulo y 
        # verificar si la proyección del punto sobre el plano cae dentro del triángulo 
        # usando coordenadas baricéntricas.
        for t_idx in range(tri.shape[0]):
            a = tri[t_idx, 0]
            b = tri[t_idx, 1]
            c = tri[t_idx, 2]
            n = nrm[t_idx]

            d = float(np.dot(p - a, n))
            if abs(d) > radio_particula:
                continue
        
            # Proyección del punto sobre el plano del triángulo
            pproj = p - d * n

            ab = b - a
            bc = c - b
            ca = a - c
            ap = pproj - a
            bp = pproj - b
            cp = pproj - c
            c0 = np.dot(np.cross(ab, ap), n)
            c1 = np.dot(np.cross(bc, bp), n)
            c2 = np.dot(np.cross(ca, cp), n)
            # Si los tres productos cruzados tienen el mismo signo (o son cero dentro de la tolerancia), 
            # el punto proyectado está dentro del triángulo.
            if c0 >= -1e-6 and c1 >= -1e-6 and c2 >= -1e-6:
                contactos.append({
                    'obj_index': obj_idx,
                    'tri_index': t_idx,
                    'distancia_plano': d,
                    'normal': (float(n[0]), float(n[1]), float(n[2])),
                })

    return contactos

