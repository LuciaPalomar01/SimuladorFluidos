# -*- coding: utf-8 -*-
"""vecinas/malla_hash.py

Búsqueda de vecinas mediante Hash Grid (malla uniforme) optimizada y coherente geométricamente.

Objetivos:
- Encontrar vecinas j con ||x_i - x_j|| < r_busqueda.
- Seguir la *misma lógica* que el proyecto antiguo: si hay límite de vecinas (max_vecinas),
  conservar las *más cercanas* (Top-K), no "las primeras que aparecen".
- Mantener máximo rendimiento: Numba + arrays SoA.

Mejoras vs versión anterior:
1) Rango dinámico de celdas:
   - Si r_busqueda != h_celda, no basta con mirar 27 celdas.
   - Se usa rango = ceil(r_busqueda / h_celda) y se recorren (2*rango+1)^3 celdas.
2) Selección Top-K por distancia:
   - Si hay más candidatas que max_vecinas, se reemplaza la más lejana cuando aparece una más cercana.
   - Evita casos tipo "amarillas sí, azules no" por orden de recorrido.
"""

import numpy as np
from numba import njit, prange


# ---------------- Utilidades: enteros con límites ----------------
@njit
def limitar_entero(valor, minimo, maximo):
    if valor < minimo:
        return minimo
    if valor > maximo:
        return maximo
    return valor


# ---------------- Índices de celda ----------------
@njit
def indice_celda(px, py, pz, minimo_caja, dimensiones, h_celda):
    ix = int(np.floor((px - minimo_caja[0]) / h_celda))
    iy = int(np.floor((py - minimo_caja[1]) / h_celda))
    iz = int(np.floor((pz - minimo_caja[2]) / h_celda))

    ix = limitar_entero(ix, 0, dimensiones[0] - 1)
    iy = limitar_entero(iy, 0, dimensiones[1] - 1)
    iz = limitar_entero(iz, 0, dimensiones[2] - 1)

    return ix, iy, iz


@njit
def indice_plano(ix, iy, iz, dimensiones):
    return (iz * dimensiones[1] + iy) * dimensiones[0] + ix


# ---------------- Construcción de la malla hash ----------------
@njit(parallel=True)
def construir_malla(posicion, N, minimo_caja, dimensiones, h_celda, cabeza, siguiente):
    """Construye listas enlazadas por celda (head/next)."""
    for c in prange(cabeza.shape[0]):
        cabeza[c] = -1

    for i in prange(N):
        siguiente[i] = -1

    # Inserción NO paralela por celda (evita race condition)
    for i in range(N):
        ix, iy, iz = indice_celda(posicion[i, 0], posicion[i, 1], posicion[i, 2],
                                  minimo_caja, dimensiones, h_celda)
        c = indice_plano(ix, iy, iz, dimensiones)
        siguiente[i] = cabeza[c]
        cabeza[c] = i


# ---------------- Helpers Top-K ----------------
@njit
def argmax(arr, n):
    imax = 0
    vmax = arr[0]
    for k in range(1, n):
        if arr[k] > vmax:
            vmax = arr[k]
            imax = k
    return imax, vmax


# ---------------- Búsqueda de vecinas ----------------
@njit(parallel=True)
def calcular_vecinas(posicion, N, minimo_caja, dimensiones, h_celda,
                     cabeza, siguiente, r_busqueda, max_vecinas,
                     vecinas, dist2_vecinas, n_vecinas):
    """Calcula vecinas dentro de r_busqueda para cada partícula.

    Salidas:
    - vecinas[i, :] contiene índices j (hasta max_vecinas)
    - dist2_vecinas[i, :] contiene d^2 correspondiente (para Top-K)
    - n_vecinas[i] contiene el número almacenado (<= max_vecinas)
    """
    r2_max = r_busqueda * r_busqueda
    rango = int(np.ceil(r_busqueda / h_celda))

    for i in prange(N):
        contador = 0

        xi = posicion[i, 0]
        yi = posicion[i, 1]
        zi = posicion[i, 2]

        ix, iy, iz = indice_celda(xi, yi, zi, minimo_caja, dimensiones, h_celda)

        for dz in range(-rango, rango + 1):
            cz = iz + dz
            if cz < 0 or cz >= dimensiones[2]:
                continue
            for dy in range(-rango, rango + 1):
                cy = iy + dy
                if cy < 0 or cy >= dimensiones[1]:
                    continue
                for dx in range(-rango, rango + 1):
                    cx = ix + dx
                    if cx < 0 or cx >= dimensiones[0]:
                        continue

                    c = indice_plano(cx, cy, cz, dimensiones)
                    j = cabeza[c]
                    while j != -1:
                        if j != i:
                            rx = xi - posicion[j, 0]
                            ry = yi - posicion[j, 1]
                            rz = zi - posicion[j, 2]
                            d2 = rx*rx + ry*ry + rz*rz

                            if d2 <= r2_max * (1.0 + 1e-6):  # Tolerancia numérica
                                if contador < max_vecinas:
                                    vecinas[i, contador] = j
                                    dist2_vecinas[i, contador] = d2
                                    contador += 1
                                else:
                                    kmax, d2max = argmax(dist2_vecinas[i], max_vecinas)
                                    if d2 < d2max:
                                        vecinas[i, kmax] = j
                                        dist2_vecinas[i, kmax] = d2

                        j = siguiente[j]

        n_vecinas[i] = contador


# ---------------- Parámetros de malla: helper ----------------
def crear_parametros_malla(limites_min, limites_max, h_celda):
    minimo_caja = np.array(limites_min, dtype=np.float32)
    maximo_caja = np.array(limites_max, dtype=np.float32)
    tamano = maximo_caja - minimo_caja

    nx = max(1, int(np.ceil(tamano[0] / h_celda)))
    ny = max(1, int(np.ceil(tamano[1] / h_celda)))
    nz = max(1, int(np.ceil(tamano[2] / h_celda)))

    dimensiones = np.array([nx, ny, nz], dtype=np.int32)
    return minimo_caja, dimensiones
