"""vecinas/fuerza_bruta.py
Búsqueda O(N²) — misma interfaz que calcular_vecinas() del hash-grid.
"""
import numpy as np
from numba import njit, prange

@njit
def _argmax_fb(arr, n):
    # Devuelve el índice del máximo de arr[0:n] y su valor.
    imax = 0; vmax = arr[0]
    for k in range(1, n):
        if arr[k] > vmax: vmax = arr[k]; imax = k
    return imax, vmax

@njit(parallel=True)
def calcular_vecinas_bruta(posicion, N, r_busqueda, max_vecinas,
                            vecinas, dist2_vecinas, n_vecinas):
    """Fuerza bruta O(N²): compara i con todas las j."""
    r2_max = r_busqueda * r_busqueda
    for i in prange(N):
        contador = 0
        xi = posicion[i,0]; yi = posicion[i,1]; zi = posicion[i,2]
        for j in range(N):
            if j == i: continue
            rx = xi-posicion[j,0]; ry = yi-posicion[j,1]; rz = zi-posicion[j,2]
            d2 = rx*rx + ry*ry + rz*rz
            if d2 <= r2_max*(1.0+1e-6):
                if contador < max_vecinas:
                    vecinas[i,contador] = j
                    dist2_vecinas[i,contador] = d2
                    contador += 1
                else:
                    kmax, d2max = _argmax_fb(dist2_vecinas[i], max_vecinas) # índice y valor del máximo actual
                    if d2 < d2max:
                        vecinas[i,kmax] = j; dist2_vecinas[i,kmax] = d2
        n_vecinas[i] = contador
