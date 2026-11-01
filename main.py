"""main.py

Ejemplo ejecutable de la simulación SPH con:
- emisión por capas
- vecinas por hash-grid
- densidad + presión (Tait) + fuerzas (presión/viscosidad/gravedad)
- XSPH
- integración + colisiones CCD contra caja y esfera
- visualización con VPython

Importante:
- Los cálculos intensivos están en Numba (módulos sph/vecinas/colisiones).
- Este archivo hace el render.
"""

from vpython import *                   # VPython: visualización 3D interactiva.
import time
import numpy as np                      # NumPy: arrays para datos.
import math                             # Funciones matemáticas.

from particulas.sistema_particulas import SistemaParticulas  # Datos de partículas (arrays).
import configuracion as cfg             # Parámetros globales.

from vecinas.malla_hash import crear_parametros_malla, construir_malla, calcular_vecinas
from sph.densidad import densidad_sph
from sph.fuerzas import fuerzas_sph
from sph.xsph import xsph
from sph.limitadores import limitar_aceleracion
from colisiones.ccd import integrar_ccd
from colisiones.ccd_obj import preparar_arrays_obj
from emisores import EmisorCapa, EmisorCircular

# nuevas utilidades modulares
from pantalla import configurar_pantalla
from geometrias import crear_geometrias
from debug import debug_particles, debug_first_particle
from exportador import exportar
from Graficas.medicion import Medidor
import os

# al inicio, fuera del bucle
os.makedirs("Resultados/WCSPH/bin",   exist_ok=True)
medidor = Medidor("WCSPH", cfg.DENSIDAD_REPOSO, cfg.DT)

# ---------------- 1) Configuración de escena ----------------
configurar_pantalla(cfg)

# ---------------- 2) Geometrías ----------------
# dibujar caja y esfera, además de obtener límites y objetos de colisión
(lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
 pos_esfera, radio_esfera,
 objetos_col, caja_obj, esfera_obj,
 cyl_pos, cyl_radio, cyl_altura, cyl_eje) = crear_geometrias(cfg)

# ---------------- 4) Parámetros de partículas ----------------
radio_particula = cfg.RADIO_PARTICULA
h = cfg.H                                             # radio de kernel
separacion = cfg.SEPARACION_INICIAL              # separación entre partículas
masa_valor = cfg.DENSIDAD_REPOSO * (separacion**3)   # masa calibrada

MAX_VECINAS = cfg.MAX_VECINAS
MAXP = cfg.MAX_PARTICULAS

# Crear el sistema de partículas (arrays)
sistema = SistemaParticulas(max_particulas=MAXP, max_vecinas=MAX_VECINAS)

# ---------------- 5) Emisor ----------------
# Centro del emisor (en coordenadas mundo)
centro_emision = np.array([(lim_x0+lim_x1)/2.0, 8.75, (lim_z0+lim_z1)/2.0], dtype=np.float32)

# Seleccionar emisor según configuración: 'circular' o 'rectangular'
if getattr(cfg, 'EMISOR_TIPO', 'circular').lower().startswith('rect'):
    emisor = EmisorCapa(
        columnas=getattr(cfg, 'EMISOR_RECT_COLUMNAS', 10),
        filas=getattr(cfg, 'EMISOR_RECT_FILAS', 8),
        numero_capas=cfg.EMISOR_NUM_CAPAS,
        separacion=separacion,
        y0=float(centro_emision[1]),
        centro=centro_emision,
        angulo=cfg.EMISOR_INCLINACION_GRADOS,
        velocidad_inicial=cfg.EMISOR_VELOCIDAD_INICIAL,
        intervalo_emision=getattr(cfg, 'EMISOR_RECT_INTERVALO', cfg.EMISOR_DT_EMISION)
    )
else:
    # Emisor circular (por defecto)
    emisor = EmisorCircular(
        num_capas_radiales=cfg.EMISOR_CAPAS_RADIALES,
        n_layers=cfg.EMISOR_NUM_CAPAS,
        separacion=separacion,
        base_center=centro_emision,
        tilt_deg=cfg.EMISOR_INCLINACION_GRADOS, # ángulo de inclinación
        v_inicial=cfg.EMISOR_VELOCIDAD_INICIAL, # velocidad inicial (vx, vy, vz)
        distancia_separacion=cfg.EMISOR_DISTANCIA_SEPARACION
    )

# ---------------- 6) Preparar malla hash para vecinas ----------------
h_celda  = float(cfg.HASH_CELL_SIZE)  # tamaño de celda de la malla hash
r_search = float(cfg.R_SEARCH)  # radio de búsqueda (coherente con soporte del kernel)

# Definir límites del dominio para la malla hash (extendidos por r_search)
limites_min = np.array([lim_x0 - r_search, lim_y0 - r_search, lim_z0 - r_search], dtype=np.float32)
limites_max = np.array([lim_x1 + r_search, lim_y1 + r_search, lim_z1 + r_search], dtype=np.float32)

# Crear parámetros de malla: mínimo y dimensiones (nx,ny,nz) usando r_search
minimo_caja, dimensiones = crear_parametros_malla(limites_min, limites_max, h_celda)

# Número total de celdas (producto nx*ny*nz)
num_celdas = int(dimensiones[0] * dimensiones[1] * dimensiones[2])

# Arrays de la estructura hash:
cabeza = np.full(num_celdas, -1, np.int32)            # cabeza[c] = primer índice en celda c
siguiente = np.full(MAXP, -1, np.int32)               # siguiente[i] = siguiente índice en la lista enlazada

# ---------------- 7) Visualización de partículas ----------------
esferas = []                                          # lista de objetos VPython (uno por partícula activa)
# Conjunto para rastrear las vecinas previas de la partícula 0
prev_neighbors = set()

# Radio de esfera "expandida" para colisión partícula-esfera (R + r)
radio_expandido = float(radio_esfera + radio_particula)

# ---------------- 7b) Arrays OBJ para Numba ----------------
# Se preparan UNA SOLA VEZ aquí; devuelve None si no hay mallas registradas.
# crear_geometrias() ya ha llamado a registrar_malla_obj() internamente,
# así que _OBJ_COLLISION_DATA ya está relleno cuando llegamos aquí.
arrays_obj = preparar_arrays_obj()

# ---------------- 8) Bucle principal ----------------
tiempo_sim = 0.0                                      # tiempo simulado acumulado
paso_global = 0                                      # contador de pasos de simulación

try:
    while True:
        rate(120)                                         # limitar FPS / velocidad visual
        t_paso_inicio = time.perf_counter() 
        
        if tiempo_sim >= 12.00:
            break

        # -------- (A) Emitir nuevas partículas según el reloj --------
        N = sistema.n_activas                              # partículas activas actuales

        # El emisor escribe directamente en arrays del sistema (posicion/velocidad/masa)
        N, n_nuevas = emisor.emitir(
            tiempo_sim,
            sistema.posicion, sistema.velocidad, sistema.masa,
            masa_valor, N, MAXP,
        )

        # Si se han emitido partículas, actualizar contador y crear esferas visuales
        if n_nuevas > 0:
            sistema.n_activas = N
            for j in range(n_nuevas):                      # crear esfera por partícula
                # Determinar índice global de la nueva partícula
                idx = N - n_nuevas + j
                # color por defecto, pero si es la primera establecemos rojo
                col = color.red if idx == 0 else color.cyan
                esferas.append(sphere(radius=radio_particula, color=col, shininess=0.3))

        # Releer N tras emisión
        N = sistema.n_activas

        # Si no hay partículas, avanzar tiempo y continuar
        if N == 0:
            tiempo_sim += cfg.DT
            continue

        # ========================
        # 1) VECINAS (aceleración algorítmica)
        # ========================
        # Usar r_search consistente para construir la malla y buscar vecinas
        construir_malla(sistema.posicion, N, minimo_caja, dimensiones, h_celda, cabeza, siguiente)
        calcular_vecinas(sistema.posicion, N, minimo_caja, dimensiones, h_celda,
                         cabeza, siguiente, r_search, MAX_VECINAS,
                         sistema.vecinas, sistema.dist2_vecinas, sistema.n_vecinas)

        # ========================
        # Colorear vecinas de la partícula 0 (amarillo) mientras sean vecinas
        # ========================
        if sistema.n_activas > 0:
            n0 = int(sistema.n_vecinas[0])
            current_neighbors = set()
            for k in range(n0):
                j = int(sistema.vecinas[0, k])
                if j >= 0 and j < N and j != 0:
                    current_neighbors.add(j)
        else:
            current_neighbors = set()

        # Pintar de amarillo a las vecinas nuevas
        for j in current_neighbors:
            if j < len(esferas):
                esferas[j].color = color.yellow

        # Restaurar color a las que dejaron de ser vecinas
        for j in list(prev_neighbors):
            if j not in current_neighbors:
                if j < len(esferas):
                    # La partícula 0 es roja; las demás vuelven a cyan
                    esferas[j].color = color.red if j == 0 else color.cyan

        # Actualizar historial
        prev_neighbors = current_neighbors

        # ========================
        # 2) SPH FÍSICO: DENSIDAD (continuidad)
        # ========================
        densidad_sph(sistema.masa, sistema.posicion, sistema.vecinas, sistema.n_vecinas,
                     h, sistema.densidad, N)

        # ========================
        # 3) SPH FÍSICO: FUERZAS (Navier–Stokes)
        #    - presión + viscosidad + gravedad
        # ========================
        fuerzas_sph(
            sistema.posicion, sistema.velocidad, sistema.masa, sistema.densidad,
            sistema.vecinas, sistema.n_vecinas, h,
            cfg.DENSIDAD_REPOSO, cfg.C0, cfg.GAMMA_TAIT,
            cfg.VISCOSIDAD, cfg.AMORTIGUACION_PRESION,
            sistema.fuerza, N, cfg.FUERZA_PAR_MAX,
            cfg.GRAVEDAD
        )

        # ========================
        # 4) ESTABILIZACIÓN NUMÉRICA: LIMITADORES
        # ========================
        limitar_aceleracion(sistema.fuerza, sistema.masa, cfg.ACELERACION_MAX, N)

        # ========================
        # 5) ESTABILIZACIÓN NUMÉRICA: XSPH
        # ========================
        xsph(sistema.velocidad, sistema.posicion,
             sistema.vecinas, sistema.n_vecinas,
             sistema.densidad, sistema.masa,
             h, cfg.EPS_XSPH, N, sistema.dv_xsph)

        sistema.velocidad[:N] += sistema.dv_xsph[:N]       # aplicar corrección Δv

        if cfg.DEBUG_FIRST_PARTICLE:
            debug_first_particle(sistema, tiempo_sim)
        elif cfg.DEBUG_PARTICLES:
            debug_particles(sistema, N)

        # ========================
        # 6) INTEGRACIÓN + COLISIONES MECÁNICAS (CCD + impulso)
        # ========================
        sub_dt = cfg.DT / cfg.SUBPASOS                     # subpaso temporal

        for _ in range(cfg.SUBPASOS):                      # realizar subpasos
            # ejecutar integrador CCD rápido (numba) con todos los objetos
            integrar_ccd(
                sistema.posicion, sistema.velocidad, sistema.fuerza, sistema.masa,
                sub_dt, cfg.V_MAX,
                # cubo params
                lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
                # cilindro params: base + eje
                cyl_pos.x if cyl_pos is not None else 0.0,
                cyl_pos.y if cyl_pos is not None else 0.0,
                cyl_pos.z if cyl_pos is not None else 0.0,
                cyl_eje.x if cyl_eje is not None else 0.0,
                cyl_eje.y if cyl_eje is not None else 0.0,
                cyl_eje.z if cyl_eje is not None else 0.0,
                cyl_radio, cyl_altura, bool(cyl_pos is not None),
                # esfera params
                pos_esfera.x, pos_esfera.y, pos_esfera.z, radio_expandido,
                radio_particula, cfg.RESTITUCION, cfg.FRICCION_CINETICA, cfg.MIN_TANFAC,
                cfg.DV_COL_MAX, cfg.SLOP, cfg.EPS_REPOSO, cfg.GRAVEDAD, cfg.ACELERACION_MAX, N, usar_aabb=cfg.USAR_AABB,
                # arrays OBJ: normales combinadas con caja/esfera/cilindro en un único impulso
                **({"tri_all": arrays_obj[0], "nrm_all": arrays_obj[1],
                   "aabb_mins": arrays_obj[2], "aabb_maxs": arrays_obj[3],
                   "offsets": arrays_obj[4]} if arrays_obj is not None else {})
            )

        # -------- (H) Actualizar visualización VPython --------
        for i in range(N):
            esferas[i].pos = vector(float(sistema.posicion[i,0]),
                                    float(sistema.posicion[i,1]),
                                    float(sistema.posicion[i,2]))
            # asegurarse de que la primera esfera permanezca roja incluso si la lista se
            # ha extendido o si algún color se cambia en otro lugar
            if i == 0:
                esferas[0].color = color.red

        # -------- (I) Avanzar tiempo --------
        tiempo_sim += cfg.DT

        if paso_global % 10 == 0:
            frame = paso_global // 10
            exportar("Resultados/WCSPH/bin/sim_", frame, sistema, cfg.RADIO_PARTICULA)

        # Recalcular densidad tras la integración para que el medidor mida la densidad real
        from sph.densidad import densidad_sph as _densidad_sph_wcsph
        _densidad_sph_wcsph(sistema.masa, sistema.posicion, sistema.vecinas, sistema.n_vecinas, h, sistema.densidad, N)

        tiempo_paso_ms = (time.perf_counter() - t_paso_inicio) * 1000.0
        medidor.registrar(tiempo_sim, N, sistema, iteraciones=0, tiempo_paso_ms=tiempo_paso_ms)

        paso_global += 1

except KeyboardInterrupt:
    print("Interrupción de teclado recibida. Finalizando simulación...")
finally:
    medidor.guardar()
    medidor.imprimir_resumen()
