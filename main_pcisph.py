from vpython import *
import time
import numpy as np
import math

from particulas.sistema_particulas import SistemaParticulas
import configuracion_pcisph as cfg

from vecinas.malla_hash import crear_parametros_malla, construir_malla, calcular_vecinas
from colisiones.ccd     import integrar_ccd
from colisiones.ccd_obj import preparar_arrays_obj
from emisores           import EmisorCircular, EmisorCapa
from pantalla           import configurar_pantalla
from geometrias         import crear_geometrias

from pcisph.densidad   import densidad_sph, densidad_predicha
from pcisph.presion    import calcular_delta, actualizar_presion, error_densidad_max
from pcisph.fuerzas    import fuerzas_no_presion, fuerzas_presion
from pcisph.simulacion import _predecir
from debug             import debug_particles, debug_first_particle

from exportador import exportar
from Graficas.medicion import Medidor
import os

# al inicio, fuera del bucle
os.makedirs("Resultados/PCISPH/bin",   exist_ok=True)
medidor = Medidor("PCISPH", cfg.DENSIDAD_REPOSO, cfg.DT)

# ---------------- 1) Configuración de escena ----------------
configurar_pantalla(cfg)

# ---------------- 2) Geometrías ----------------
(lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
 pos_esfera, radio_esfera,
 objetos_col, caja_obj, esfera_obj,
 cyl_pos, cyl_radio, cyl_altura, cyl_eje) = crear_geometrias(cfg)

# ---------------- 3) Parámetros de partículas ----------------
radio_particula = cfg.RADIO_PARTICULA
h               = cfg.H
separacion      = cfg.SEPARACION_INICIAL
masa_valor      = cfg.DENSIDAD_REPOSO * (separacion**3)

MAX_VECINAS = cfg.MAX_VECINAS
MAXP        = cfg.MAX_PARTICULAS

sistema = SistemaParticulas(max_particulas=MAXP, max_vecinas=MAX_VECINAS)

# ---------------- 4) Emisor ----------------
centro_emision = np.array([(lim_x0+lim_x1)/2.0, 8.75, (lim_z0+lim_z1)/2.0], dtype=np.float32)

if getattr(cfg, 'EMISOR_TIPO', 'circular').lower().startswith('rect'):
    emisor = EmisorCapa(
        columnas=getattr(cfg, 'EMISOR_RECT_COLUMNAS', 20),
        filas=getattr(cfg, 'EMISOR_RECT_FILAS', 20),
        numero_capas=cfg.EMISOR_NUM_CAPAS,
        separacion=separacion,
        y0=float(centro_emision[1]),
        centro=centro_emision,
        angulo=cfg.EMISOR_INCLINACION_GRADOS,
        velocidad_inicial=cfg.EMISOR_VELOCIDAD_INICIAL,
        intervalo_emision=getattr(cfg, 'EMISOR_RECT_INTERVALO', cfg.EMISOR_DT_EMISION),
    )
else:
    emisor = EmisorCircular(
        num_capas_radiales=cfg.EMISOR_CAPAS_RADIALES,
        n_layers=cfg.EMISOR_NUM_CAPAS,
        separacion=separacion,
        base_center=centro_emision,
        tilt_deg=cfg.EMISOR_INCLINACION_GRADOS,
        v_inicial=cfg.EMISOR_VELOCIDAD_INICIAL,
        distancia_separacion=cfg.EMISOR_DISTANCIA_SEPARACION,
    )

# ---------------- 5) Malla hash ----------------
h_celda  = float(cfg.HASH_CELL_SIZE)
r_search = float(cfg.R_SEARCH)

limites_min = np.array([lim_x0-r_search, lim_y0-r_search, lim_z0-r_search], dtype=np.float32)
limites_max = np.array([lim_x1+r_search, lim_y1+r_search, lim_z1+r_search], dtype=np.float32)

minimo_caja, dimensiones = crear_parametros_malla(limites_min, limites_max, h_celda)
num_celdas = int(dimensiones[0] * dimensiones[1] * dimensiones[2])

cabeza    = np.full(num_celdas, -1, np.int32)
siguiente = np.full(MAXP,       -1, np.int32)

# ---------------- 6) Arrays OBJ y radio expandido ----------------
radio_expandido = float(radio_esfera + radio_particula)
arrays_obj      = preparar_arrays_obj()

# ---------------- 7) Factor δ PCISPH ----------------
# Se calcula una sola vez. Necesita dt y masa real de las partículas.
delta = calcular_delta(cfg.DT, masa_valor, cfg.DENSIDAD_REPOSO, h, separacion)
print("delta =", delta)

# Arrays temporales del corrector (reservados al tamaño máximo)
_pos_pred  = np.zeros((MAXP, 3), dtype=np.float32)   # posiciones predichas x*
_vel_pred  = np.zeros((MAXP, 3), dtype=np.float32)   # velocidades predichas v*
_rho_pred  = np.zeros(MAXP,      dtype=np.float32)   # densidad predicha ρ*
_presion   = np.zeros(MAXP,      dtype=np.float32)   # presión acumulada p
_fuerza_vg = np.zeros((MAXP, 3), dtype=np.float32)   # F viscosidad+gravedad
_fuerza_p  = np.zeros((MAXP, 3), dtype=np.float32)   # F presión

# ---------------- 8) Visualización ----------------
esferas = []

# ---------------- 8b) Conjunto para rastrear las vecinas previas de la partícula 0 ----------------
prev_neighbors = set()

# ---------------- 9) Bucle principal ----------------
tiempo_sim = 0.0
paso_global = 0

try:
    while True:
        rate(120)
        t_paso_inicio = time.perf_counter()

        if tiempo_sim >= 12.00:
            break

        # -------- (A) Emitir nuevas partículas --------
        N = sistema.n_activas

        N, n_nuevas = emisor.emitir(
            tiempo_sim,
            sistema.posicion, sistema.velocidad, sistema.masa,
            masa_valor, N, MAXP,
            y_step=0.0,
        )

        if n_nuevas > 0:
            sistema.n_activas = N
            for j in range(n_nuevas):
                idx = N - n_nuevas + j
                col = color.red if idx == 0 else color.cyan
                esferas.append(sphere(radius=radio_particula, color=col, shininess=0.3))

        N = sistema.n_activas
        if N == 0:
            tiempo_sim += cfg.DT
            continue

        # ========================
        # 1) VECINAS
        # ========================
        construir_malla(sistema.posicion, N, minimo_caja, dimensiones, h_celda, cabeza, siguiente)
        calcular_vecinas(
            sistema.posicion, N, minimo_caja, dimensiones, h_celda,
            cabeza, siguiente, r_search, MAX_VECINAS,
            sistema.vecinas, sistema.dist2_vecinas, sistema.n_vecinas,
        )

        current_neighbors = set()
        if N > 0:
            n0 = int(sistema.n_vecinas[0])
            for k in range(n0):
                j = int(sistema.vecinas[0, k])
                if 0 <= j < N and j != 0:
                    current_neighbors.add(j)

        for j in current_neighbors:
            if j < len(esferas):
                esferas[j].color = color.yellow

        for j in list(prev_neighbors):
            if j not in current_neighbors and j < len(esferas):
                esferas[j].color = color.red if j == 0 else color.cyan

        prev_neighbors = current_neighbors

        # ========================
        # 2) DENSIDAD actual
        # ========================
        densidad_sph(
            sistema.masa, sistema.posicion, sistema.vecinas, sistema.n_vecinas,
            h, sistema.densidad, N,
        )

        # ========================
        # 3) FUERZAS no-presión (viscosidad + gravedad)
        # ========================
        fuerzas_no_presion(
            sistema.posicion, sistema.velocidad, sistema.masa, sistema.densidad,
            sistema.vecinas, sistema.n_vecinas,
            h, cfg.VISCOSIDAD, cfg.GRAVEDAD,
            _fuerza_vg, N,
        )

        # ========================
        # 4) CORRECTOR PCISPH
        # ========================
        _presion[:N] = 0.0
        _fuerza_p[:N, :] = 0.0

        iteracion = 0
        err = 1.0

        while iteracion < cfg.PCISPH_MIN_ITER or (err > cfg.PCISPH_ETA and iteracion < cfg.PCISPH_MAX_ITER):
            _predecir(
                sistema.posicion, sistema.velocidad, sistema.masa,
                _fuerza_vg, _fuerza_p, cfg.DT, N,
                _vel_pred, _pos_pred,
            )

            densidad_predicha(
                sistema.masa, _pos_pred, sistema.vecinas, sistema.n_vecinas,
                h, _rho_pred, N,
            )

            actualizar_presion(
                _rho_pred, cfg.DENSIDAD_REPOSO, delta, _presion,
                cfg.PCISPH_P_MAX, N,
            )

            fuerzas_presion(
                sistema.posicion, sistema.masa, sistema.densidad,
                _presion, sistema.vecinas, sistema.n_vecinas,
                h, _fuerza_p, N,
            )

            sistema.fuerza[:N, :] = _fuerza_vg[:N, :] + _fuerza_p[:N, :]

            err = float(error_densidad_max(_rho_pred, cfg.DENSIDAD_REPOSO, N))
            iteracion += 1

        # ========================
        # 5) INTEGRACIÓN + COLISIONES CCD
        # ========================
        integrar_ccd(
            sistema.posicion, sistema.velocidad, sistema.fuerza, sistema.masa,
            cfg.DT, cfg.V_MAX,
            lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
            cyl_pos.x if cyl_pos is not None else 0.0,
            cyl_pos.y if cyl_pos is not None else 0.0,
            cyl_pos.z if cyl_pos is not None else 0.0,
            cyl_eje.x if cyl_eje is not None else 0.0,
            cyl_eje.y if cyl_eje is not None else 0.0,
            cyl_eje.z if cyl_eje is not None else 0.0,
            cyl_radio, cyl_altura, bool(cyl_pos is not None),
            pos_esfera.x, pos_esfera.y, pos_esfera.z, radio_expandido,
            radio_particula, cfg.RESTITUCION, cfg.FRICCION_CINETICA, cfg.MIN_TANFAC,
            cfg.DV_COL_MAX, cfg.SLOP, cfg.EPS_REPOSO, cfg.GRAVEDAD, cfg.ACELERACION_MAX, N,
            usar_aabb=cfg.USAR_AABB,
            **({
                "tri_all": arrays_obj[0],
                "nrm_all": arrays_obj[1],
                "aabb_mins": arrays_obj[2],
                "aabb_maxs": arrays_obj[3],
                "offsets": arrays_obj[4],
            } if arrays_obj is not None else {}),
        )

        # Depuración automática
        if cfg.DEBUG_FIRST_PARTICLE:
            debug_first_particle(sistema, tiempo_sim, presion=_presion)
        elif cfg.DEBUG_PARTICLES:
            debug_particles(sistema, N, presion=_presion)

        # -------- Actualizar visualización --------
        for i in range(N):
            esferas[i].pos = vector(
                float(sistema.posicion[i,0]),
                float(sistema.posicion[i,1]),
                float(sistema.posicion[i,2]),
            )
            if i == 0:
                esferas[0].color = color.red

        # -------- Avanzar tiempo --------
        tiempo_sim += cfg.DT

        if paso_global % 10 == 0:
            frame = paso_global // 10
            exportar("Resultados/PCISPH/bin/sim_", frame, sistema, cfg.RADIO_PARTICULA)

        tiempo_paso_ms = (time.perf_counter() - t_paso_inicio) * 1000.0
        # Recalcular densidad real tras la integración para medir el error post-corrector
        from pcisph.densidad import densidad_sph as _densidad_sph_pcisph
        _densidad_sph_pcisph(sistema.masa, sistema.posicion, sistema.vecinas, sistema.n_vecinas, h, sistema.densidad, N)
        medidor.registrar(tiempo_sim, N, sistema, iteraciones=iteracion, tiempo_paso_ms=tiempo_paso_ms)

        paso_global += 1
except KeyboardInterrupt:
    print("Interrupción de teclado recibida. Finalizando simulación...")
finally:
    medidor.guardar()
    medidor.imprimir_resumen()
