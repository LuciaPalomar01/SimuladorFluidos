from vpython import *
import time
import numpy as np
from types import SimpleNamespace

from particulas.sistema_particulas import SistemaParticulas
import configuracion_indsph as cfg

from vecinas.malla_hash import crear_parametros_malla, construir_malla, calcular_vecinas
from vecinas.fuerza_bruta import calcular_vecinas_bruta
from colisiones.ccd     import integrar_ccd
from colisiones.ccd_obj import preparar_arrays_obj
from emisores           import EmisorCircular, EmisorCapa
from pantalla           import configurar_pantalla
from geometrias         import crear_geometrias
from debug              import debug_particles, debug_first_particle
from exportador import exportar
from Graficas.medicion import Medidor

from indsph.densidad   import densidad_numerica, densidad_masa
from indsph.presion    import (calcular_denominadores, calcular_delta_advec, calcular_kappa, calcular_kappa_density,
                              calcular_fuerza_presion, error_compresion_medio, error_densidad_medio)
from indsph.fuerzas    import fuerzas_adveccion
from indsph.simulacion import (paso_adveccion, actualizar_velocidad_presion)


# ---------------- 1) Configuracion de escena ----------------
configurar_pantalla(cfg)

# ---------------- 2) Geometrias ----------------
(lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
 pos_esfera, radio_esfera,
 objetos_col, caja_obj, esfera_obj,
 cyl_pos, cyl_radio, cyl_altura, cyl_eje) = crear_geometrias(cfg)

# ---------------- 3) Parametros de particulas ----------------
radio_particula = cfg.RADIO_PARTICULA
h               = cfg.H
separacion      = cfg.SEPARACION_INICIAL
masa_A = cfg.DENSIDAD_REPOSO   * (separacion**3)   # fluido A 
masa_B = cfg.FLUIDO_B_DENSIDAD * (separacion**3)   # fluido B 
masa_valor = masa_A   

MAX_VECINAS = cfg.MAX_VECINAS
MAXP        = cfg.MAX_PARTICULAS
METODO_VECINAS = str(cfg.VECINAS_METODO).strip().upper()
METODO_VECINAS_NOMBRE = "HASH" if METODO_VECINAS == "HASH" else "BRUTA"

sistema = SistemaParticulas(max_particulas=MAXP, max_vecinas=MAX_VECINAS)

# ---------------- 4) Emisor ----------------
centro_emision = np.array([((lim_x0+lim_x1)/2.0), 8.75, (lim_z0+lim_z1)/2.0], dtype=np.float32)

def crear_emisor_emision(base_center, velocidad_inicial):
    if getattr(cfg, 'EMISOR_TIPO', 'circular').lower().startswith('rect'):
        return EmisorCapa(
            columnas=getattr(cfg, 'EMISOR_RECT_COLUMNAS', 20),
            filas=getattr(cfg, 'EMISOR_RECT_FILAS', 20),
            numero_capas=cfg.EMISOR_NUM_CAPAS,
            separacion=separacion,
            y0=float(base_center[1]),
            centro=base_center,
            angulo=cfg.EMISOR_INCLINACION_GRADOS,
            velocidad_inicial=velocidad_inicial,
            intervalo_emision=getattr(cfg, 'EMISOR_RECT_INTERVALO', cfg.EMISOR_DT_EMISION),
        )
    return EmisorCircular(
        num_capas_radiales=cfg.EMISOR_CAPAS_RADIALES,
        n_layers=cfg.EMISOR_NUM_CAPAS,
        separacion=separacion,
        base_center=base_center,
        tilt_deg=cfg.EMISOR_INCLINACION_GRADOS,
        v_inicial=velocidad_inicial,
        distancia_separacion=cfg.EMISOR_DISTANCIA_SEPARACION,
    )

emisor = crear_emisor_emision(centro_emision, cfg.EMISOR_VELOCIDAD_INICIAL)

# ---------------- 4b) Segundo emisor (Fluido B) ----------------
if cfg.FLUIDO_B_ACTIVO:
    centro_B = np.array([
        (lim_x0+lim_x1)/2.0 + cfg.FLUIDO_B_EMISOR_POS[0],
        cfg.FLUIDO_B_EMISOR_POS[1],
        (lim_z0+lim_z1)/2.0 + cfg.FLUIDO_B_EMISOR_POS[2],
    ], dtype=np.float32)
    emisor_B = crear_emisor_emision(centro_B, cfg.FLUIDO_B_VELOCIDAD)
else:
    emisor_B = None

# ---------------- 5) Malla hash ----------------
# El kernel cubico tiene soporte 2h, por eso R_SEARCH = 2*H en la config.
h_celda  = float(cfg.HASH_CELL_SIZE)
r_search = float(cfg.R_SEARCH)

limites_min = np.array([lim_x0-r_search, lim_y0-r_search, lim_z0-r_search], dtype=np.float32)
limites_max = np.array([lim_x1+r_search, lim_y1+r_search, lim_z1+r_search], dtype=np.float32)

minimo_caja, dimensiones = crear_parametros_malla(limites_min, limites_max, h_celda)
num_celdas = int(dimensiones[0] * dimensiones[1] * dimensiones[2])

cabeza    = np.full(num_celdas, -1, np.int32)
siguiente = np.full(MAXP,       -1, np.int32)

if METODO_VECINAS not in {"HASH", "BRUTA", "FUERZA_BRUTA"}:
    raise ValueError(
        f"VECINAS_METODO invalido: {cfg.VECINAS_METODO!r}. Usar 'HASH' o 'BRUTA'."
    )

# ---------------- 6) Arrays OBJ ----------------
radio_expandido = float(radio_esfera + radio_particula)
arrays_obj      = preparar_arrays_obj()

# ---------------- 7) Arrays temporales INDSPH ----------------
# Viscosidad por partícula: permite distintos valores por fase
_viscosidad = np.full(MAXP, cfg.VISCOSIDAD, dtype=np.float32)

_delta      = np.zeros(MAXP, dtype=np.float32)   # densidad numerica actual
_delta_adv  = np.zeros(MAXP, dtype=np.float32)   # densidad numerica predicha (Ec. 15)
_delta0     = np.full(MAXP, cfg.DENSIDAD_REPOSO / masa_valor, dtype=np.float32)  # delta de reposo
_kappa      = np.zeros(MAXP, dtype=np.float32)   # coeficiente de rigidez (Ec. 18)
_denom      = np.zeros(MAXP, dtype=np.float32)   # denominador de kappa (geometrico)
_fuerza_adv = np.zeros((MAXP, 3), dtype=np.float32)  # F adveccion (visc+grav)
_fuerza_p   = np.zeros((MAXP, 3), dtype=np.float32)  # F presion
_vel_adv    = np.zeros((MAXP, 3), dtype=np.float32)  # velocidad de adveccion
_fuerza_cero = np.zeros((MAXP, 3), dtype=np.float32) # Fuerza nula para reutilizar integrar_ccd sin volver a aplicar fuerzas
# ---------------- 8) Visualizacion ----------------
esferas        = []
prev_neighbors = set()
medidor = Medidor(f"INDSPH_{METODO_VECINAS_NOMBRE}", cfg.DENSIDAD_REPOSO, cfg.DT)
paso_global = 0

import os
_dos_fluidos = cfg.FLUIDO_B_ACTIVO and (emisor_B is not None)
if _dos_fluidos:
    os.makedirs("Resultados/INDSPH/bin/fluido_A", exist_ok=True)
    os.makedirs("Resultados/INDSPH/bin/fluido_B", exist_ok=True)
else:
    os.makedirs("Resultados/INDSPH/bin", exist_ok=True)


def _exportar_subfluido(prefijo, frame, sistema, indices):
    # Exportador para cada fluido cuando hay mas de uno
    if indices.size == 0:
        return

    sistema_export = SimpleNamespace(
        posicion=sistema.posicion[indices],
        velocidad=sistema.velocidad[indices],
        fuerza=sistema.fuerza[indices],
        densidad=sistema.densidad[indices],
        masa=sistema.masa[indices],
        n_vecinas=sistema.n_vecinas[indices],
        n_activas=int(indices.size),
    )
    exportar(prefijo, frame, sistema_export, cfg.RADIO_PARTICULA)


def _calcular_vecinas_indsph():
    if METODO_VECINAS == "HASH":
        construir_malla(sistema.posicion, N, minimo_caja, dimensiones, h_celda, cabeza, siguiente)
        calcular_vecinas(
            sistema.posicion, N, minimo_caja, dimensiones, h_celda,
            cabeza, siguiente, r_search, MAX_VECINAS,
            sistema.vecinas, sistema.dist2_vecinas, sistema.n_vecinas,
        )
    else:
        calcular_vecinas_bruta(
            sistema.posicion, N, r_search, MAX_VECINAS,
            sistema.vecinas, sistema.dist2_vecinas, sistema.n_vecinas,
        )

# ---------------- 9) Bucle principal ----------------
tiempo_sim = 0.0

try:
    while True:
        rate(120)

        t_paso_inicio = time.perf_counter()

        if tiempo_sim >= 12.00:
            break

        # -------- (A) Emitir nuevas particulas --------
        N = sistema.n_activas

        # ── Fluido A ──────────────────────────────────────────────────────────
        N, n_nuevas = emisor.emitir( tiempo_sim, sistema.posicion, sistema.velocidad, sistema.masa, masa_A, N, MAXP, y_step=0.0) 

        if n_nuevas > 0:
            sistema.n_activas = N
            for j in range(n_nuevas):
                idx = N - n_nuevas + j
                sistema.fase[idx]  = 0
                _delta0[idx]       = cfg.DENSIDAD_REPOSO / masa_A
                _viscosidad[idx]   = cfg.VISCOSIDAD
                col = color.red if idx == 0 else color.cyan
                esferas.append(sphere(radius=radio_particula, color=col, shininess=0.3))

        # ── Fluido B ──────────────────────────────────────────────────────────
        if emisor_B is not None:
            N, n_nuevas_B = emisor_B.emitir( tiempo_sim, sistema.posicion, sistema.velocidad, sistema.masa, masa_B, N, MAXP,y_step=0.0) 

            if n_nuevas_B > 0:
                sistema.n_activas = N
                col_B = color.orange
                for j in range(n_nuevas_B):
                    idx = N - n_nuevas_B + j
                    sistema.fase[idx]  = 1
                    _delta0[idx]       = cfg.FLUIDO_B_DENSIDAD / masa_B
                    _viscosidad[idx]   = cfg.FLUIDO_B_VISCOSIDAD
                    esferas.append(sphere(radius=radio_particula, color=col_B, shininess=0.3))

        N = sistema.n_activas

        if N == 0:
            tiempo_sim += cfg.DT
            continue

        # ========================
        # 1) VECINAS
        # ========================
        _calcular_vecinas_indsph()

        # colorear vecinas de la particula 0
        if N > 0:
            n0 = int(sistema.n_vecinas[0])
            current_neighbors = set()
            for k in range(n0):
                j = int(sistema.vecinas[0, k])
                if 0 <= j < N and j != 0:
                    current_neighbors.add(j)
        else:
            current_neighbors = set()

        for j in current_neighbors:
            if j < len(esferas):
                esferas[j].color = color.yellow
        for j in list(prev_neighbors):
            if j not in current_neighbors and j < len(esferas):
                esferas[j].color = color.red if j == 0 else color.cyan
        prev_neighbors = current_neighbors

        # ========================
        # 2) DENSIDAD NUMERICA delta_i  (Ec. 6)
        # ========================
        densidad_numerica(sistema.posicion, sistema.vecinas, sistema.n_vecinas, h, _delta, N)

        # ========================
        # 3) DENSIDAD MASICA rho_i  (para viscosidad)
        # ========================
        densidad_masa(sistema.masa, sistema.posicion, sistema.vecinas, sistema.n_vecinas, h, sistema.densidad, N)

        # ========================
        # 4) FUERZAS DE ADVECCION (viscosidad + gravedad) — una vez por paso
        # ========================
        fuerzas_adveccion(sistema.posicion, sistema.velocidad, sistema.masa, sistema.densidad,
            sistema.vecinas, sistema.n_vecinas, h, _viscosidad, cfg.GRAVEDAD, _fuerza_adv, N,
        )

        # ========================
        # 5) VELOCIDAD DE ADVECCION  v^advec = v + F^advec/m * dt  (Ec. 13)
        # ========================
        paso_adveccion(sistema.velocidad, sistema.masa, _fuerza_adv, cfg.DT, _vel_adv, N)

        # ========================
        # 6) DENOMINADORES DE kappa
        # ========================
        calcular_denominadores(sistema.posicion, sistema.masa, sistema.vecinas, sistema.n_vecinas, h, _denom, N)

        # ========================
        # 7a) DENSITY SOLVER — una sola pasada por paso
        #     Corrige el error de densidad acumulado (partículas que ya se
        #     han comprimido). Se hace UNA sola iteración porque _delta no
        #     se actualiza dentro del loop (las posiciones no cambian aquí).
        #     Con DT pequeño el error acumulado entre pasos es mínimo y
        #     una sola corrección por paso es suficiente.
        # ========================
        calcular_kappa_density(_delta, _delta0, _denom, cfg.DT, _kappa, N)

        # Proteger partículas recién emitidas: con <5 vecinas el error de densidad
        # es enorme (δ_init << δ0) → κ explota → partícula sale disparada.
        # Desactivar density solver para ellas — caerán normalmente por gravedad
        # hasta que encuentren vecinas y se integren en el fluido.
        _kappa[:N] *= (sistema.n_vecinas[:N] >= 5)

        calcular_fuerza_presion(sistema.posicion, sistema.vecinas, sistema.n_vecinas,
                                h, _kappa, _delta,
                                _fuerza_p, N)

        actualizar_velocidad_presion(_vel_adv, sistema.masa, _fuerza_p, cfg.DT, cfg.ACELERACION_MAX, N)

        # ========================
        # 7b) DIVERGENCE SOLVER — mantiene div(v)=0  (Algorithm 1 del articulo)
        # ========================
        iteracion = 0
        err       = cfg.INDSPH_ETA + 1.0 

        while (err > cfg.INDSPH_ETA) or (iteracion < cfg.INDSPH_MIN_ITER):
            if iteracion >= cfg.INDSPH_MAX_ITER:
                break

            # delta^advec con la v^advec actual (Ec. 15)
            calcular_delta_advec(sistema.posicion, _vel_adv,
                                 sistema.vecinas, sistema.n_vecinas,
                                 h, _delta, cfg.DT,
                                 _delta_adv, N)

            # kappa_i  (Ec. 18)
            calcular_kappa(_delta, _delta_adv, _delta0, _denom,
                           cfg.DT, _kappa, N)

            # F^p_i  (Ec. 19)
            calcular_fuerza_presion(sistema.posicion, sistema.vecinas, sistema.n_vecinas,
                                    h, _kappa, _delta,
                                    _fuerza_p, N)

            # v^advec += Delta_v^p  (Ec. 20)
            actualizar_velocidad_presion(_vel_adv, sistema.masa, _fuerza_p, cfg.DT, cfg.ACELERACION_MAX, N)

            err = float(error_compresion_medio(_delta_adv, _delta0, N))
            iteracion += 1

        # ========================
        # 8) VELOCIDAD FINAL
        # ========================
        sistema.velocidad[:N] = _vel_adv[:N]
        #integrar_posicion(sistema.posicion, sistema.velocidad, cfg.DT, cfg.V_MAX, N)

        _fuerza_cero[:N, :] = 0.0
        # ========================
        # 9) INTEGRACIÓN + COLISIONES MECÁNICAS (CCD + impulso)
        # ========================
        integrar_ccd(
            sistema.posicion, sistema.velocidad, _fuerza_cero, sistema.masa,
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
            **({"tri_all": arrays_obj[0], "nrm_all": arrays_obj[1],
                "aabb_mins": arrays_obj[2], "aabb_maxs": arrays_obj[3],
                "offsets": arrays_obj[4]} if arrays_obj is not None else {})
        )

        # actualizar el array de fuerza para el debug
        sistema.fuerza[:N] = _fuerza_adv[:N] + _fuerza_p[:N]

        # Depuración automática
        if cfg.DEBUG_FIRST_PARTICLE:
            debug_first_particle(sistema, tiempo_sim)
        elif cfg.DEBUG_PARTICLES:
            debug_particles(sistema, N)

        # -------- Actualizar visualizacion --------
        for i in range(N):
            esferas[i].pos = vector(float(sistema.posicion[i,0]),
                                    float(sistema.posicion[i,1]),
                                    float(sistema.posicion[i,2]))
            if i == 0:
                esferas[0].color = color.red
            # No resetear color de fluido B (ya tiene su color permanente)

        # -------- Avanzar tiempo --------
        tiempo_sim += cfg.DT

        if paso_global % 10 == 0:
            frame = paso_global // 10
            if _dos_fluidos:
                indices_A = np.flatnonzero(sistema.fase[:N] == 0)
                indices_B = np.flatnonzero(sistema.fase[:N] == 1)

                _exportar_subfluido("Resultados/INDSPH/bin/fluido_A/sim_", frame, sistema, indices_A)
                _exportar_subfluido("Resultados/INDSPH/bin/fluido_B/sim_", frame, sistema, indices_B)
            else:
                exportar("Resultados/INDSPH/bin/sim_", frame, sistema, cfg.RADIO_PARTICULA)

        # Recalcular densidad masica tras la integración para medir el error
        from indsph.densidad import densidad_masa
        densidad_masa(sistema.masa, sistema.posicion, sistema.vecinas, sistema.n_vecinas, h, sistema.densidad, N)

        tiempo_paso_ms = (time.perf_counter() - t_paso_inicio) * 1000.0
        medidor.registrar(tiempo_sim, N, sistema, iteraciones=iteracion, tiempo_paso_ms=tiempo_paso_ms)

        paso_global += 1
except KeyboardInterrupt:
    print("Interrupción de teclado recibida. Finalizando simulación...")
finally:
    medidor.guardar()
    medidor.imprimir_resumen()




    