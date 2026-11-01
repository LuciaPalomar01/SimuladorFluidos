# ===============================================================================
# ESCENA
# ===============================================================================
TITULO_VENTANA  = "Simulación PCISPH"
ANCHO_VENTANA   = 1800
ALTO_VENTANA    = 900
COLOR_FONDO     = (0.85, 0.85, 0.85)
CENTRO_CAMARA   = (0.5, 4.5, 0.5)

# ===============================================================================
# GEOMETRÍA: CAJA
# ===============================================================================
CAJA_CENTRO = (0.0, 5.25, 0.0)            # (x, y, z) centro de la caja
CAJA_LONGITUD_X = 10.5                    # extensión en eje X
CAJA_ALTURA_Y = 10.5                       # extensión en eje Y (altura)
CAJA_ANCHURA_Z = 10.5                     # extensión en eje Z

# ===============================================================================
# GEOMETRÍA: ESFERA (obstáculo interior)
# ===============================================================================
ESFERA_POS   = (-4.0, -0.5, -4.0)
ESFERA_RADIO = 2.0

# ===============================================================================
# GEOMETRÍA: CILINDRO (opcional)
# ===============================================================================
CILINDRO_POS = (3.0, 0.0, -4)           # (x, y, z) centro del cilindro (se calcula la base internamente)
CILINDRO_RADIO = 1.0                      # radio del cilindro
CILINDRO_ALTURA = 2.0                     # altura (extensión en eje del cilindro)
CILINDRO_ORIENTACION = (0.0, 1.0, 0.5)    # vector unidad que define el eje del cilindro
CILINDRO_USAR = True                      # ¿usar cilindro en simulación?

# ===============================================================================
# OBJ
# ===============================================================================
OBJ_LIST  = [
        ("Obj/Conejo_x25_0_x2_0.obj", (0.75, -1.8, 0), (0,1,0), 0.0)
        ]
OBJ_DRAW_NORMALS     = False
OBJ_DRAW_AABBS       = False
USAR_AABB            = True
OBJ_FIX_NORMALS      = True
OBJ_NORMAL_TOLERANCE = 0.0



# ===============================================================================
# PARTÍCULAS
# ===============================================================================
RADIO_PARTICULA    = 0.05
SEPARACION_INICIAL = 0.145    # separación entre centros de partículas; evita solapamiento.

# ===============================================================================
# EMISOR
# ===============================================================================
EMISOR_CAPAS_RADIALES       = 20
EMISOR_NUM_CAPAS            = 20
EMISOR_INCLINACION_GRADOS   = -15.0
EMISOR_VELOCIDAD_INICIAL    = (0.0, -1.0, 0.0)
EMISOR_DT_EMISION           = 0.03
EMISOR_DISTANCIA_SEPARACION = 5.0 * RADIO_PARTICULA
EMISOR_PASO_CAPA            = EMISOR_DISTANCIA_SEPARACION

EMISOR_TIPO = "circular"
EMISOR_RECT_COLUMNAS = 20
EMISOR_RECT_FILAS = 20
EMISOR_RECT_INTERVALO = EMISOR_DT_EMISION

# ===============================================================================
# SPH
# ===============================================================================
DENSIDAD_REPOSO = 1000.0
H               = 0.25   

# PCISPH no usa C0 ni GAMMA_TAIT. Sin ecuación de estado Tait,
# la incompresibilidad la impone el bucle corrector.

KERNEL_SUPPORT_FACTOR = 1.25
R_SEARCH              = KERNEL_SUPPORT_FACTOR * H
HASH_CELL_SIZE        = R_SEARCH

VISCOSIDAD = 0.02  

# ===============================================================================
# PCISPH — bucle corrector
# ===============================================================================
PCISPH_ETA      = 0.02    # umbral densidad: 1% (Solenthaler & Pajarola 2009)
PCISPH_MIN_ITER = 2        # mínimo iteraciones para propagar información de presión
PCISPH_MAX_ITER = 30       # techo de seguridad

# Límite de presión acumulada en el corrector.
# Si la presión supera este valor, el corrector la recorta.
# Valor: 5x la presión hidrostática máxima de la columna de fluido.
# p_hidrostatica = rho0 * g * H_caja = 1000 * 9.81 * 4 = 39240 Pa
# PCISPH_P_MAX = 5 * 39240 ≈ 200000 Pa
# Sin este límite, partículas recién emitidas (ρ_err alto) acumulan
# presiones absurdas en las primeras iteraciones del corrector y explotan.
PCISPH_P_MAX = 200000.0    # Pa

# ===============================================================================
# LIMITADORES
# ===============================================================================
ACELERACION_MAX = 400.0

# ===============================================================================
# FÍSICA
# ===============================================================================
GRAVEDAD = -9.81

# ===============================================================================
# COLISIONES CCD
# ===============================================================================
RESTITUCION       = 0.15
FRICCION_CINETICA = 0.02
DV_COL_MAX        = 50.0
SLOP              = 5e-4
MIN_TANFAC        = 0.05
EPS_REPOSO        = 0.02
V_MAX             = 15.0   # 1.7x la velocidad de caída libre desde 4m (8.86 m/s)

# ===============================================================================
# INTEGRACIÓN TEMPORAL
# ===============================================================================
# DT=0.004: el artículo dice que PCISPH permite pasos ~35x mayores que WCSPH
# con C0=35 m/s, pero ese factor compara con la velocidad del sonido artificial,
# no con la velocidad física. Con v_max_fisico ≈ 9 m/s y CFL=0.4:
#   dt_CFL = 0.4 * H / v_max = 0.4 * 0.20 / 9 ≈ 0.009 s
# Para mayor robustez en simulaciones inestables bajamos a 0.002 s.
DT       = 0.002
SUBPASOS = 1

# ===============================================================================
# SISTEMA
# ===============================================================================
MAX_PARTICULAS = 200000
MAX_VECINAS    = 200

DEBUG_PARTICLES      = False
DEBUG_FIRST_PARTICLE = True
