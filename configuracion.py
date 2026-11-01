# ===============================================================================
# ESCENA 
# ===============================================================================
TITULO_VENTANA = "Simulación SPH"
ANCHO_VENTANA = 1800                        # píxeles
ALTO_VENTANA = 900                        # píxeles
COLOR_FONDO = (0.85, 0.85, 0.85)          # RGB normalizado (gris claro)
CENTRO_CAMARA = (0.5, 4.5, 0.5)           # vector para centrar vista

# ===============================================================================
# CAJA 
# ===============================================================================
CAJA_CENTRO = (0.0, 5.25, 0.0)            # (x, y, z) centro de la caja
CAJA_LONGITUD_X = 10.5                    # extensión en eje X
CAJA_ALTURA_Y = 10.5                       # extensión en eje Y (altura)
CAJA_ANCHURA_Z = 10.5                     # extensión en eje Z

# ===============================================================================
# ESFERA 
# ===============================================================================
ESFERA_POS = (-4.0, -0.5, -4.0)             # (x, y, z) centro de la esfera 0-20
ESFERA_RADIO = 2.0                        # radio visual/físico

# ===============================================================================
# CILINDRO 
# ===============================================================================
CILINDRO_POS = (3.0, 0.0, -4)           # (x, y, z) centro del cilindro (se calcula la base internamente)
CILINDRO_RADIO = 1.0                      # radio del cilindro
CILINDRO_ALTURA = 2.0                     # altura (extensión en eje del cilindro)
CILINDRO_ORIENTACION = (0.0, 1.0, 0.5)    # vector unidad que define el eje del cilindro
CILINDRO_USAR = True                      # ¿usar cilindro en simulación?

# ==============================================================================
# OBJETO IMPORTADO 
# ==============================================================================
OBJ_LIST = [
    ("Obj/Conejo_x25_0_x2_0.obj", (0.75, -1.8, 0), (0,1,0), 0.0)
]

OBJ_DRAW_NORMALS = False      # trazar flechas de normales para cada triángulo
OBJ_DRAW_AABBS = False         # dibujar la caja envolvente AABB de cada OBJ
USAR_AABB = False              # activar/desactivar el uso de AABB en colisiones

OBJ_FIX_NORMALS = True       # corregir normales orientándolas hacia fuera (si es necesario)
OBJ_NORMAL_TOLERANCE = 0.0    # tolerancia para considerar una normal orientada hacia fuera

# ===============================================================================
# PARTÍCULAS 
# ===============================================================================
RADIO_PARTICULA = 0.05                 # radio visual/físico de cada partícula
SEPARACION_INICIAL = 0.118             # Δx real entre partículas al emitir  

# ===============================================================================
# EMISOR 
# ===============================================================================
EMISOR_CAPAS_RADIALES       = 20                    # número de círculos radiales por disco
EMISOR_NUM_CAPAS            = 20                    # número total de capas a emitir
EMISOR_INCLINACION_GRADOS   = -15.0                 # ángulo de inclinación (grados)
EMISOR_VELOCIDAD_INICIAL    = (0.0, -1.0, -0.0)     # velocidad inicial (vx, vy, vz)
EMISOR_DT_EMISION           = 0.03 #0.03            # tiempo entre emisiones (segundos)

EMISOR_DISTANCIA_SEPARACION = 5.0 * RADIO_PARTICULA  # distancia mínima para emitir nueva capa (coherente con Δx)
EMISOR_PASO_CAPA = EMISOR_DISTANCIA_SEPARACION      # separación entre capas en dirección de movimiento (coherente con Δx)


EMISOR_TIPO = "circular"
EMISOR_RECT_COLUMNAS = 20
EMISOR_RECT_FILAS = 20
EMISOR_RECT_INTERVALO = EMISOR_DT_EMISION

# ===============================================================================
# SPH (WCSPH: Weakly Compressible SPH)
# ===============================================================================
DENSIDAD_REPOSO = 1000.0                  # ρ0: densidad objetivo (agua ~1000 kg/m³)
H = 0.2         # h: radio de suavizado (soporte del kernel) 

# === Vecindad / soporte del kernel ===
KERNEL_SUPPORT_FACTOR = 1.25             # soporte kernel
R_SEARCH = KERNEL_SUPPORT_FACTOR * H     # radio de búsqueda de vecinas (m)
HASH_CELL_SIZE = R_SEARCH                # tamaño de celda para la malla hash (m)
C0 = 20.0                                # c0: velocidad de sonido artificial (rigidez EOS)
GAMMA_TAIT = 7.0                         # γ: exponente de Tait para ecuación de estado

VISCOSIDAD = 0.01                         # μ: viscosidad dinámica (disipación de energía)
EPS_XSPH = 0.03                  # ε: intensidad del suavizado XSPH
AMORTIGUACION_PRESION = 0.0              # amortiguación lineal de presión

# ===============================================================================
# LIMITADORES  
# ===============================================================================
ACELERACION_MAX = 400.0                   # clamp de aceleración (m/s²)
FUERZA_PAR_MAX = 1200.0                   # clamp de fuerza por par (N)

# ===============================================================================
# FUERZAS EXTERNAS
# ===============================================================================
GRAVEDAD = -9.81                         

# ===============================================================================
# COLISIONES (CCD, Detección Continua de Colisiones)
# ===============================================================================
RESTITUCION = 0.4 #0.15                        # e: coeficiente de elasticidad (0=inelástico, 1=elástico)
FRICCION_CINETICA =  0.02 #0.2                 # μ_k: fricción tangencial en colisión
DV_COL_MAX = 75.0 #50                         # límite máximo de cambio Δv por colisión
SLOP = 5e-4 #1e-3                              # separación pequeña para evitar re-contacto
MIN_TANFAC = 0.05                         # factor mínimo tangencial (evita frenado excesivo)
EPS_REPOSO = 0.005#0.02                         # umbral para "resting contact" (micro-rebotes)
V_MAX = 60.0                              # límite máximo de velocidad (seguridad)


# ===============================================================================
# INTEGRACIÓN TEMPORAL
# ===============================================================================
DT = 0.002     #0.0008                          # paso de tiempo principal (segundos)
SUBPASOS = 3                              # subpasos para CCD (mayor = más preciso pero lento)

# ===============================================================================
# Extras
# ===============================================================================
MAX_PARTICULAS = 200000                     # capacidad máxima total de partículas en la simulación
MAX_VECINAS = 200                          # número máximo de vecinas 

DEBUG_PARTICLES = False
DEBUG_FIRST_PARTICLE = True 