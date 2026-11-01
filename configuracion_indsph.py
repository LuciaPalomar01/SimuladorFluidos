# ===============================================================================
# ESCENA
# ===============================================================================
TITULO_VENTANA  = "Simulación INDSPH"
ANCHO_VENTANA   = 1800
ALTO_VENTANA    = 900
COLOR_FONDO     = (0.85, 0.85, 0.85)
CENTRO_CAMARA   = (0.5, 5.5, 0.5)

# ===============================================================================
# GEOMETRÍA: CAJA
# ===============================================================================
CAJA_CENTRO = (0.0, 5.25, 0.0)            
CAJA_LONGITUD_X = 10.5                    
CAJA_ALTURA_Y = 10.5                      
CAJA_ANCHURA_Z = 10.5                     

# ===============================================================================
# GEOMETRÍA: ESFERA (obstáculo interior)
# ===============================================================================
ESFERA_POS   = (-4.0, -0.5, -4.0)
ESFERA_RADIO = 2.0

# ===============================================================================
# GEOMETRÍA: CILINDRO (opcional)
# ===============================================================================
CILINDRO_POS = (3.0, 0.0, -4)           
CILINDRO_RADIO = 1.0                      # radio 
CILINDRO_ALTURA = 2.0                     # altura 
CILINDRO_ORIENTACION = (0.0, 1.0, 0.5)    # vector unidad que define el eje del cilindro
CILINDRO_USAR = True                     

# ===============================================================================
# OBJ
# ===============================================================================
OBJ_LIST             = [
    ("Obj/Conejo_x25_0_x2_0.obj", (0.75, -1.8, 0), (0,1,0), 0.0)
    #("Obj/Conejo_x25_0.obj", (-1.75, -1.35, -1.0), (0,1,0), 90.0),
    #("Obj/Conejo_x25_0.obj", (1.75, -1.35, 1.5), (0,1,0), 0.0)
    ]
OBJ_DRAW_NORMALS     = False
OBJ_DRAW_AABBS       = False
USAR_AABB            = True  # activar/desactivar el uso de AABB en colisiones
OBJ_FIX_NORMALS      = True
OBJ_NORMAL_TOLERANCE = 0.0
OBJ_AUTO_FIX_NORMALS = True



# ===============================================================================
# PARTÍCULAS
# ===============================================================================
RADIO_PARTICULA    = 0.05
SEPARACION_INICIAL = 0.12

# ===============================================================================
# EMISOR
# ===============================================================================
EMISOR_CAPAS_RADIALES       = 20
EMISOR_NUM_CAPAS            = 20
EMISOR_INCLINACION_GRADOS   = -5.0
EMISOR_VELOCIDAD_INICIAL    = (0.0, -1.0, 0.0)
EMISOR_DT_EMISION           = 0.03
EMISOR_DISTANCIA_SEPARACION = 2.5 * RADIO_PARTICULA  # 0.125m > sep=0.12m → sin solapamiento
EMISOR_PASO_CAPA            = EMISOR_DISTANCIA_SEPARACION

EMISOR_TIPO = "circular"
EMISOR_RECT_COLUMNAS = 20
EMISOR_RECT_FILAS = 20
EMISOR_RECT_INTERVALO = 0.03

# ===============================================================================
# SPH
# ===============================================================================
DENSIDAD_REPOSO = 1000.0
H = 0.12 # H controla el radio efectivo del kernel cúbico y el número de vecinas.
VISCOSIDAD = 0.01


# Método de búsqueda de vecinas en INDSPH: "HASH" o "BRUTA"
VECINAS_METODO = "BRUTA"  # "HASH" o "BRUTA"

# El radio de búsqueda debe ser al menos el soporte del kernel.
KERNEL_SUPPORT_FACTOR = 2.0
R_SEARCH              = KERNEL_SUPPORT_FACTOR * H + 0.05
HASH_CELL_SIZE        = R_SEARCH + 0.1   # margen extra para la malla hash y evitar vecinos perdidos


# ===============================================================================
# FLUIDO B (segundo fluido — se activa poniendo FLUIDO_B_ACTIVO = True)
# ===============================================================================
# Wang et al. (2023) diseñan INDSPH precisamente para fluidos con distintas
# densidades. El fluido B puede ser aceite (ρ≈800), agua salada (ρ≈1025), etc.
# La densidad numérica de reposo δ0_i = 1/V0_i = ρ0_i/masa_i depende de
# la densidad de reposo de cada fase, no de una global — esto es automático
# porque masa_i = ρ0_i · sep³ varía por fase.
FLUIDO_B_ACTIVO         = False
FLUIDO_B_DENSIDAD       = 800.0    

# Posición del segundo emisor
FLUIDO_B_EMISOR_POS     = (1.00, 4.75, 2)  
FLUIDO_B_INCLINACION_GRADOS = -5.0
FLUIDO_B_VELOCIDAD      = (0.0, -1.0, 0.0)
FLUIDO_B_CAPAS_RADIALES = 10
FLUIDO_B_NUM_CAPAS      = 15
FLUIDO_B_VISCOSIDAD     = 0.09 #0.15  

# ===============================================================================
# INDSPH 
# ===============================================================================
INDSPH_ETA      = 0.01    # 0.5% — menor error de compresión en el divergence solver
INDSPH_MIN_ITER = 2        # mínimo divergence solver (3 garantiza propagación de presión)
INDSPH_MAX_ITER = 30       # techo de seguridad divergence solver

# ===============================================================================
# FÍSICA Y LIMITADORES
# ===============================================================================
GRAVEDAD        = -9.81
ACELERACION_MAX = 500.0   
FUERZA_PAR_MAX  = 500.0
V_MAX           = 15.0

# ===============================================================================
# COLISIONES CCD
# ===============================================================================
RESTITUCION       = 0.15
FRICCION_CINETICA = 0.02
DV_COL_MAX        = 50.0
SLOP              = 5e-4
MIN_TANFAC        = 0.05
EPS_REPOSO        = 0.02

# ===============================================================================
# INTEGRACIÓN TEMPORAL
# ===============================================================================
DT       = 0.002
SUBPASOS = 1

# ===============================================================================
# SISTEMA
# ===============================================================================
MAX_PARTICULAS = 200000
MAX_VECINAS    = 400   

DEBUG_PARTICLES      = False
DEBUG_FIRST_PARTICLE = True