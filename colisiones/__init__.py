"""colisiones: módulo de detección y respuesta de colisiones (CCD).

Proporciona:
- ccd.integrar_ccd: colisiones contra caja + esfera (combinado)
- ccd_caja.integrar_ccd_caja: colisiones solo contra caja
- ccd_esfera.integrar_ccd_esfera: colisiones solo contra esfera
- ccd_cilindro.integrar_ccd_cilindro: colisiones solo contra cilindro

Filosofía:
- Cada geometría (caja, esfera, cilindro, etc.) tiene su módulo INDEPENDIENTE
- El orquestador (ccd.py) permite combinarlas secuencialmente sin duplicación
- Es fácil agregar nuevas geometrías creando nuevos módulos
"""

from .ccd import integrar_ccd
from .ccd_obj import preparar_arrays_obj, integrar_ccd_obj
from .ccd_caja import integrar_ccd_caja
from .ccd_esfera import integrar_ccd_esfera
from .ccd_cilindro import integrar_ccd_cilindro

# primitivos simples que se exportan solo si alguien los necesita (p.ej. geometrias)
from .primitivas import Cilindro
from .objetos_colision import inicializar_objetos_colision
from .impulso_colision import impulso_colision
from .colisiones_OBJ import (
    limpiar_datos_colision_obj,
    registrar_malla_obj,
    obtener_datos_colision_obj,
    estudiar_colision_obj_particula,
    orientar_normales_hacia_fuera,

)

__all__ = [
    'integrar_ccd',              # Combinado (caja + esfera + cilindro + ...)
    'preparar_arrays_obj',       # Prepara arrays Numba desde _OBJ_COLLISION_DATA
    'integrar_ccd_obj',          # Colisiones OBJ en Numba paralelo
    'integrar_ccd_caja',         # Solo caja
    'integrar_ccd_esfera',       # Solo esfera
    'integrar_ccd_cilindro',     # Solo cilindro
    'Cilindro',
    'inicializar_objetos_colision',
    'impulso_colision',
    'limpiar_datos_colision_obj',
    'registrar_malla_obj',
    'obtener_datos_colision_obj',
    'estudiar_colision_obj_particula',
    'orientar_normales_hacia_fuera',
    'invertir_normales',
]
