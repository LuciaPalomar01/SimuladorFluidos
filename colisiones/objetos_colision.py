"""Inicialización de objetos geométricos usados en la simulación.

El objetivo es mantener `main.py` ligero separando la creación de las
primitivas (caja, esfera, cilindro, etc.) en un módulo independiente.

La función pública devuelve la lista de objetos que luego emplea
`GeterColisiones` para detectar/solucionar impactos. También puede devolver
las instancias individuales si el llamador desea acceder a ellas por separado.

Este módulo no depende de VPython (no dibuja nada), solo crea las estructuras
geométricas que representan los obstáculos.
"""

from typing import Sequence, Tuple

from .primitivas import Caja as Cubo, Esfera  # importar directamente de primitiva


def inicializar_objetos_colision(lim_x0: float, lim_x1: float, lim_y0: float, lim_y1: float, lim_z0: float, lim_z1: float, esfera_pos: Sequence[float], radio_esfera: float,) -> Tuple[list, Cubo, Esfera]:

    caja_obj = Cubo(lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1)
    cx, cy, cz = esfera_pos
    esfera_obj = Esfera(cx, cy, cz, radio_esfera)
    return [caja_obj, esfera_obj], caja_obj, esfera_obj
