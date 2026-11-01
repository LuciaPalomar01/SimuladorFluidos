from dataclasses import dataclass, field
from enum import Enum


class TipoObjeto(Enum):
    #Enumeración de tipos geométricos utilizados en el gestor de colisiones.
    CUBO = "cubo"
    ESFERA = "esfera"
    CILINDRO = "cilindro"
    OBJ = "obj"  


@dataclass
class Caja:
    x0: float; x1: float
    y0: float; y1: float
    z0: float; z1: float
    tipo: TipoObjeto = field(init=False, default=TipoObjeto.CUBO)


@dataclass
class Esfera:
    cx: float; cy: float; cz: float # c hace referencia al centro de la esfera
    radio: float
    tipo: TipoObjeto = field(init=False, default=TipoObjeto.ESFERA)
    

@dataclass
class Cilindro:
    cx: float; cy0: float; cz: float
    radio: float
    altura: float
    eje: tuple = (0.0, 1.0, 0.0) # eje orientación del cilindro (por defecto, vertical)
    tipo: TipoObjeto = field(init=False, default=TipoObjeto.CILINDRO)


@dataclass
class Obj:
    datos: object
    tipo: TipoObjeto = field(init=False, default=TipoObjeto.OBJ)
