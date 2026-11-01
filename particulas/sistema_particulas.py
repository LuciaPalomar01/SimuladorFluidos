from __future__ import annotations  # Permite anotar tipos que aún no están definidos en tiempo de import.
from dataclasses import dataclass   # Para declarar clases de datos de forma simple.
import numpy as np                 


@dataclass
class SistemaParticulas:
    """Contenedor SoA (Structure of Arrays) de partículas.

    Cada partícula i está representada por:
    - posicion[i]   -> vector (x, y, z)
    - velocidad[i]  -> vector (vx, vy, vz)
    - fuerza[i]     -> vector (fx, fy, fz)
    - densidad[i]   -> escalar ρ_i (SPH)
    - masa[i]       -> escalar m_i
    - vecinas[i,k]  -> índice de la vecina k de i
    - n_vecinas[i]  -> número de vecinas reales de i
    """

    max_particulas: int                 # Capacidad máxima de partículas.
    max_vecinas: int                    # Máximo de vecinas almacenadas por partícula.
    tipo_float: any = np.float32        
    def __post_init__(self):

        # Convertimos a int por seguridad (evita problemas si llega como float).
        cantidad_particulas = int(self.max_particulas)   # Número máximo de partículas.
        cantidad_vecinas = int(self.max_vecinas)         # Número máximo de vecinas por partícula.

        # ---------------- Estado dinámico de cada partícula ----------------
        # Posición XYZ de cada partícula.
        self.posicion = np.zeros((cantidad_particulas, 3), dtype=self.tipo_float)
        # Velocidad XYZ de cada partícula.
        self.velocidad = np.zeros((cantidad_particulas, 3), dtype=self.tipo_float)
        # Fuerza total XYZ de cada partícula (se recalcula cada paso).
        self.fuerza = np.zeros((cantidad_particulas, 3), dtype=self.tipo_float)

        # ---------------- Propiedades físicas / SPH ----------------
        # Densidad SPH ρ_i de cada partícula.
        self.densidad = np.zeros((cantidad_particulas,), dtype=self.tipo_float)
        # Masa m_i de cada partícula.
        self.masa = np.zeros((cantidad_particulas,), dtype=self.tipo_float)

        # ---------------- Vecindad (neighbors) ----------------
        # Índices de vecinas (cada fila i tiene hasta max_vecinas índices).
        self.vecinas = np.zeros((cantidad_particulas, cantidad_vecinas), dtype=np.int32)
        # Distancia^2 asociada a cada vecina (para Top-K en el hash)
        self.dist2_vecinas = np.zeros((cantidad_particulas, cantidad_vecinas), dtype=np.float32)
        # Número real de vecinas para cada partícula i.
        self.n_vecinas = np.zeros((cantidad_particulas,), dtype=np.int32)

        # ---------------- Auxiliares numéricos ----------------
        # Corrección de velocidad XSPH: Δv_i (para suavizar velocidades).
        self.dv_xsph = np.zeros((cantidad_particulas, 3), dtype=self.tipo_float)

        # ---------------- Multifase ----------------
        # Índice de fase de cada partícula: 0 = fluido A, 1 = fluido B.
        # Determina el color en VPython y la densidad de reposo δ0_i.
        self.fase = np.zeros((cantidad_particulas,), dtype=np.int32)

        # ---------------- Control de partículas activas ----------------
        # Número de partículas realmente existentes/activas en el sistema.
        self.n_activas = 0

    def agregar_particulas(self, posiciones_nuevas: np.ndarray, velocidades_nuevas: np.ndarray, masa_valor: float) -> slice:

        # Número de partículas que intentamos añadir.
        n_nuevas = int(posiciones_nuevas.shape[0])

        # Índice inicial donde empezaremos a escribir.
        inicio = self.n_activas

        # Índice final, limitado por la capacidad máxima.
        fin = min(inicio + n_nuevas, self.max_particulas)

        # Número de partículas que realmente caben.
        n_caben = fin - inicio

        # Si no cabe ninguna, devolvemos un slice vacío.
        if n_caben <= 0:
            return slice(inicio, inicio)

        # Copiamos posiciones al rango [inicio:fin].
        self.posicion[inicio:fin, :] = posiciones_nuevas[:n_caben, :]
        # Copiamos velocidades al rango [inicio:fin].
        self.velocidad[inicio:fin, :] = velocidades_nuevas[:n_caben, :]
        # Asignamos la masa al rango [inicio:fin].
        self.masa[inicio:fin] = masa_valor

        # Actualizamos el contador de activas.
        self.n_activas = fin

        # Devolvemos el rango insertado.
        return slice(inicio, fin)

    def obtener_particula(self, indice: int):
        # Devuelve un objeto Particula que referencia a la partícula con índice dado.
        from .particula import Particula  
        if indice < 0 or indice >= self.n_activas:
            raise IndexError("Índice de partícula fuera de rango.")
        return Particula(self, indice)

    def __len__(self) -> int:
        #Número de partículas activas
        return self.n_activas