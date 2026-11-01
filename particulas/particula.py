class Particula:

    __slots__ = ("sistema", "i")  # Evita __dict__ (menos memoria, más ligero).

    def __init__(self, sistema, indice: int):
        self.sistema = sistema        # Referencia al SistemaParticulas (donde viven los arrays).
        self.i = int(indice)          # Índice de esta partícula en los arrays.

    # ---------------- Posición ----------------
    @property
    def posicion(self):
        # Devuelve una vista (shape (3,)) de la posición en el array global.
        return self.sistema.posicion[self.i]

    @posicion.setter
    def posicion(self, valor):
        # Escribe directamente en el array global (sin copias).
        self.sistema.posicion[self.i, :] = valor

    # ---------------- Velocidad ----------------
    @property
    def velocidad(self):
        # Devuelve una vista (3,) de la velocidad en el array global.
        return self.sistema.velocidad[self.i]

    @velocidad.setter
    def velocidad(self, valor):
        # Actualiza directamente la velocidad en el array global.
        self.sistema.velocidad[self.i, :] = valor

    # ---------------- Fuerza ----------------
    @property
    def fuerza(self):
        # Devuelve una vista (3,) de la fuerza en el array global.
        return self.sistema.fuerza[self.i]

    @fuerza.setter
    def fuerza(self, valor):
        # Actualiza directamente la fuerza en el array global.
        self.sistema.fuerza[self.i, :] = valor

    # ---------------- Densidad ----------------
    @property
    def densidad(self) -> float:
        # Lee la densidad escalar de esta partícula.
        return float(self.sistema.densidad[self.i])

    @densidad.setter
    def densidad(self, valor: float):
        # Escribe la densidad escalar de esta partícula.
        self.sistema.densidad[self.i] = valor

    # ---------------- Masa ----------------
    @property
    def masa(self) -> float:
        # Lee la masa escalar de esta partícula.
        return float(self.sistema.masa[self.i])

    @masa.setter
    def masa(self, valor: float):
        # Escribe la masa escalar de esta partícula.
        self.sistema.masa[self.i] = valor
