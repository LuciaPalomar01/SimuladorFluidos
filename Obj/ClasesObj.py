import math


class Vector3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __repr__(self):
        return f"Vector3({self.x}, {self.y}, {self.z})"

    def __add__(self, otro):
        return Vector3(self.x + otro.x, self.y + otro.y, self.z + otro.z)

    def __sub__(self, otro):
        return Vector3(self.x - otro.x, self.y - otro.y, self.z - otro.z)

    def __mul__(self, escalar):
        return Vector3(self.x * escalar, self.y * escalar, self.z * escalar)

    def __rmul__(self, escalar):
        return self.__mul__(escalar)

    def __truediv__(self, escalar):
        if escalar == 0:
            raise ZeroDivisionError("No se puede dividir entre cero")
        return Vector3(self.x / escalar, self.y / escalar, self.z / escalar)

    def producto_punto(self, otro):
        return self.x * otro.x + self.y * otro.y + self.z * otro.z

    def producto_cruz(self, otro):
        return Vector3(
            self.y * otro.z - self.z * otro.y,
            self.z * otro.x - self.x * otro.z,
            self.x * otro.y - self.y * otro.x
        )

    def norma(self):
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def normalizado(self):
        n = self.norma()
        if n == 0:
            return Vector3(0.0, 0.0, 0.0)
        return self / n

    def como_tupla(self):
        return (self.x, self.y, self.z)


class Triangulo:
    def __init__(self, i0, i1, i2):
        self.i0 = int(i0)
        self.i1 = int(i1)
        self.i2 = int(i2)

    def __repr__(self):
        return f"Triangulo({self.i0}, {self.i1}, {self.i2})"

    def obtener_vertices(self, vertices):
        return (
            vertices[self.i0],
            vertices[self.i1],
            vertices[self.i2]
        )

    def calcular_normal(self, vertices):
        a, b, c = self.obtener_vertices(vertices)
        ab = b - a
        ac = c - a
        return ab.producto_cruz(ac).normalizado()


class Malla:
    def __init__(self, vertices=None, triangulos=None):
        self.vertices = vertices if vertices is not None else []
        self.triangulos = triangulos if triangulos is not None else []
        self.normales_caras = []
        self.recalcular_normales()

    def __repr__(self):
        return f"Malla(vertices={len(self.vertices)}, triangulos={len(self.triangulos)})"

    def recalcular_normales(self):
        self.normales_caras = [
            triangulo.calcular_normal(self.vertices)
            for triangulo in self.triangulos
        ]

    @staticmethod
    def cargar_obj(ruta):
        vertices = []
        triangulos = []

        with open(ruta, "r", encoding="utf-8") as archivo:
            for linea in archivo:
                linea = linea.strip()

                if not linea or linea.startswith("#"):
                    continue

                # Vértices
                if linea.startswith("v "):
                    partes = linea.split()
                    x, y, z = map(float, partes[1:4])
                    vertices.append(Vector3(x, y, z))

                # Caras
                elif linea.startswith("f "):
                    partes = linea.split()[1:]
                    indices = []

                    for parte in partes:
                        # soporta:
                        # f 1 2 3
                        # f 1/1 2/2 3/3
                        # f 1//1 2//1 3//1
                        # f 1/1/1 2/2/1 3/3/1
                        indice_texto = parte.split("/")[0]
                        indice = int(indice_texto)

                        # OBJ usa índices desde 1
                        if indice > 0:
                            indice_python = indice - 1
                        else:
                            # soporte para índices negativos
                            indice_python = len(vertices) + indice

                        indices.append(indice_python)

                    # Si la cara tiene más de 3 vértices, se triangula en abanico
                    for i in range(1, len(indices) - 1):
                        triangulos.append(
                            Triangulo(
                                indices[0],
                                indices[i],
                                indices[i + 1]
                            )
                        )

        return Malla(vertices, triangulos)