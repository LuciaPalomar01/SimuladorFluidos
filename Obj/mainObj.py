"""Pequeño programa de prueba para cargar y visualizar un archivo OBJ.

Este "main" se sitúa dentro de la carpeta `Obj` y se puede ejecutar como:

    python Obj/main.py

Mostrará por consola los vértices, triángulos y normales calculadas, y
tratara de dibujar la malla usando matplotlib si está disponible.
"""

import os
import sys

# asegurarse de que el paquete actual está en el path
# (normalmente no es necesario cuando se ejecuta desde la carpeta padre)
sys.path.append(os.path.dirname(__file__))

from ClasesObj import Malla


def main():
    carpeta = os.path.dirname(__file__)
    ruta_obj = os.path.join(carpeta, "simple_3Triangulos.obj")

    print(f"Cargando OBJ desde: {ruta_obj}")
    malla = Malla.cargar_obj(ruta_obj)

    print("\n--- Datos de la malla ---")
    print(f"Número de vértices: {len(malla.vertices)}")
    for i, v in enumerate(malla.vertices):
        print(f"  {i}: {v}")

    print(f"\nNúmero de triángulos: {len(malla.triangulos)}")
    for i, t in enumerate(malla.triangulos):
        verts = t.obtener_vertices(malla.vertices)
        print(f"  {i}: {t} -> {verts}")

    print("\nNormales de las caras:")
    for i, n in enumerate(malla.normales_caras):
        print(f"  {i}: {n}")

    # intentar visualización con matplotlib si está instalado
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 unused

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        xs = [v.x for v in malla.vertices]
        ys = [v.y for v in malla.vertices]
        zs = [v.z for v in malla.vertices]
        ax.scatter(xs, ys, zs, color='r', s=50)

        for tri in malla.triangulos:
            verts = tri.obtener_vertices(malla.vertices)
            x_t = [v.x for v in verts] + [verts[0].x]
            y_t = [v.y for v in verts] + [verts[0].y]
            z_t = [v.z for v in verts] + [verts[0].z]
            ax.plot(x_t, y_t, z_t, color='b')

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        plt.title('Visualización de malla OBJ')
        plt.show()
    except ImportError:
        print("matplotlib no está instalado; visualización omitida")

    # si vpython está instalado, abrir vista en navegador similar al main
    try:
        from vpython import canvas, triangle, vertex, color, vector, sphere

        print("Lanzando visualización con VPython en el navegador...")
        scene = canvas(title='Malla OBJ', width=800, height=600)
        # dibujar vértices como pequeñas esferas
        for v in malla.vertices:
            sphere(pos=vector(v.x, v.y, v.z), radius=0.02, color=color.red)

        # dibujar triángulos
        for tri in malla.triangulos:
            va, vb, vc = tri.obtener_vertices(malla.vertices)
            triangle(vs=[
                vertex(pos=vector(va.x, va.y, va.z), color=color.cyan),
                vertex(pos=vector(vb.x, vb.y, vb.z), color=color.cyan),
                vertex(pos=vector(vc.x, vc.y, vc.z), color=color.cyan),
            ])
        # la escena permanecerá abierta hasta que el usuario la cierre
    except ImportError:
        print("vpython no está instalado; omitiendo visualización 3D en el navegador")


if __name__ == "__main__":
    main()
