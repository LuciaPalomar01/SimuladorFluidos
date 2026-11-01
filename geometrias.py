"""Creación y dibujo de las primitivas geométricas de la escena.

Exporta funciones para generar la caja del recinto y la esfera obstáculo.
Devuelve además los parámetros geométricos (límites) y la lista de objetos
de colisión que empleará el gestor CCD.
"""
import os
import math

from vpython import mag, vector, curve, sphere, cylinder, color, triangle, vertex
from colisiones import inicializar_objetos_colision, Cilindro
from colisiones.colisiones_OBJ import (
    limpiar_datos_colision_obj,
    registrar_malla_obj,
    obtener_datos_colision_obj,
    comprobar_orientacion_normales,
    orientar_normales_hacia_fuera,
)


def construir_lista_obj_cfg(cfg):
    objs_to_draw = []

    if hasattr(cfg, 'OBJ_PATH') and cfg.OBJ_PATH:
        objs_to_draw.append({
            'path': cfg.OBJ_PATH,
            'pos': getattr(cfg, 'OBJ_POS', (0, 0, 0)),
            'axis': getattr(cfg, 'OBJ_ROT_AXIS', (0, 1, 0)),
            'angle': getattr(cfg, 'OBJ_ROT_ANGLE', 0.0),
        })

    if hasattr(cfg, 'OBJ_LIST') and cfg.OBJ_LIST:
        for entry in cfg.OBJ_LIST:
            if isinstance(entry, dict):
                objs_to_draw.append(entry.copy())
            elif isinstance(entry, (list, tuple)):
                path = entry[0]
                pos = entry[1] if len(entry) > 1 else (0, 0, 0)
                axis = entry[2] if len(entry) > 2 else (0, 1, 0)
                angle = entry[3] if len(entry) > 3 else 0.0
                objs_to_draw.append({
                    'path': path,
                    'pos': pos,
                    'axis': axis,
                    'angle': angle,
                })

    return objs_to_draw


def resolver_ruta_obj(ruta_obj):
    """Resuelve ruta absoluta para un fichero OBJ.

    Si se proporciona una ruta relativa, se interpreta respecto al directorio
    del paquete `proyecto_HashBien` (es decir, el mismo directorio donde está
    este módulo). Anteriormente se usaba el padre de ese directorio, lo cual
    colocaba los OBJ bajo la raíz del workspace y provocaba errores al no
    encontrar los ficheros cuando estaban en ``proyecto_HashBien/Obj``.
    """
    if os.path.isabs(ruta_obj):
        return ruta_obj
    paquete_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(paquete_dir, ruta_obj)



def dibujar_caja_alambre(centro, lx, ly, lz):
    """Dibuja la caja como aristas utilizando curvas simples."""
    c = centro
    hx, hy, hz = lx * 0.5, ly * 0.5, lz * 0.5

    esquinas = [
        (c.x-hx, c.y-hy, c.z-hz), (c.x+hx, c.y-hy, c.z-hz),
        (c.x-hx, c.y+hy, c.z-hz), (c.x+hx, c.y+hy, c.z-hz),
        (c.x-hx, c.y-hy, c.z+hz), (c.x+hx, c.y-hy, c.z+hz),
        (c.x-hx, c.y+hy, c.z+hz), (c.x+hx, c.y+hy, c.z+hz),
    ]

    aristas = [(0,1),(0,2),(1,3),(2,3),
               (4,5),(4,6),(5,7),(6,7),
               (0,4),(1,5),(2,6),(3,7)]

    for a, b in aristas:
        curve(pos=[vector(*esquinas[a]), vector(*esquinas[b])],
              radius=0.01, color=color.gray(0.4))


def _xyz(p):
    """Devuelve (x, y, z) para VPython vector, tupla/lista o array."""
    if hasattr(p, 'x'):
        return float(p.x), float(p.y), float(p.z)
    return float(p[0]), float(p[1]), float(p[2])


def dibujar_aabb_obj(aabb_min, aabb_max, color_linea=color.cyan, radio=0.01):
    """Dibuja el AABB de una malla OBJ como alambre."""
    xmin, ymin, zmin = _xyz(aabb_min)
    xmax, ymax, zmax = _xyz(aabb_max)

    esquinas = [
        vector(xmin, ymin, zmin), vector(xmax, ymin, zmin),
        vector(xmin, ymax, zmin), vector(xmax, ymax, zmin),
        vector(xmin, ymin, zmax), vector(xmax, ymin, zmax),
        vector(xmin, ymax, zmax), vector(xmax, ymax, zmax),
    ]

    aristas = [
        (0, 1), (0, 2), (1, 3), (2, 3),
        (4, 5), (4, 6), (5, 7), (6, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]

    for a, b in aristas:
        curve(pos=[esquinas[a], esquinas[b]], radius=radio, color=color_linea)


def dibujar_aabb_esfera(centro, radio_esfera, color_linea=color.green, radio=0.01):
    """Dibuja la AABB de una esfera como alambre."""
    c = centro
    r = float(radio_esfera)
    aabb_min = vector(c.x - r, c.y - r, c.z - r)
    aabb_max = vector(c.x + r, c.y + r, c.z + r)
    dibujar_aabb_obj(aabb_min, aabb_max, color_linea=color_linea, radio=radio)


def dibujar_aabb_cilindro(base, eje_unitario, altura, radio_cilindro, color_linea=color.orange, radio=0.01):
    """Dibuja la AABB de un cilindro orientado arbitrariamente."""
    apex = base + eje_unitario * altura
    xmin = min(base.x, apex.x) - radio_cilindro
    xmax = max(base.x, apex.x) + radio_cilindro
    ymin = min(base.y, apex.y) - radio_cilindro
    ymax = max(base.y, apex.y) + radio_cilindro
    zmin = min(base.z, apex.z) - radio_cilindro
    zmax = max(base.z, apex.z) + radio_cilindro

    dibujar_aabb_obj(
        vector(xmin, ymin, zmin),
        vector(xmax, ymax, zmax),
        color_linea=color_linea,
        radio=radio,
    )


def crear_geometrias(cfg):
    """Construye y dibuja la caja, esfera (y opcionalmente cilindro) de la simulación.

    Retorna un tuple con:
        lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
        pos_esfera (vector), radio_esfera (float),
        objetos_col (lista), caja_obj, esfera_obj,
        cyl_pos (vector|None), cyl_radio (float), cyl_altura (float)
    """
    # leer opciones de normalización desde configuración
    draw_normals = getattr(cfg, 'OBJ_DRAW_NORMALS', False)
    draw_aabbs = getattr(cfg, 'OBJ_DRAW_AABBS', False)
    normal_tolerance = getattr(cfg, 'OBJ_NORMAL_TOLERANCE', 0.0)
    auto_fix_normals = getattr(cfg, 'OBJ_AUTO_FIX_NORMALS', True)

    # caja
    centro_caja = vector(*cfg.CAJA_CENTRO)
    lx = cfg.CAJA_LONGITUD_X
    ly = cfg.CAJA_ALTURA_Y
    lz = cfg.CAJA_ANCHURA_Z
    dibujar_caja_alambre(centro_caja, lx, ly, lz)

    lim_x0 = centro_caja.x - lx*0.5
    lim_x1 = centro_caja.x + lx*0.5
    lim_y0 = centro_caja.y - ly*0.5
    lim_y1 = centro_caja.y + ly*0.5
    lim_z0 = centro_caja.z - lz*0.5
    lim_z1 = centro_caja.z + lz*0.5

    # esfera interior
    pos_esfera = vector(*cfg.ESFERA_POS)
    radio_esfera = cfg.ESFERA_RADIO
    sphere(pos=pos_esfera, radius=radio_esfera,
           color=color.green, opacity=0.35)

    if draw_aabbs:
        dibujar_aabb_esfera(pos_esfera, radio_esfera)


    objetos_col, caja_obj, esfera_obj = inicializar_objetos_colision(
        lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
        (pos_esfera.x, pos_esfera.y, pos_esfera.z), radio_esfera
    )

    # cilindro opcional
    cyl_pos = None          # centro del cilindro según la configuración
    cyl_eje = None          # eje unitario del cilindro
    cyl_radio = 0.0
    cyl_altura = 0.0
    if getattr(cfg, 'CILINDRO_USAR', False):
        # leer parámetros del config
        centro = vector(*cfg.CILINDRO_POS)
        eje = vector(*cfg.CILINDRO_ORIENTACION)
        # normalizar el eje (VPython no lo hace automáticamente)
        eje_mag = mag(eje)
        if eje_mag > 1e-12:
            eje = eje / eje_mag
        else:
            eje = vector(0,1,0)
        cyl_eje = eje
        cyl_radio = cfg.CILINDRO_RADIO
        cyl_altura = cfg.CILINDRO_ALTURA
        # calcular posición de la base (punto inferior) de la primitiva
        base = centro - eje * (cyl_altura * 0.5)
        cyl_pos = base
        # dibujar el cilindro con orientación arbitraria
        cylinder(pos=base, axis=eje * cyl_altura,
                 radius=cyl_radio, color=color.orange, opacity=0.35)
        if draw_aabbs:
            dibujar_aabb_cilindro(base, eje, cyl_altura, cyl_radio)
        # añadir objeto de colisión (aún se guarda centro + radio/altura)
        objetos_col.append(Cilindro(centro.x, centro.y, centro.z,
                                    cyl_radio, cyl_altura,
                                    (eje.x, eje.y, eje.z)))


    # OBJ: dibujo en geometrias + registro de datos de colision en colisiones_OBJ
    limpiar_datos_colision_obj()
    objs_to_draw = construir_lista_obj_cfg(cfg)

    if objs_to_draw:
        from Obj.ClasesObj import Malla

    for objcfg in objs_to_draw:
        try:
            ruta_rel = objcfg['path']
            ruta_obj = resolver_ruta_obj(ruta_rel)

            if not os.path.exists(ruta_obj):
                raise FileNotFoundError(ruta_obj)

            malla = Malla.cargar_obj(ruta_obj)
            #print(f"OBJ cargado: {len(malla.vertices)} vertices, {len(malla.triangulos)} triangulos")

            obj_offset = vector(*objcfg.get('pos', (0, 0, 0)))
            obj_axis = vector(*objcfg.get('axis', (0, 1, 0)))
            obj_angle = float(objcfg.get('angle', 0.0))
            # VPython rotate() espera radianes. Si el ángulo parece estar en
            # grados (>2π), convertir igual que hace _angulo_a_radianes en colisiones_OBJ.
            obj_angle_rad = math.radians(obj_angle) if abs(obj_angle) > (2*math.pi + 1e-9) else obj_angle
            #if obj_angle != 0.0:
                #print(f"OBJ rotacion: angulo={obj_angle}, eje={obj_axis}")

            # Dibujo VPython (responsabilidad de geometrias)
            for v in malla.vertices:
                pv = vector(v.x, v.y, v.z)
                if obj_angle != 0.0:
                    pv = pv.rotate(angle=obj_angle_rad, axis=obj_axis)
                pv += obj_offset
                #configuración para visualizar vértices (opcional, para depuración, se puede borrar)
                sphere(pos=pv, radius=0.02, color=color.black)

            # dibujar caras como triángulos rellenos (opcional, para mejor visualización, se puede cambiar a wireframe si se prefiere)
            for tri in malla.triangulos:
                va, vb, vc = tri.obtener_vertices(malla.vertices)
                pts = []
                for vert in (va, vb, vc):
                    pv = vector(vert.x, vert.y, vert.z)
                    if obj_angle != 0.0:
                        pv = pv.rotate(angle=obj_angle_rad, axis=obj_axis)
                    pv += obj_offset
                    pts.append(pv)
                # dibujar zona rellena semitransparente
                triangle(vs=[
                    vertex(pos=pts[0], color=color.black, opacity=0.3),
                    vertex(pos=pts[1], color=color.black, opacity=0.3),
                    vertex(pos=pts[2], color=color.black, opacity=0.3),
                ])
                # opcionalmente, mantener contorno si se desea:
                curve(pos=[pts[0], pts[1]], color=color.black)
                curve(pos=[pts[1], pts[2]], color=color.black)
                curve(pos=[pts[2], pts[0]], color=color.black)


            # Registro para estudio de colisiones (sin dibujar dentro de colisiones_OBJ)
            resumen = registrar_malla_obj(
                path=ruta_rel,
                malla=malla,
                pos=objcfg.get('pos', (0, 0, 0)),
                axis=objcfg.get('axis', (0, 1, 0)),
                angle=objcfg.get('angle', 0.0),
            )

            if draw_aabbs:
                dibujar_aabb_obj(resumen['aabb_min'], resumen['aabb_max'])

            # después de registrar la malla, forzar orientación y dibujar normales
            try:
                idx = len(obtener_datos_colision_obj()) - 1
                if idx >= 0:
                    # corregir sólo si la configuración lo exige
                    if auto_fix_normals:
                        #print(f"Orientando normales hacia fuera para obj #{idx}")
                        # Pasamos el centro de la caja como referencia para mallas planas/abiertas
                        sc = (float(centro_caja.x), float(centro_caja.y), float(centro_caja.z))
                        orientar_normales_hacia_fuera(idx,
                                                      tolerance=normal_tolerance,
                                                      scene_centre=sc)

                    # dibujo opcional de flechas según configuración
                    if draw_normals:
                        #print(f"Dibujando normales para obj #{idx}")
                        sc = (float(centro_caja.x), float(centro_caja.y), float(centro_caja.z))
                        comprobar_orientacion_normales(idx,
                                                       tolerance=normal_tolerance,
                                                       draw=True,
                                                       fix=False,
                                                       scene_centre=sc)
                   
            except Exception as _e:
                # no bloquear el dibujo si algo sale mal
                print(f"Aviso: no se pudo orientar/dibujar normales: {_e}")

            #print(
            #    "OBJ listo para colision: "
            #    f"triangulos={resumen['triangle_count']}, "
            #    f"aabb_min={resumen['aabb_min']}, aabb_max={resumen['aabb_max']}"
            #)
        except Exception as e:
            print(f"Error al cargar/dibujar OBJ {objcfg.get('path')}: {e}")

    return (lim_x0, lim_x1, lim_y0, lim_y1, lim_z0, lim_z1,
            pos_esfera, radio_esfera,
            objetos_col, caja_obj, esfera_obj,
            cyl_pos, cyl_radio, cyl_altura, cyl_eje)
