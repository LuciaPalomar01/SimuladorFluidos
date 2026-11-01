from vpython import scene, color, vector

def configurar_pantalla(cfg):
    scene.title = cfg.TITULO_VENTANA
    scene.width = cfg.ANCHO_VENTANA
    scene.height = cfg.ALTO_VENTANA
    scene.background = color.gray(cfg.COLOR_FONDO[0])
    scene.center = vector(*cfg.CENTRO_CAMARA)
   