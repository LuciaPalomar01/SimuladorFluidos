import os
from struct import pack


# ─────────────────────────────────────────────────────────────────────────────
# RealFlow .bin
# ─────────────────────────────────────────────────────────────────────────────

def exportar(nombre_archivo, frame, sistema, radio_particula, presion_array=None):
    N    = sistema.n_activas
    path = nombre_archivo + str(frame).zfill(5) + '.bin'

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

    with open(path, 'wb') as f:
        _cabecera_bin(f, frame, N, radio_particula)

        pos  = sistema.posicion
        vel  = sistema.velocidad
        fza  = sistema.fuerza
        den  = sistema.densidad
        mas  = sistema.masa
        nvec = sistema.n_vecinas

        for i in range(N):
            # posición XYZ
            f.write(pack('fff', float(pos[i,0]), float(pos[i,1]), float(pos[i,2])))
            # velocidad XYZ
            f.write(pack('fff', float(vel[i,0]), float(vel[i,1]), float(vel[i,2])))
            # fuerza XYZ
            f.write(pack('fff', float(fza[i,0]), float(fza[i,1]), float(fza[i,2])))
            # vorticidad XYZ (version >= 9, no modelada)
            f.write(pack('fff', 0.0, 0.0, 0.0))
            # normal XYZ (version >= 3)
            f.write(pack('fff', 0.0, 1.0, 0.0))
            # número de vecinas (version >= 4)
            f.write(pack('i', int(nvec[i])))
            # vector textura UVW (version >= 5)
            f.write(pack('fff', 0.0, 0.0, 0.0))
            # info bits (version >= 5)
            f.write(pack('h', 0))
            # edad de la partícula
            f.write(pack('f', 0.0))
            # tiempo de aislamiento
            f.write(pack('f', 0.0))
            # viscosidad escalar (global en nuestro cfg, no por partícula)
            f.write(pack('f', 0.0))
            # densidad SPH real
            f.write(pack('f', float(den[i])))
            # presión (real si se pasa presion_array, 0 si no)
            p_val = float(presion_array[i]) if presion_array is not None else 0.0
            f.write(pack('f', p_val))
            # masa
            f.write(pack('f', float(mas[i])))
            # temperatura (no modelada)
            f.write(pack('f', 0.0))
            # ID de partícula
            f.write(pack('i', i))

        # terminador obligatorio
        f.write(pack('i', 0))
        f.write(pack('c', b'\x00'))
        f.write(pack('c', b'\x00'))


def _cabecera_bin(archivo, n_frame, num_particulas, radio_particula):
    """Cabecera del formato RealFlow .bin (versión 9)."""
    nombre = b'ExportadorRealFlow'

    archivo.write(pack('i', int('0xFABADA', 0)))   # magic number

    # nombre del fluido: exactamente 250 bytes
    archivo.write(nombre)
    archivo.write(b'\x00' * (250 - len(nombre)))

    archivo.write(pack('h', 9))      # versión
    archivo.write(pack('f', 1.0))    # escala de escena
    archivo.write(pack('i', 9))      # tipo de fluido (SPH Liquid)
    archivo.write(pack('f', 0.0))    # tiempo simulado
    archivo.write(pack('i', n_frame))
    archivo.write(pack('i', 30))     # FPS
    archivo.write(pack('l', num_particulas))
    archivo.write(pack('f', radio_particula))
    archivo.write(pack('fff', 0.0, 0.0, 0.0))   # presión  (max, min, media)
    archivo.write(pack('fff', 0.0, 0.0, 0.0))   # velocidad (max, min, media)
    archivo.write(pack('fff', 0.0, 0.0, 0.0))   # temperatura
    archivo.write(pack('fff', 0.0, 0.0, 0.0))   # posición emisor  (v>=7)
    archivo.write(pack('fff', 0.0, 0.0, 0.0))   # rotación emisor  (v>=7)
    archivo.write(pack('fff', 1.0, 1.0, 1.0))   # escala emisor    (v>=7)