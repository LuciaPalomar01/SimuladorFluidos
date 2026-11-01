

import numpy as np
import math


class EmisorCircular:

    def __init__(self, **kwargs):
        # Parámetros principales
        capas_radiales = kwargs.pop('capas_radiales', kwargs.pop('num_capas_radiales', 8))
        numero_capas = kwargs.pop('numero_capas', kwargs.pop('n_layers', 30))
        separacion = kwargs.pop('separacion', 0.18)
        centro_base = kwargs.pop('centro_base', kwargs.pop('base_center', (0.0, 0.0, 0.0)))
        inclinacion_grados = kwargs.pop('inclinacion_grados', kwargs.pop('tilt_deg', 0.0))
        velocidad_inicial = kwargs.pop('velocidad_inicial', kwargs.pop('v_inicial', (0.0, 0.0, 0.0)))
        
        # Parámetro de control: distancia mínima para emitir nueva capa 
        distancia_separacion = kwargs.pop('distancia_separacion', 1.0)
        
        # Parámetros antiguos (ahora ignorados)
        kwargs.pop('emit_dt', None)
        kwargs.pop('delta_t_emision', None)
        kwargs.pop('layer_step', None)
        kwargs.pop('paso_capa', None)
        
        # Si quedan kwargs sin consumir, es un error de escritura en el main.
        if len(kwargs) != 0:
            raise TypeError(f'Parámetros no reconocidos en EmisorCircular: {list(kwargs.keys())}')

        self.radial_rings = int(capas_radiales)
        self.num_layers = int(numero_capas)
        self.spacing = float(separacion)
        self.base_center = np.array(centro_base, dtype=np.float32)
        self.tilt_degrees = float(inclinacion_grados)
        self.initial_velocity = np.array(velocidad_inicial, dtype=np.float32)
        self.distance_threshold = float(distancia_separacion)  # ← CAMBIO: distancia en lugar de tiempo

        self._layers_emitted = 0
        # Seguimiento de la última capa emitida (índices en los arrays globales)
        self._last_layer_start = -1
        self._last_layer_count = 0
        # Fallback temporal (por si aún no hay capa válida)
        self._last_emit_time = -1e9

        # Precalcular puntos del disco en coordenadas locales
        self._local_points = self._generar_disco_local(self.radial_rings, self.spacing)

        # Precalcular matriz de rotación que orienta el eje (inclinación)
        self._rotation_matrix = self._rotacion_alrededor_z(math.radians(self.tilt_degrees))

        # Dirección del eje tras inclinación (aplicada a (0,1,0))
        axis = self._rotation_matrix @ np.array([0.0, 1.0, 0.0], dtype=np.float32)
        # Asegurarnos de que el eje apunta en el mismo hemisferio que la
        # velocidad inicial para que la proyección sea positiva cuando las
        # partículas se alejan.  Si la velocidad es nula, se conserva el eje tal
        # como está; en ese caso el cálculo de distancia no importa demasiado.
        if np.dot(axis, self.initial_velocity) < 0.0:
            axis = -axis
        # Normalizamos por si acaso
        n = float(np.linalg.norm(axis))
        self._axis_unit = axis / n if n > 1e-12 else axis

    def terminado(self) -> bool:
        return self._layers_emitted >= self.num_layers

    def emitir(self, sim_time, pos, vel, masa, masa_val, N_active, MAXP, y_step=0.0):
        if self.terminado():
            return N_active, 0

        # Primera capa: emitir inmediatamente
        if self._layers_emitted == 0:
            emit_now = True
            self._last_emit_time = float(sim_time)
        else:
            # Capas posteriores: emitir cuando la ÚLTIMA capa emitida se haya alejado lo suficiente en la dirección del eje (distancia real, no estimada por v0*dt).
            emit_now = False

            if self._last_layer_start >= 0 and self._last_layer_count > 0:
                a = int(self._last_layer_start)
                b = int(self._last_layer_start + self._last_layer_count)
                if b <= N_active:
                    # Centroide actual de la última capa (en el estado dinámico)
                    centroide = np.mean(pos[a:b], axis=0)
                    # Distancia recorrida proyectada sobre el eje del emisor.  El eje
                    # puede apuntar hacia arriba por defecto, mientras que la velocidad
                    # suele ser hacia abajo, de modo que `dist_eje` será negativo y la
                    # comparación nunca se cumple.  Usamos `abs` para ignorar el signo
                    # (o alternativamente podríamos girar el eje 180° en el constructor).
                    dist_eje = float(np.dot(centroide - self.base_center, self._axis_unit))
                    emit_now = abs(dist_eje) >= self.distance_threshold

            # Fallback: si por alguna razón no tenemos capa válida, usar tiempo
            if not emit_now:
                time_elapsed = float(sim_time - self._last_emit_time)
                emit_now = time_elapsed >= 0.1

            if emit_now:
                self._last_emit_time = float(sim_time)

        if not emit_now:
            return N_active, 0

        # Determinar cuántas partículas caben
        available_slots = int(MAXP - N_active)
        if available_slots <= 0:
            return N_active, 0

        # Puntos del disco (N_pts,3) en local
        points_local = self._local_points
        num_points = int(points_local.shape[0])

        # Si no caben todas, recortar
        to_emit = min(num_points, available_slots)
        if to_emit <= 0:
            return N_active, 0

        layer_center = self.base_center.copy()

        # Rotar puntos del disco al mundo: p_world = layer_center + R * p_local
        # (solo usamos los to_emit primeros)
        local_slice = points_local[:to_emit]
        rotated = (self._rotation_matrix @ local_slice.T).T

        # Escribir en arrays
        start_idx = int(N_active)
        end_idx = int(N_active + to_emit)
        pos[start_idx:end_idx, :] = rotated + layer_center
        vel[start_idx:end_idx, :] = self.initial_velocity
        masa[start_idx:end_idx] = masa_val

        # Actualizar estado del emisor
        self._last_layer_start = int(start_idx)
        self._last_layer_count = int(to_emit)
        self._layers_emitted += 1

        return end_idx, to_emit


    # ---------------- funciones auxiliares ----------------
    @staticmethod
    def _rotacion_alrededor_z(theta):
        c = math.cos(theta); s = math.sin(theta)
        return np.array([[c, -s, 0.0],
                         [s,  c, 0.0],
                         [0.0,0.0,1.0]], dtype=np.float32)

    @staticmethod
    def _generar_disco_local(capas_radiales: int, separacion: float):
    
        pts = []
        pts.append((0.0, 0.0, 0.0))  # centro

        for k in range(1, capas_radiales+1):
            r = k * separacion
            # número de puntos del anillo (mínimo 6 para evitar pocos puntos)
            n = max(6, int(round(2.0 * math.pi * r / separacion)))
            for i in range(n):
                ang = 2.0 * math.pi * (i / n)
                x = r * math.cos(ang)
                z = r * math.sin(ang)
                pts.append((x, 0.0, z))

        return np.array(pts, dtype=np.float32)
