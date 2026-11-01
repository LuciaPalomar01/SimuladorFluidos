
import numpy as np
import math

class LayerEmitter:
    def __init__(self, *, nx, nz, numero_capas, separacion, y0, centro, angulo=0.0,
                 velocidad_inicial=(0.0, 0.0, 0.0), delta_t_emision=0.05):
        self.nx = int(nx)
        self.nz = int(nz)
        self.numero_capas = int(numero_capas)
        self.separacion = float(separacion)
        self.y0 = float(y0)
        self.cx, self.cy, self.cz = map(float, centro)
        self.angulo = float(angulo)
        self.v0 = np.array(velocidad_inicial, dtype=np.float32)
        self.delta_t_emision = float(delta_t_emision)

        self.layer_idx = 0
        self.next_emit_t = 0.0
        self.distance_threshold = self.separacion

        axis = self.v0.copy()
        norm = float(np.linalg.norm(axis))
        if norm > 1e-12:
            self._axis_unit = axis / norm
        else:
            self._axis_unit = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        self._last_layer_start = -1
        self._last_layer_count = 0
        self._last_emit_time = -1e9

        c = np.cos(self.angulo); s = np.sin(self.angulo)
        cxg = (self.nx - 1) * 0.5
        czg = (self.nz - 1) * 0.5
        offs = np.zeros((self.nx*self.nz, 2), dtype=np.float32)
        k = 0
        # Generar offsets para una capa rectangular de nx x nz partículas, centrada en el origen, con separación dada.
        for iz in range(self.nz):
            for ix in range(self.nx):
                x_local = (ix - cxg) * self.separacion
                z_local = (iz - czg) * self.separacion
                xr = c*x_local - s*z_local
                zr = s*x_local + c*z_local
                offs[k,0] = xr
                offs[k,1] = zr
                k += 1
        self.layer_offsets = offs

    def finished(self):
        return self.layer_idx >= self.numero_capas

    # Emitir una nueva capa de partículas si se cumplen las condiciones de tiempo o distancia.
    def emitir(self, sim_time, pos, vel, masa, masa_val, N_active, MAXP, y_step=0.0): 
        if self.finished():
            return N_active, 0

        if self.layer_idx == 0:
            emit_now = True
            self._last_emit_time = float(sim_time)
        else:
            emit_now = False

            if self._last_layer_start >= 0 and self._last_layer_count > 0:
                a = int(self._last_layer_start)
                b = int(self._last_layer_start + self._last_layer_count)
                if b <= N_active:
                    centroide = np.mean(pos[a:b], axis=0)
                    dist_eje = float(np.dot(centroide - np.array([self.cx, self.y0, self.cz], dtype=np.float32), self._axis_unit))
                    emit_now = abs(dist_eje) >= self.distance_threshold

            if not emit_now:
                time_elapsed = float(sim_time - self._last_emit_time)
                emit_now = time_elapsed >= 0.1

            if emit_now:
                self._last_emit_time = float(sim_time)

        if not emit_now:
            return N_active, 0

        num_new = self.nx*self.nz
        if N_active + num_new > MAXP:
            num_new = max(0, MAXP - N_active)
        if num_new == 0:
            return N_active, 0
        end = N_active + num_new
        offs = self.layer_offsets[:num_new]
        pos[N_active:end, 0] = self.cx + offs[:,0]
        pos[N_active:end, 1] = self.y0
        pos[N_active:end, 2] = self.cz + offs[:,1]
        vel[N_active:end, :] = self.v0
        masa[N_active:end] = masa_val

        self._last_layer_start = int(N_active)
        self._last_layer_count = int(num_new)
        self.layer_idx += 1
        self.next_emit_t += self.delta_t_emision
        return end, end - N_active


class EmisorCapa:
    def __init__(self, columnas, filas, numero_capas, separacion, y0, centro,
                 angulo=0.0, velocidad_inicial=(0.0, 0.0, 0.0), intervalo_emision=0.05):
        self._inner = LayerEmitter(nx=columnas, nz=filas, numero_capas=numero_capas, separacion=separacion, y0=y0, centro=centro,
                                   angulo=angulo, velocidad_inicial=velocidad_inicial, delta_t_emision=intervalo_emision)

    def terminado(self) -> bool:
        return self._inner.finished()

    def emitir(self, tiempo_sim, pos, vel, masa, masa_val, N_active, MAXP, paso_y=0.0):
        return self._inner.emitir(tiempo_sim, pos, vel, masa, masa_val, N_active, MAXP, y_step=paso_y)
