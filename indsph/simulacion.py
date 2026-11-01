import numpy as np
from numba import njit, prange


@njit(parallel=True)
def paso_adveccion(vel, masa, fuerza_advec, dt, vel_advec_salida, N):
    for i in prange(N):
        invm = 1.0 / masa[i] if masa[i] > 1e-12 else 0.0
        vel_advec_salida[i,0] = vel[i,0] + fuerza_advec[i,0] * invm * dt
        vel_advec_salida[i,1] = vel[i,1] + fuerza_advec[i,1] * invm * dt
        vel_advec_salida[i,2] = vel[i,2] + fuerza_advec[i,2] * invm * dt


@njit(parallel=True)
def actualizar_velocidad_presion(vel_advec, masa, fuerza_p, dt, acc_max, N):
    amax2 = acc_max * acc_max
    for i in prange(N):
        invm = 1.0 / masa[i] if masa[i] > 1e-12 else 0.0
        ax = fuerza_p[i,0] * invm
        ay = fuerza_p[i,1] * invm
        az = fuerza_p[i,2] * invm
        a2 = ax*ax + ay*ay + az*az
        if a2 > amax2 and a2 > 0.0:
            sc = acc_max / np.sqrt(a2)
            ax *= sc; ay *= sc; az *= sc
        vel_advec[i,0] += ax * dt
        vel_advec[i,1] += ay * dt
        vel_advec[i,2] += az * dt


@njit(parallel=True)
def integrar_posicion(pos, vel_advec, dt, vmax, N):
    vmax2 = vmax * vmax
    for i in prange(N):
        vx = vel_advec[i,0]
        vy = vel_advec[i,1]
        vz = vel_advec[i,2]

        s2 = vx*vx + vy*vy + vz*vz
        if s2 > vmax2:
            sc = vmax / np.sqrt(s2)
            vx *= sc; vy *= sc; vz *= sc
            vel_advec[i,0] = vx
            vel_advec[i,1] = vy
            vel_advec[i,2] = vz

        pos[i,0] += vx * dt
        pos[i,1] += vy * dt
        pos[i,2] += vz * dt
