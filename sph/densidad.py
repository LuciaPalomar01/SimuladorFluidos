import numpy as np
from numba import njit, prange
from .nucleos import W_poly6

@njit(parallel=True)
def densidad_sph(masa, posicion, vecinas, n_vecinas, h, densidad_salida, N):

    rho_min = 1e-6  # mínimo para evitar divisiones por cero posteriores

    for i in prange(N):                                     # recorrer partículas en paralelo
        rho = masa[i] * W_poly6(0.0, h)                     # autocontribución (j=i)

        xi0 = posicion[i,0]                                 
        xi1 = posicion[i,1]                                 
        xi2 = posicion[i,2]                                 

        # num de vecinas
        nv = n_vecinas[i]                                   

        # recorro vecinas de i (hasta nv) y sumo contribución a la densidad de i
        for k in range(nv):                                 
            j = vecinas[i, k]                               
            # distancia r_ij entre i y j
            dx = xi0 - posicion[j,0]                        
            dy = xi1 - posicion[j,1]                        
            dz = xi2 - posicion[j,2]                        

            r  = np.sqrt(dx*dx + dy*dy + dz*dz)             # distancia r_ij

            # si está dentro del soporte kernel sumo su contribución a la densidad de i
            if r < h:                                       
                rho += masa[j] * W_poly6(r, h)              

        densidad_salida[i] = max(rho, rho_min)  #Uso un clamp de densidad minima            
