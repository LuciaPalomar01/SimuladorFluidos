def debug_particles(sistema, N, presion=None):
    if N == 0:
        print("[debug_particles] No hay partículas activas.")
        return

    print(f"[debug_particles] Total partículas: {N}")
    continuar_todo = False

    for i in range(N):
        print("----------------------------------------")
        print(f"Partícula {i} / {N-1}")
        print("posicion:", sistema.posicion[i])
        print("velocidad:", sistema.velocidad[i])
        print("masa:", sistema.masa[i])
        try:
            print("densidad:", sistema.densidad[i])
        except Exception:
            print("densidad: <no disponible>")
        try:
            print("fuerza:", sistema.fuerza[i])
        except Exception:
            print("fuerza: <no disponible>")
        try:
            nv = int(sistema.n_vecinas[i])
            print("n_vecinas:", nv)
            print("vecinas:", sistema.vecinas[i, :nv])
        except Exception:
            print("vecinas: <no disponible>")

        if not continuar_todo:
            s = input("[debug] Enter=next, 'a'=continue all, 'q'=quit debug > ")
            if s.strip().lower() == 'a':
                continuar_todo = True
            elif s.strip().lower() == 'q':
                print("[debug] Salir del debug. Reanudando simulación.")
                break


def debug_first_particle(sistema, tiempo=None, presion=None, fuerza_adv=None, fuerza_p=None, indice=0):

    if sistema.n_activas == 0:
        print("[debug_first_particle] no hay partículas activas")
        return

    i = int(min(indice, sistema.n_activas - 1))
    print("----------------------------------------")
    if tiempo is not None:
        print(f"[debug_first_particle] tiempo={tiempo}")
    print(f"Partícula {i} / {sistema.n_activas-1}")
    #print("posicion:", sistema.posicion[i])
    #print("velocidad:", sistema.velocidad[i])
    #print("masa:", sistema.masa[i])
    try:
        print("densidad:", sistema.densidad[i])
    except Exception:
        print("densidad: <no disponible>")
    '''
    
    try:
        if presion is not None:
            print("presion:", presion[i])
    except Exception:
        print("presion: <no disponible>")
    try:
        if fuerza_adv is not None:
            print("fuerza_adv:", fuerza_adv[i])
    except Exception:
        print("fuerza_adv: <no disponible>")
    try:
        if fuerza_p is not None:
            print("fuerza_p:", fuerza_p[i])
    except Exception:
        print("fuerza_p: <no disponible>")
    try:
        print("fuerza:", sistema.fuerza[i])
    except Exception:
        print("fuerza: <no disponible>")
    try:
        nv = int(sistema.n_vecinas[i])
        print("n_vecinas:", nv)
        print("vecinas:", sistema.vecinas[i, :nv])
    except Exception:
        print("vecinas: <no disponible>")
    '''