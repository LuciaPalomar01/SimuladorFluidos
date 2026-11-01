from numba import njit

@njit
def presion_tait_limitada(rho, rho0, c0, gamma, amortiguacion):

  # 1) Tait: presión en función de densidad (penaliza compresión)
  p = (c0*c0 * rho0 / gamma) * ((rho/rho0)**gamma - 1.0)

  # 2) Amortiguación: reduce vibración/ruido de presión
  p -= amortiguacion * (rho - rho0)

  # 3) Presión no negativa
  if p < 0.0:
    p = 0.0
  return p

