"""medicion.py

Módulo de medición de métricas para comparativa cuantitativa entre WCSPH, PCISPH e INDSPH.

Uso desde cualquier main_*.py:
    from medicion import Medidor
    medidor = Medidor("WCSPH", cfg.DENSIDAD_REPOSO, cfg.DT)
    # dentro del bucle, al final de cada paso:
    medidor.registrar(tiempo_sim, N, sistema, iteraciones=0)
    # al terminar:
    medidor.guardar()
    medidor.imprimir_resumen()

Métricas registradas por paso:
  - paso:           número de paso de simulación
  - tiempo_sim:     tiempo simulado (s)
    - tiempo_paso_ms: tiempo real consumido por el paso de simulación (ms)
  - error_densidad: avg|ρ_i - ρ0| / ρ0  (incompresibilidad)
  - iteraciones:    iteraciones del corrector (PCISPH/INDSPH, 0 para WCSPH)

Los datos se exportan a CSV en la carpeta resultados/.
"""
import csv
import numpy as np
from pathlib import Path


class Medidor:
    """Registra métricas de simulación SPH y las exporta a CSV."""

    def __init__(self, nombre_metodo: str, densidad_reposo: float, dt: float):
        """
        Parameters
        ----------
        nombre_metodo : str
            Nombre del método: "WCSPH", "PCISPH" o "INDSPH"
        densidad_reposo : float
            ρ0 de referencia para calcular el error de densidad
        dt : float
            Paso de tiempo de la simulación (para info en cabecera)
        """
        self.nombre      = nombre_metodo
        self.rho0        = densidad_reposo
        self.dt          = dt
        self.registros   = []          # lista de dicts, uno por paso
        self.paso        = 0           # contador de pasos

        # Guardar resultados en el directorio resultados del proyecto.
        # Esto evita rutas relativas confusas si el script se ejecuta desde otro cwd.
        proyecto_root = Path(__file__).resolve().parent.parent
        self.resultados_dir = proyecto_root / "resultados"
        self.resultados_dir.mkdir(exist_ok=True)
        self.ruta_csv = self.resultados_dir / f"{nombre_metodo}.csv"

        print(f"[Medidor] {nombre_metodo} → {self.ruta_csv}")

    # ------------------------------------------------------------------
    def registrar(
        self,
        tiempo_sim: float,
        N: int,
        sistema,
        iteraciones: int = 0,
        tiempo_paso_ms: float | None = None,
    ):
        self.paso += 1

        if N == 0:
            return

        rho  = sistema.densidad[:N]

        # ── Error de densidad: avg|ρ - ρ0| / ρ0 ──────────────────────
        error_den = float(np.mean(np.abs(rho - self.rho0) / self.rho0))

        self.registros.append({
            "paso"            : self.paso,
            "tiempo_sim"      : round(tiempo_sim, 6),
            "tiempo_paso_ms"  : round(tiempo_paso_ms, 6) if tiempo_paso_ms is not None else 0.0,
            "error_densidad"  : round(error_den, 8),
            "iteraciones"     : iteraciones,
        })

    # ------------------------------------------------------------------
    def guardar(self):
        """Exporta todos los registros a CSV."""
        if not self.registros:
            print(f"[Medidor] {self.nombre}: sin datos para guardar.")
            return

        campos = list(self.registros[0].keys())
        with open(self.ruta_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=campos)
            writer.writeheader()
            writer.writerows(self.registros)

        print(f"[Medidor] {self.nombre}: {len(self.registros)} pasos → {self.ruta_csv}")

    # ------------------------------------------------------------------
    def imprimir_resumen(self):
        """Imprime estadísticas resumidas en consola."""
        if not self.registros:
            return
        errs = [r["error_densidad"] for r in self.registros]
        iters = [r["iteraciones"] for r in self.registros]
        
        # Detectar estabilización: paso donde el error se vuelve bajo y constante
        umbral_estabilidad = np.mean(errs) * 0.2  # 20% de la media
        paso_estabilizado = None
        for i, err in enumerate(errs):
            if err < umbral_estabilidad:
                paso_estabilizado = self.registros[i]["paso"]
                break
        
        print(f"\n{'='*50}")
        print(f"  Resumen {self.nombre}")
        print(f"{'='*50}")
        print(f"  Pasos registrados : {len(self.registros)}")
        print(f"  Error densidad    : avg={np.mean(errs):.6f}  max={np.max(errs):.6f}")
        if paso_estabilizado:
            print(f"  Estabilización en : paso {paso_estabilizado}")
        print(f"  Iteraciones       : avg={np.mean(iters):.1f}  max={int(np.max(iters))}")
        print(f"  CSV guardado en   : {self.ruta_csv}")
        print(f"{'='*50}\n")
