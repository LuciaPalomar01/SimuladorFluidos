from __future__ import annotations

"""grafica_aabb_vs_sin_aabb.py

Compara WCSPH con AABB y sin AABB usando los CSV de Resultados/ o resultados/.
Genera dos PNG en la carpeta de resultados:
  - coste_aabb_vs_sin_aabb.png
  - error_densidad_aabb_vs_sin_aabb.png
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
POSIBLES_CARPETAS = [
    SCRIPT_DIR / "Resultados",
    SCRIPT_DIR.parent / "Resultados",
    Path.cwd() / "Resultados",
    SCRIPT_DIR / "resultados",
    SCRIPT_DIR.parent / "resultados",
    Path.cwd() / "resultados",
]

MAPA = {
    "Con AABB": "WCSPH.csv",
    "Sin AABB": "WCSPH_sinAABB.csv",
}

COLORES = {
    "Con AABB": "#1a6bb5",
    "Sin AABB": "#c0392b",
}


def encontrar_carpeta_resultados() -> Path:
    for carpeta in POSIBLES_CARPETAS:
        if carpeta.exists():
            return carpeta
    return POSIBLES_CARPETAS[0]


def localizar_csv(carpeta: Path, nombre: str) -> Path | None:
    ruta = carpeta / nombre
    return ruta if ruta.exists() else None


def cargar_csv(ruta: Path) -> dict[str, np.ndarray]:
    campos = ["paso", "tiempo_sim", "tiempo_paso_ms", "error_densidad", "iteraciones"]
    datos = {campo: [] for campo in campos}

    with open(ruta, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for campo in campos:
                datos[campo].append(float(row.get(campo, 0.0)))

    for campo in campos:
        datos[campo] = np.asarray(datos[campo], dtype=float)

    print(f"  Cargado {ruta.name}: {len(datos['paso'])} pasos")
    return datos


def media_movil(y: np.ndarray, ventana: int) -> np.ndarray:
    if ventana <= 1 or len(y) < ventana:
        return y.copy()
    if ventana % 2 == 0:
        ventana += 1
    pad = ventana // 2
    y_pad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(ventana, dtype=float) / ventana
    return np.convolve(y_pad, kernel, mode="valid")


def ventana_suavizado(n: int) -> int:
    v = max(5, min(31, int(n * 0.01)))
    if v % 2 == 0:
        v += 1
    return v


def cargar_series(carpeta: Path) -> dict[str, dict[str, np.ndarray]]:
    series: dict[str, dict[str, np.ndarray]] = {}
    for etiqueta, nombre_csv in MAPA.items():
        ruta = localizar_csv(carpeta, nombre_csv)
        if ruta is None:
            print(f"[!] No se encontro {nombre_csv} en {carpeta}")
            continue
        series[etiqueta] = cargar_csv(ruta)
    return series


def preparar_estilo() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 140,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def graficar(
    series: dict[str, dict[str, np.ndarray]],
    metrica: str,
    titulo: str,
    ylabel: str,
    ruta_png: Path,
    *,
    yscale: str = "linear",
    clip_log: bool = False,
) -> bool:
    if len(series) < 2:
        faltan = [nombre for nombre in MAPA if nombre not in series]
        print(f"[!] No se puede generar {ruta_png.name}: faltan {', '.join(faltan)}")
        return False

    preparar_estilo()
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    fig.suptitle(titulo, fontsize=13, fontweight="bold")

    warmup = 1
    clip_percentil = 99.0

    for etiqueta, datos in series.items():
        t = datos["tiempo_sim"]
        y = np.asarray(datos[metrica], dtype=float)

        if len(y) > warmup:
            t = t[warmup:]
            y = y[warmup:]

        if clip_log:
            y = np.clip(y, 1e-12, None)

        p_high = float(np.percentile(y, clip_percentil))
        y = np.minimum(y, p_high * 1.05)
        y = media_movil(y, ventana_suavizado(len(y)))

        ax.plot(t, y, lw=2.2, color=COLORES[etiqueta], label=etiqueta)

    ax.set_xlabel("Tiempo simulado (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)
    ax.set_yscale(yscale)
    ax.legend()

    ax.relim()
    ax.autoscale_view()

    plt.tight_layout()
    plt.savefig(ruta_png)
    plt.close(fig)

    print(f"Grafica guardada en: {ruta_png}")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compara WCSPH con y sin AABB usando los CSV de resultados")
    parser.add_argument(
        "--resultados",
        default=None,
        help="Carpeta con los CSV. Si no se indica, se detecta automaticamente.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    carpeta = Path(args.resultados) if args.resultados else encontrar_carpeta_resultados()
    series = cargar_series(carpeta)

    if len(series) < 2:
        raise SystemExit(f"No se encontraron los dos CSV necesarios en {carpeta}")

    if not graficar(
        series,
        "tiempo_paso_ms",
        "Coste computacional: con AABB vs sin AABB",
        "Tiempo real por paso (ms)",
        carpeta / "coste_aabb_vs_sin_aabb.png",
    ):
        raise SystemExit("No se pudo generar la grafica de coste")

    if not graficar(
        series,
        "error_densidad",
        "Error de densidad: con AABB vs sin AABB",
        "Error relativo medio de densidad",
        carpeta / "error_densidad_aabb_vs_sin_aabb.png",
        yscale="log",
        clip_log=True,
    ):
        raise SystemExit("No se pudo generar la grafica de error de densidad")


if __name__ == "__main__":
    main()