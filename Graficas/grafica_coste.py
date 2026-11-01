from __future__ import annotations

"""grafica_coste_isph.py

Compara el coste computacional real de WCSPH, PCISPH e INDSPH_HASH o,
en modo reducido, solo INDSPH_BRUTA e INDSPH_HASH.

Requiere ejecutar antes los tres simuladores principales:
    - main.py
    - main_pcisph.py
    - main_indsph.py con VECINAS_METODO = "HASH"
    - main_indsph.py con VECINAS_METODO = "BRUTA"

El script busca los CSV en la carpeta Resultados/ o resultados/:
    - WCSPH.csv
    - PCISPH.csv
    - INDSPH_HASH.csv
    - INDSPH_BRUTA.csv

Genera dos gráficas PNG:
    - coste_indsph_bruta_vs_hash.png
    - coste_wcsp_pcisph_indsph.png
"""

import csv
import argparse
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

METODOS = {
    "WCSPH": {"color": "#1a6bb5"},
    "PCISPH": {"color": "#e06c1a"},
    "INDSPH_HASH": {"color": "#2a9648"},
    "INDSPH_BRUTA": {"color": "#8b5cf6"},
}

GRAFICAS = {
    "comparativa": {
        "metodos": ["WCSPH", "PCISPH", "INDSPH_HASH"],
        "titulo": "Coste computacional de la simulación SPH",
        "png": "coste_wcsp_pcisph_indsph.png",
    },
    "indsph": {
        "metodos": ["INDSPH_BRUTA", "INDSPH_HASH"],
        "titulo": "Coste computacional de INDSPH: BRUTA vs HASH",
        "png": "coste_indsph_bruta_vs_hash.png",
    },
}


def encontrar_carpeta_resultados() -> Path:
    for carpeta in POSIBLES_CARPETAS:
        if carpeta.exists():
            return carpeta
    return POSIBLES_CARPETAS[0]

def localizar_csv(carpeta: Path, metodo: str) -> Path | None:
    candidatos = {
        "WCSPH": ["WCSPH.csv"],
        "PCISPH": ["PCISPH.csv"],
        "INDSPH_HASH": ["INDSPH_HASH.csv"],
        "INDSPH_BRUTA": ["INDSPH_BRUTA.csv"],
    }.get(metodo, [f"{metodo}.csv"])

    for nombre in candidatos:
        ruta = carpeta / nombre
        if ruta.exists():
            return ruta
    return None


def encontrar_carpeta_para_metodos(metodos: list[str]) -> Path | None:
    for base in POSIBLES_CARPETAS:
        if not base.exists():
            continue
        candidatas = [base]
        candidatas.extend([p for p in base.rglob("*") if p.is_dir()])
        for carpeta in candidatas:
            if all(localizar_csv(carpeta, metodo) is not None for metodo in metodos):
                return carpeta
    return None


def cargar_csv(carpeta: Path, metodo: str) -> dict[str, np.ndarray]:
    ruta = localizar_csv(carpeta, metodo)
    if ruta is None:
        print(f"[!] No se encontró CSV válido para {metodo} en {carpeta}")
        return {}

    datos = {"paso": [], "tiempo_sim": [], "tiempo_paso_ms": [], "error_densidad": [], "iteraciones": []}
    with open(ruta, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k in datos:
                datos[k].append(float(row.get(k, 0.0)))

    for k in datos:
        datos[k] = np.asarray(datos[k], dtype=float)

    print(f"  Cargado {metodo}: {len(datos['paso'])} pasos")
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


def graficar_coste(carpeta: Path, metodos: list[str], titulo: str, ruta_png: Path) -> bool:
    series = {m: cargar_csv(carpeta, m) for m in metodos}
    series = {m: d for m, d in series.items() if d}

    if len(series) != len(metodos):
        faltan = [m for m in metodos if m not in series]
        print(f"[!] Saltando {ruta_png.name}: faltan {', '.join(faltan)} en {carpeta}")
        return False

    plt.rcParams.update({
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
    })

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    fig.suptitle(titulo, fontsize=13, fontweight="bold")

    WARM_UP_STEPS = 1
    CLIP_PERCENTILE = 99.0

    for m, d in series.items():
        t = d["tiempo_sim"]
        y = d["tiempo_paso_ms"]

        if len(y) > WARM_UP_STEPS:
            t = t[WARM_UP_STEPS:]
            y = y[WARM_UP_STEPS:]

        if len(y) == 0:
            continue

        p_high = float(np.percentile(y, CLIP_PERCENTILE))
        y_clipped = np.minimum(y, p_high * 1.05)

        v = ventana_suavizado(len(y_clipped))
        y_suav = media_movil(y_clipped, v)
        ax.plot(t, y_suav, lw=2.2, color=METODOS[m]["color"], label=m)
        ax.plot(t, y_clipped, lw=0.6, alpha=0.12, color=METODOS[m]["color"])

        n_clipped = int((y > p_high * 1.05).sum())
        if n_clipped > 0:
            print(f"  {m}: recortados {n_clipped} valores por encima de {p_high:.1f} ms")

    ax.set_xlabel("Tiempo simulado (s)")
    ax.set_ylabel("Tiempo real por paso (ms)")
    ax.set_title("Tiempo por paso")
    ax.legend()

    todas_las_series = [series[m]["tiempo_paso_ms"][WARM_UP_STEPS:] for m in series if len(series[m]["tiempo_paso_ms"]) > WARM_UP_STEPS]
    if todas_las_series:
        all_y = np.concatenate(todas_las_series)
        global_p99 = float(np.percentile(all_y, CLIP_PERCENTILE))
        ax.set_ylim(bottom=0, top=max(global_p99 * 1.1, 1.0))

    plt.tight_layout()
    plt.savefig(ruta_png)
    plt.close(fig)

    print(f"Gráfica guardada en: {ruta_png}")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera graficas de coste computacional SPH/INDSPH")
    parser.add_argument(
        "--modo",
        choices=("ambas", "comparativa", "indsph"),
        default="ambas",
        help="ambas: genera las dos graficas; comparativa: solo WCSPH vs PCISPH vs INDSPH_HASH; indsph: solo INDSPH_BRUTA vs INDSPH_HASH",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    solicitudes = []
    if args.modo in ("ambas", "comparativa"):
        solicitudes.append(("comparativa", GRAFICAS["comparativa"]))
    if args.modo in ("ambas", "indsph"):
        solicitudes.append(("indsph", GRAFICAS["indsph"]))

    generadas = 0
    for clave, grafica in solicitudes:
        carpeta = encontrar_carpeta_para_metodos(grafica["metodos"])
        if carpeta is None:
            print(f"[!] No se encontró una carpeta con {', '.join(grafica['metodos'])}")
            continue
        ruta_png = carpeta / grafica["png"]
        if graficar_coste(carpeta, grafica["metodos"], grafica["titulo"], ruta_png):
            generadas += 1

    if generadas == 0:
        raise SystemExit("No se pudo generar ninguna grafica")


if __name__ == "__main__":
    main()