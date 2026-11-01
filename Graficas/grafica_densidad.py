from __future__ import annotations

"""grafica_resultados_definitiva.py

Script definitivo que combina lo mejor de `grafica_resultados.py`,
`graficar_resul2.py` y `probar.py` para generar gráficas de comparativa
de error de densidad e iteraciones.

Características principales:
- Detección automática de `INDSPH` o `INDSPH_HASH` (y otros alias)
- Filtrado de warm-up (N pasos)
- Recorte opcional por percentil (p99 por defecto)
- Suavizado con media móvil y anotaciones finales
- Banda de referencia al 1% y subtítulo con ratio de mejora
- CLI sencillo para ajustar parámetros

Uso:
    python grafica_resultados_definitiva.py [--warmup 1] [--clip 99]

Genera en la carpeta `resultados/`:
  - error_densidad.png
  - iteraciones.png
  - resumen_comparativa.png
"""

from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from typing import Dict


METODOS_CANDIDATOS = {
    "WCSPH": ["WCSPH.csv"],
    "PCISPH": ["PCISPH.csv"],
    # INDSPH puede aparecer con sufijos (HASH, BRUTA, etc.)
    "INDSPH": ["INDSPH.csv", "INDSPH_HASH.csv", "INDSPH_BRUTA.csv"],
}


def localizar_resultados(carpeta: Path) -> Dict[str, Path]:
    encontrados: Dict[str, Path] = {}
    for metodo, opciones in METODOS_CANDIDATOS.items():
        for nombre in opciones:
            ruta = carpeta / nombre
            if ruta.exists():
                encontrados[metodo] = ruta
                break
    return encontrados


def cargar_csv(ruta: Path) -> Dict[str, np.ndarray]:
    campos = ["paso", "tiempo_sim", "tiempo_paso_ms", "error_densidad", "iteraciones"]
    datos = {k: [] for k in campos}
    with open(ruta, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k in campos:
                datos[k].append(float(row.get(k, 0.0)))
    for k in campos:
        datos[k] = np.asarray(datos[k], dtype=float)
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


def ventana_suavizado(n: int, minimo: int = 5, maximo: int = 41, fraccion: float = 0.012) -> int:
    v = int(n * fraccion)
    v = max(minimo, min(maximo, v))
    if v % 2 == 0:
        v += 1
    return v


def percentil_superior_global(metrica: str, series: Dict[str, Dict[str, np.ndarray]], q: float = 99.0) -> float:
    valores = []
    for m in series:
        y = np.asarray(series[m][metrica], dtype=float)
        y = y[np.isfinite(y)]
        if len(y):
            valores.append(y)
    if not valores:
        return 1.0
    return float(np.percentile(np.concatenate(valores), q))


def estilo_ejes(ax, xlabel: str = "Tiempo simulado (s)") -> None:
    ax.set_xlabel(xlabel)
    ax.grid(True, which="major")
    ax.grid(True, which="minor", alpha=0.10, linewidth=0.5)
    ax.minorticks_on()


def formatear_porcentaje_log(ax) -> None:
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{100*y:.3g}%"))


def anotar_valores_finales(ax, series: Dict[str, Dict[str, np.ndarray]], metrica: str, yscale: str = "linear") -> None:
    finales = []
    for m, d in series.items():
        t = d["tiempo_sim"]
        y = np.asarray(d[metrica], dtype=float)
        if yscale == "log":
            y = np.clip(y, 1e-12, None)
        v = ventana_suavizado(len(y))
        y_suav = media_movil(y, v)
        finales.append((t[-1], y_suav[-1], m))
    finales.sort(key=lambda x: x[1], reverse=True)
    for t_fin, y_fin, m in finales:
        etiqueta = f"{m}  {100 * y_fin:.2f}%"
        ax.annotate(
            etiqueta,
            xy=(t_fin, y_fin),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=9,
            color="#000000",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#dddddd", alpha=0.9),
        )
    xlim = ax.get_xlim()
    ax.set_xlim(right=xlim[1] + (xlim[1] - xlim[0]) * 0.15)


def banda_referencia_1pct(ax) -> None:
    ax.axhspan(0, 0.01, alpha=0.09, color="#f0c000", zorder=0, label="_nolegend_")
    ax.axhline(0.01, color="#b89000", lw=0.9, ls="--", alpha=0.6, zorder=1)


def subtitulo_ratio_mejora(ax, series: Dict[str, Dict[str, np.ndarray]], metrica: str) -> None:
    medias = {m: np.mean(d[metrica]) for m, d in series.items()}
    if len(medias) < 2:
        return
    peor = max(medias, key=medias.get)
    mejor = min(medias, key=medias.get)
    ratio = medias[peor] / medias[mejor]
    titulo_actual = ax.get_title()
    #ax.set_title(f"{titulo_actual}\n{mejor} reduce el error {ratio:.0f}× respecto a {peor} (media)", pad=8)


def plot_lineas(
    ax,
    series: Dict[str, Dict[str, np.ndarray]],
    metrica: str,
    ylabel: str,
    titulo: str,
    *,
    yscale: str = "log",
    suavizar: bool = True,
    mostrar_bruto: bool = False,
    clip_percentil: float | None = 99.0,
    anotar_finales_flag: bool = True,
    banda_1pct: bool = True,
    ratio_en_titulo: bool = True,
) -> None:
    for m, d in series.items():
        t = d["tiempo_sim"]
        y = np.asarray(d[metrica], dtype=float)
        if yscale == "log":
            y = np.clip(y, 1e-12, None)

        # Aplicar recorte por percentil si solicitado
        if clip_percentil is not None and len(y) > 0:
            p99 = float(np.percentile(y, clip_percentil))
            y = np.minimum(y, p99 * 1.05)

        v = ventana_suavizado(len(y)) if suavizar else 1
        y_suav = media_movil(y, v) if suavizar else y

        if mostrar_bruto and len(y) > 3:
            ax.plot(t, y, color="#888888", lw=0.6, alpha=0.12)

        ax.plot(t, y_suav, label=m, linewidth=2.2)

    ax.set_title(titulo)
    ax.set_ylabel(ylabel)
    ax.set_yscale(yscale)
    estilo_ejes(ax)
    ax.legend(loc="best")

    if yscale == "log":
        formatear_porcentaje_log(ax)

    if banda_1pct and yscale == "log":
        banda_referencia_1pct(ax)

    if ratio_en_titulo:
        subtitulo_ratio_mejora(ax, series, metrica)

    if anotar_finales_flag:
        anotar_valores_finales(ax, series, metrica, yscale=yscale)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resultados", default="resultados", help="Carpeta con CSVs de resultados")
    parser.add_argument("--warmup", type=int, default=1, help="Número de pasos iniciales a ignorar (warm-up)")
    parser.add_argument("--clip", type=float, default=99.0, help="Percentil superior para recorte de outliers (p.ej. 99)")
    parser.add_argument("--no-smooth", action="store_true", help="Desactivar suavizado")
    parser.add_argument("--show-raw", action="store_true", help="Mostrar datos brutos semi-transparente")
    args = parser.parse_args()

    carpeta = Path(args.resultados)
    disponibles = localizar_resultados(carpeta)
    if not disponibles:
        raise SystemExit(f"No se encontraron resultados en {carpeta}")

    # Mapear a nombres legibles y cargar datos
    series: Dict[str, Dict[str, np.ndarray]] = {}
    label_map: Dict[str, str] = {}
    for metodo, ruta in disponibles.items():
        datos = cargar_csv(ruta)
        label = metodo
        # Si el nombre del fichero indica variante, ajustamos la etiqueta
        if ruta.name.upper().startswith("INDSPH_HASH"):
            label = "INDSPH_HASH"
        elif ruta.name.upper().startswith("INDSPH_BRUTA"):
            label = "INDSPH_BRUTA"
        series[label] = datos
        label_map[metodo] = label

    # Aplicar warm-up trimming (mutar series)
    W = max(0, args.warmup)
    for lbl, d in list(series.items()):
        if d["paso"].size > W:
            for k in d:
                d[k] = d[k][W:]

    # Preparar estilos generales
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "figure.dpi": 140,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })

    outdir = carpeta
    outdir.mkdir(exist_ok=True)

    # 1) Error de densidad
    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    plot_lineas(
        ax,
        series,
        "error_densidad",
        ylabel=r"Error relativo medio de densidad  $\langle |\rho-\rho_0|/\rho_0| \rangle$",
        titulo="Error de densidad por método SPH",
        yscale="log",
        suavizar=not args.no_smooth,
        mostrar_bruto=args.show_raw,
        clip_percentil=args.clip,
        anotar_finales_flag=True,
        banda_1pct=True,
        ratio_en_titulo=True,
    )
    p = outdir / "error_densidad.png"
    plt.savefig(p)
    plt.close(fig)
    print(f"  → {p}")

    # 2) Iteraciones (solo PCISPH e INDSPH variantes)
    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    iter_min, iter_max = np.inf, -np.inf
    for lbl, d in series.items():
        if "WCSPH" in lbl:
            continue
        t = d["tiempo_sim"]
        it = d["iteraciones"]
        ax.plot(t, it, label=lbl, linewidth=2.2)
        iter_min = min(iter_min, np.min(it))
        iter_max = max(iter_max, np.max(it))
        ax.annotate(f"{lbl} {int(round(it[-1]))} it.", xy=(t[-1], it[-1]), xytext=(10, 0), textcoords="offset points", va="center")

    ax.set_title("Iteraciones del corrector por paso")
    ax.set_ylabel("Número de iteraciones")
    estilo_ejes(ax)
    ax.legend(loc="best")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    if np.isfinite(iter_min) and np.isfinite(iter_max):
        margen = max(1.0, 0.1 * (iter_max - iter_min + 1))
        ax.set_ylim(max(0, iter_min - margen), iter_max + margen)

    p2 = outdir / "iteraciones.png"
    plt.savefig(p2)
    plt.close(fig)
    print(f"  → {p2}")

    # 3) Resumen 2x1
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), constrained_layout=True)
    fig.suptitle("Análisis comparativo SPH", fontsize=14, fontweight="bold")

    plot_lineas(
        axes[0],
        series,
        "error_densidad",
        ylabel=r"Error relativo $\langle |\rho-\rho_0|/\rho_0| \rangle$",
        titulo="Convergencia del error de densidad",
        yscale="log",
        suavizar=not args.no_smooth,
        mostrar_bruto=args.show_raw,
        clip_percentil=args.clip,
        anotar_finales_flag=True,
        banda_1pct=True,
        ratio_en_titulo=True,
    )

    ax = axes[1]
    iter_min, iter_max = np.inf, -np.inf
    for lbl, d in series.items():
        if "WCSPH" in lbl:
            continue
        t = d["tiempo_sim"]
        it = d["iteraciones"]
        ax.plot(t, it, label=lbl, linewidth=2.2)
        iter_min = min(iter_min, np.min(it))
        iter_max = max(iter_max, np.max(it))
        ax.annotate(f"{lbl} {int(round(it[-1]))} it.", xy=(t[-1], it[-1]), xytext=(10, 0), textcoords="offset points", va="center")

    ax.set_title("Convergencia del corrector (iteraciones por paso)")
    ax.set_ylabel("Iteraciones")
    ax.set_xlabel("Tiempo simulado (s)")
    estilo_ejes(ax)
    ax.legend(loc="best")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    if np.isfinite(iter_min) and np.isfinite(iter_max):
        margen = max(1.0, 0.1 * (iter_max - iter_min + 1))
        ax.set_ylim(max(0, iter_min - margen), iter_max + margen)

    p3 = outdir / "resumen_comparativa.png"
    plt.savefig(p3)
    plt.close(fig)
    print(f"  → {p3}")


if __name__ == "__main__":
    main()
