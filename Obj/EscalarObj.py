#!/usr/bin/env python3
from pathlib import Path
import argparse
import sys


def scale_obj(input_path: Path, output_path: Path, scale: float) -> None:
    """
    Escala un archivo OBJ multiplicando las coordenadas de los vértices 'v'
    por el factor indicado. Las caras y el resto de líneas se conservan.
    """
    with input_path.open("r", encoding="utf-8", errors="ignore") as fin, \
         output_path.open("w", encoding="utf-8") as fout:

        for line in fin:
            stripped = line.lstrip()

            # Solo escalamos vértices geométricos: v x y z [w]
            if stripped.startswith("v ") and not stripped.startswith(("vn ", "vt ")):
                parts = stripped.split()

                if len(parts) < 4:
                    fout.write(line)
                    continue

                try:
                    x = float(parts[1]) * scale
                    y = float(parts[2]) * scale
                    z = float(parts[3]) * scale
                except ValueError:
                    fout.write(line)
                    continue

                # Si existe coordenada w, la conservamos
                if len(parts) > 4:
                    rest = " " + " ".join(parts[4:])
                else:
                    rest = ""

                fout.write(f"v {x:.7e} {y:.7e} {z:.7e}{rest}\n")
            else:
                fout.write(line)


def build_output_path(input_path: Path, scale: float) -> Path:
    safe_scale = str(scale).replace(".", "_").replace("-", "neg_")
    return input_path.with_name(f"{input_path.stem}_x{safe_scale}{input_path.suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Escala archivos OBJ multiplicando sus vértices por un factor."
    )
    parser.add_argument("input", help="Ruta del archivo .obj de entrada")
    parser.add_argument("scale", type=float, help="Factor de escala, por ejemplo 20 o 0.5")
    parser.add_argument(
        "-o", "--output",
        help="Ruta del archivo de salida. Si no se indica, se genera automáticamente."
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: no existe el archivo '{input_path}'", file=sys.stderr)
        return 1

    if input_path.suffix.lower() != ".obj":
        print("Aviso: el archivo no tiene extensión .obj, pero intentaré procesarlo.")

    output_path = Path(args.output) if args.output else build_output_path(input_path, args.scale)

    try:
        scale_obj(input_path, output_path, args.scale)
    except Exception as e:
        print(f"Error procesando el archivo: {e}", file=sys.stderr)
        return 1

    print(f"Archivo escalado guardado en: {output_path}")
    print(f"Factor aplicado: {args.scale}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())