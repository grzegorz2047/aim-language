"""Pokaz ogólnego rastra AIM 7: zorza (north_raster.aim) i wykres obciążenia drukarek."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from aim_lang.records.raster import RasterProgram, compile_raster
from examples.lab4.north import palette as north_palette, png


CHART_PALETTE = np.array(
    [
        [16, 24, 40],     # 0 tło
        [148, 163, 184],  # 1 ramka
        [40, 52, 74],     # 2 siatka
        [56, 189, 248],   # 3 drukarka A
        [99, 102, 241],   # 4 drukarka B
        [239, 68, 68],    # 5 przekroczenie terminu
        [250, 204, 21],   # 6 linia terminu
        [148, 163, 184],  # 7 UNKNOWN
        [34, 197, 94],    # 8 OPTIMAL
        [220, 38, 38],    # 9 INFEASIBLE
    ],
    dtype=np.uint8,
)


def chart_rgb(indices: np.ndarray) -> np.ndarray:
    return CHART_PALETTE[indices]


def north_rgb(indices: np.ndarray, style: str = "polar") -> np.ndarray:
    return north_palette(style)[indices]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=("north", "chart"))
    parser.add_argument("--backend", choices=("onnx", "safetensors"), default="onnx")
    parser.add_argument("--phase", type=int, default=64)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--load-a", type=int, default=120)
    parser.add_argument("--load-b", type=int, default=160)
    parser.add_argument("--deadline", type=int, default=140)
    parser.add_argument("--verdict", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--palette", default="polar")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--png", type=Path, default=None)
    args = parser.parse_args()

    src_name = "north_raster.aim" if args.example == "north" else "load_chart.aim"
    safe_bytes, onnx_bytes = compile_raster((HERE / src_name).read_text(encoding="utf-8"))
    raw, ext = (onnx_bytes, ".onnx") if args.backend == "onnx" else (safe_bytes, ".safetensors")
    program = RasterProgram(raw, ext)
    if args.example == "north":
        indices = program.run([args.phase, args.seed])
        rgb = north_rgb(indices, args.palette)
    else:
        indices = program.run([args.load_a, args.load_b, args.deadline, args.verdict])
        rgb = chart_rgb(indices)

    if args.png is not None:
        with args.png.open("xb") as dst:
            dst.write(png(rgb, scale=args.scale))
        print(f"{args.png} ({indices.shape[1]}x{indices.shape[0]} px, skala {args.scale})")
    else:
        unique = np.unique(indices).tolist()
        print(f"{args.example} [{args.backend}] shape={indices.shape} dtype={indices.dtype} colors={unique}")


if __name__ == "__main__":
    main()
