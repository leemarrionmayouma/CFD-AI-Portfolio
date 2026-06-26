#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize Burgers PINN output saved in .npz format."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="burgers_solution.npz",
        help="Path to .npz file containing arrays x, t, u.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output image path (.png). Defaults to input name with .png.",
    )
    parser.add_argument(
        "--cmap",
        type=str,
        default="viridis",
        help="Matplotlib colormap name (default: viridis).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=160,
        help="Output image DPI (default: 160).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show figure window interactively in addition to saving.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Burgers PINN prediction: u(x, t)",
        help="Plot title.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_path = (
        Path(args.out).expanduser().resolve()
        if args.out
        else input_path.with_suffix(".png")
    )

    data = np.load(input_path)
    required_keys = {"x", "t", "u"}
    missing = required_keys.difference(data.files)
    if missing:
        raise KeyError(
            f"Missing key(s) in {input_path.name}: {sorted(missing)}. "
            "Expected keys: x, t, u."
        )

    x = data["x"]
    t = data["t"]
    u = data["u"]

    if x.ndim != 1 or t.ndim != 1:
        raise ValueError(f"x and t must be 1D arrays, got x{tuple(x.shape)} t{tuple(t.shape)}")
    if u.ndim != 2:
        raise ValueError(f"u must be a 2D array, got shape {tuple(u.shape)}")

    expected_shape = (len(t), len(x))
    if u.shape != expected_shape:
        if u.shape == (len(x), len(t)):
            u = u.T
            print("Detected transposed u array; transposed to match (len(t), len(x)).")
        else:
            raise ValueError(
                f"u shape mismatch: got {tuple(u.shape)}, expected {expected_shape} "
                f"or {(len(x), len(t))}."
            )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    mesh = ax.pcolormesh(x, t, u, shading="auto", cmap=args.cmap)
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("u(x, t)")

    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_title(args.title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=args.dpi)
    print(f"Saved plot to {out_path}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
