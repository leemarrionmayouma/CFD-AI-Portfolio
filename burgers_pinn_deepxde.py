#!/usr/bin/env python3
import argparse
import os

import deepxde as dde
import numpy as np


os.environ.setdefault("DDE_BACKEND", "pytorch")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a DeepXDE PINN for 1D viscous Burgers equation."
    )
    parser.add_argument(
        "--nu",
        type=float,
        default=0.01 / np.pi,
        help="Viscosity coefficient nu in u_t + u u_x - nu u_xx = 0.",
    )
    parser.add_argument("--adam-iters", type=int, default=8000, help="Adam iterations.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument(
        "--use-lbfgs",
        action="store_true",
        help="Run L-BFGS fine-tuning after Adam.",
    )
    parser.add_argument("--num-domain", type=int, default=12000, help="Domain samples.")
    parser.add_argument(
        "--num-boundary", type=int, default=1200, help="Boundary samples."
    )
    parser.add_argument("--num-initial", type=int, default=1200, help="Initial samples.")
    parser.add_argument("--num-test", type=int, default=4000, help="Test samples.")
    parser.add_argument(
        "--width", type=int, default=64, help="Hidden units per FNN layer."
    )
    parser.add_argument("--depth", type=int, default=4, help="Number of hidden layers.")
    parser.add_argument(
        "--display-every", type=int, default=1000, help="Training log interval."
    )
    parser.add_argument(
        "--x-points", type=int, default=256, help="Grid points in x for prediction export."
    )
    parser.add_argument(
        "--t-points", type=int, default=101, help="Grid points in t for prediction export."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="burgers_solution.npz",
        help="Output .npz file for predicted solution grid.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    return parser.parse_args()


def build_problem(nu: float, args: argparse.Namespace):
    geom = dde.geometry.Interval(-1.0, 1.0)
    timedomain = dde.geometry.TimeDomain(0.0, 1.0)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    def pde(x, y):
        u = y
        u_x = dde.grad.jacobian(y, x, i=0, j=0)
        u_t = dde.grad.jacobian(y, x, i=0, j=1)
        u_xx = dde.grad.hessian(y, x, component=0, i=0, j=0)
        return u_t + u * u_x - nu * u_xx

    def boundary_x(x, on_boundary):
        return on_boundary and (np.isclose(x[0], -1.0) or np.isclose(x[0], 1.0))

    bc = dde.icbc.DirichletBC(geomtime, lambda x: np.zeros((len(x), 1)), boundary_x)

    ic = dde.icbc.IC(
        geomtime,
        lambda x: -np.sin(np.pi * x[:, 0:1]),
        lambda _, on_initial: on_initial,
    )

    data = dde.data.TimePDE(
        geomtime,
        pde,
        [bc, ic],
        num_domain=args.num_domain,
        num_boundary=args.num_boundary,
        num_initial=args.num_initial,
        num_test=args.num_test,
    )

    layers = [2] + [args.width] * args.depth + [1]
    net = dde.nn.FNN(layers, "tanh", "Glorot normal")
    model = dde.Model(data, net)
    return model


def export_predictions(model: dde.Model, args: argparse.Namespace) -> None:
    x = np.linspace(-1.0, 1.0, args.x_points)
    t = np.linspace(0.0, 1.0, args.t_points)
    x_mesh, t_mesh = np.meshgrid(x, t)
    xt = np.hstack([x_mesh.reshape(-1, 1), t_mesh.reshape(-1, 1)])
    u_pred = model.predict(xt).reshape(args.t_points, args.x_points)

    np.savez(args.out, x=x, t=t, u=u_pred)
    print(f"Saved predicted grid to {args.out}")
    print(f"u.shape = {u_pred.shape}")


def main() -> None:
    args = parse_args()
    dde.config.set_random_seed(args.seed)

    if dde.backend.backend_name != "pytorch":
        raise RuntimeError(
            f"Current DeepXDE backend is '{dde.backend.backend_name}'. "
            "Use PyTorch backend via DDE_BACKEND=pytorch or ~/.deepxde/config.json."
        )

    print(f"Backend: {dde.backend.backend_name}")
    print("Training Burgers PINN...")

    model = build_problem(args.nu, args)

    model.compile("adam", lr=args.lr)
    model.train(iterations=args.adam_iters, display_every=args.display_every)

    if args.use_lbfgs:
        print("Running L-BFGS fine-tuning...")
        model.compile("L-BFGS")
        model.train()

    export_predictions(model, args)
    print("Done.")


if __name__ == "__main__":
    main()
