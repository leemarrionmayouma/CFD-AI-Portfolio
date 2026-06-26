# OpenFOAM Cavity Tutorial Workflow
This document captures the validated install, run, and visualization workflow used for the OpenFOAM cavity tutorial.

## 1) Install OpenFOAM
```sh
brew tap gerlero/openfoam
brew install gerlero/openfoam/openfoam
```

## 2) Verify OpenFOAM installation
```sh
openfoam -help
```

## 3) Run the cavity tutorial case
Copy the tutorial case from:
- `$FOAM_TUTORIALS/incompressible/icoFoam/cavity/cavity`

Inside the copied case directory:
```sh
blockMesh > log.blockMesh 2>&1
icoFoam > log.icoFoam 2>&1
```

Validation criteria:
- `log.blockMesh` ends with `End`
- `log.icoFoam` reaches `Time = 0.5` and ends with `End`

## 4) Prepare ParaView integration
From the case directory:
```sh
paraFoam -touch
```
This creates the `.OpenFOAM` helper file.

## 5) Install ParaView (if needed)
```sh
brew install --cask paraview
```

## 6) Launch visualization (recommended method)
```sh
openfoam -c 'cd <case_dir> && paraFoam -builtin'
```

## 7) Visualize results in ParaView
1. Select the loaded dataset in the Pipeline Browser.
2. Click **Apply**.
3. Set coloring to `U Magnitude` (velocity) or `p` (pressure).
4. Move to the final timestep (`0.5`).
5. Optional: add `Filters -> Slice` to inspect internal flow.

## Notes
- If opening `.OpenFOAM` directly is unreliable, use `paraFoam -builtin`.
- Use `Ctrl+C` in the terminal to stop foreground OpenFOAM/ParaView launches when applicable.

## 8) DeepXDE Burgers PINN workflow (PyTorch backend)
Two helper scripts are available in the repository root:
- `burgers_pinn_deepxde.py`: trains a 1D time-dependent Burgers PINN and exports predictions to `.npz`.
- `plot_burgers_solution.py`: loads the `.npz` and generates a heatmap image.

### Prerequisites
Install dependencies in your Python environment:
```sh
python3 -m pip install --user deepxde torch numpy matplotlib
```

### Run training and export predictions
Quick verification run:
```sh
python3 burgers_pinn_deepxde.py \
  --adam-iters 400 \
  --num-domain 800 \
  --num-boundary 120 \
  --num-initial 120 \
  --num-test 400 \
  --display-every 100 \
  --out burgers_solution_verify.npz
```

Fuller run:
```sh
python3 burgers_pinn_deepxde.py \
  --adam-iters 8000 \
  --num-domain 12000 \
  --num-boundary 1200 \
  --num-initial 1200 \
  --num-test 4000 \
  --display-every 1000 \
  --use-lbfgs \
  --out burgers_solution.npz
```

### Visualize saved output
```sh
python3 plot_burgers_solution.py burgers_solution_verify.npz --out burgers_solution_verify.png
```

You can also visualize a full run result:
```sh
python3 plot_burgers_solution.py burgers_solution.npz --out burgers_solution.png
```

### Latest verification results
The implementation was verified end-to-end with the quick run above:
- Backend used: `pytorch`
- Training completed successfully and exported: `burgers_solution_verify.npz`
- Saved arrays:
  - `x`: shape `(256,)`
  - `t`: shape `(101,)`
  - `u`: shape `(101, 256)`
- Visualization completed successfully and exported: `burgers_solution_verify.png`
