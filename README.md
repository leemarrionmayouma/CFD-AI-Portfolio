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
