# Electrostatic Method of Moments Solver

A small 3D electrostatic solver that computes the surface charge induced on an ungrounded conductor by a nearby uniformly charged volume. The conductor is any triangulated STL mesh; the source potential is evaluated as a surface integral via the divergence theorem, and the induced charge is found by solving a dense MoM system with a net-zero-charge constraint.

![Induced charge on an icosphere conductor](assets/images/simple_icospheres_test.png)

*Induced surface charge on a spherical conductor (left) next to a charged source sphere (right, wireframe), with potential shown on orthogonal slices.*

## Structure

- `main.py` - CLI entry point
- `emsolver/physics.py` - source potential and total field evaluation
- `emsolver/mom.py` - MoM matrix assembly and solve
- `emsolver/render.py` - PyVista visualization
- `assets/meshes/` - example conductor meshes (`icosphere_medium.stl`, `munky.stl`, `strange_geo.stl`)
- `docs/` - derivation of the method (`mom_explanation.md`) and a write-up PDF

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
python main.py --conductor icosphere_medium.stl
python main.py --conductor munky.stl --rho 2e-6 --source-pos 0 0 4
python main.py --conductor icosphere_medium.stl --save result.png
```

`--conductor` accepts a path or a filename in `assets/meshes/`. Other options: `--rho` (source charge density, C/m^3), `--source-radius`, `--source-pos X Y Z`, `--no-plot`.

The system matrix is dense (N x N for N triangles), so memory grows quickly: `strange_geo.stl` (~13k triangles) needs around 1.5 GB just for the matrix.

## Notes

See [docs/MoM_Presentation.pdf](docs/MoM_Presentation.pdf) for deeper derivation and visual explanation.
