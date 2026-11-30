import argparse
from pathlib import Path

import numpy as np
import trimesh

from emsolver import calc_source_potential, render_results, solve_mom

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MESH = ROOT_DIR / "assets" / "meshes" / "strange_geo.stl"


def resolve_mesh_path(path_str):
    p = Path(path_str)
    if p.exists():
        return p
    candidate = ROOT_DIR / "assets" / "meshes" / path_str
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Conductor mesh not found: {path_str}")


def main():
    ap = argparse.ArgumentParser(description="3D Electrostatic Method of Moments (MoM) solver")
    ap.add_argument(
        "--conductor",
        default=str(DEFAULT_MESH),
        help="Path or filename of conductor STL mesh (default: assets/meshes/strange_geo.stl)",
    )
    ap.add_argument("--rho", type=float, default=1e-6, help="Source volume charge density (C/m^3)")
    ap.add_argument("--source-radius", type=float, default=0.5, help="Source sphere radius (m)")
    ap.add_argument(
        "--source-pos",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 3.5],
        metavar=("X", "Y", "Z"),
        help="Source sphere center position",
    )
    ap.add_argument("--save", default=None, help="Save screenshot to path instead of opening window")
    ap.add_argument("--no-plot", action="store_true", help="Skip 3D visualization")
    args = ap.parse_args()

    print("Initializing MoM solver...")
    source_geo = trimesh.creation.uv_sphere(args.source_radius)
    source_geo.apply_translation(args.source_pos)

    mesh_path = resolve_mesh_path(args.conductor)
    print(f"Loading conductor mesh: {mesh_path.name}")
    conductor_geo = trimesh.load(mesh_path)
    conductor_geo.apply_translation([0, 0, 0])
    rotation_matrix = trimesh.transformations.rotation_matrix(3 * np.pi / 2, [1, 0, 0])
    conductor_geo.apply_transform(rotation_matrix)

    if not isinstance(conductor_geo, trimesh.Trimesh):
        conductor_geo = conductor_geo.dump(concatenate=True)
    trimesh.repair.fix_normals(conductor_geo)

    print("Calculating source potential on conductor...")
    phi_src = calc_source_potential(conductor_geo.triangles_center, source_geo, args.rho)

    print("Assembling and solving MoM system...")
    sigma, V_0 = solve_mom(conductor_geo, phi_src)

    print("----------------------------------------------------------")
    print(f"V_0 (Conductor Potential) = {V_0:.4f} V")
    q_net = np.sum(sigma * conductor_geo.area_faces)
    print(f"Net induced charge check  = {q_net:.4e} C (should be ~0)")
    print("----------------------------------------------------------")

    if not args.no_plot:
        render_results(source_geo, conductor_geo, sigma, args.rho, save_path=args.save)


if __name__ == "__main__":
    main()
