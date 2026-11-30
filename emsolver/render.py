import numpy as np
import pyvista as pv

from .physics import eval_total_field


def render_results(source_geo, conductor_geo, sigma, rho, save_path=None):
    print("Preparing visualization meshes...")
    conductor_faces_padded = np.c_[np.full(len(conductor_geo.faces), 3), conductor_geo.faces].flatten()
    conductor_mesh = pv.PolyData(conductor_geo.vertices, conductor_faces_padded)
    conductor_mesh.cell_data["Surface Charge Density (C/m^2)"] = sigma

    source_faces_padded = np.c_[np.full(len(source_geo.faces), 3), source_geo.faces].flatten()
    source_mesh = pv.PolyData(source_geo.vertices, source_faces_padded)

    bounds = conductor_mesh.bounds
    s_bounds = source_mesh.bounds

    b_min = np.minimum(bounds[0::2], s_bounds[0::2]) - 1.0
    b_max = np.maximum(bounds[1::2], s_bounds[1::2]) + 1.0

    x_coords = np.linspace(b_min[0], b_max[0], 25)
    y_coords = np.linspace(b_min[1], b_max[1], 25)
    z_coords = np.linspace(b_min[2], b_max[2], 25)

    X, Y, Z = np.meshgrid(x_coords, y_coords, z_coords, indexing="ij")
    grid = pv.StructuredGrid(X, Y, Z)

    print("Evaluating potential and field over grid...")
    phi_total, E_total = eval_total_field(grid.points, source_geo, rho, conductor_geo, sigma)

    grid.point_data["Potential (V)"] = phi_total
    grid.point_data["Electric Field (V/m)"] = E_total

    slices = grid.slice_orthogonal()

    plotter = pv.Plotter(off_screen=bool(save_path))
    plotter.add_mesh(conductor_mesh, scalars="Surface Charge Density (C/m^2)", cmap="coolwarm")
    plotter.add_mesh(source_mesh, color="white", style="wireframe", label="Source Volume")
    plotter.add_mesh(slices, scalars="Potential (V)", cmap="viridis", opacity=0.75, show_scalar_bar=True)

    plotter.add_axes()
    if save_path:
        plotter.screenshot(save_path)
        print(f"Screenshot saved to {save_path}")
    else:
        plotter.show()
