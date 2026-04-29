import trimesh
import numpy as np
from pathlib import Path
import scipy.linalg
import pyvista as pv

# CONSTANTS
con_src = "strange_geo.stl"
EPSILON_0 = 8.8541878128e-12

def calc_source_potential(fld_centroids, source_geo, rho):
    print("calculating source potential on conductor===============================================")
    src_centroids = source_geo.triangles_center
    src_normals = source_geo.face_normals
    src_areas = source_geo.area_faces

    M = fld_centroids.shape[0]
    K = src_centroids.shape[0]

    fld_centroids_bc = fld_centroids[:, np.newaxis, :]
    src_centroids_bc = src_centroids[np.newaxis, :, :]

    diff = src_centroids_bc - fld_centroids_bc
    dist = np.linalg.norm(diff, axis=-1)

    dist[dist==0] = 1e-12

    # (r' - r) . n'
    src_normals_bc = src_normals[np.newaxis, :, :]
    dot_prod = np.sum(diff * src_normals_bc, axis=-1)

    # integrand approximation: sum( ((r' - r).n') / (2 |r - r') * A)
    integrand = dot_prod / (2 * dist) * src_areas[np.newaxis, :]
    surface_int = np.sum(integrand, axis=1)

    coeff = rho / (4 * np.pi * EPSILON_0)
    phi_src = coeff * surface_int
    return phi_src

def eval_total_field(r_eval, source_geo, rho, conductor_geo, sigma):
    print("Calculating total scalar potential and electric field")
    M = r_eval.shape[0]

    phi_src = calc_source_potential(r_eval, source_geo, rho)

    c_centroids = conductor_geo.triangles_center
    c_areas = conductor_geo.area_faces

    r_target_bc = r_eval[:, np.newaxis, :]
    c_prime_bc = c_centroids[np.newaxis, :]

    c_diff = r_target_bc - c_prime_bc
    c_dist = np.linalg.norm(c_diff, axis=-1)
    c_dist[c_dist == 0] = 1e-12

    # Phi_ind(r) = sum( (sigma_j A_j) / 4 * pi * epsilon_0 * |r - r'|))
    q_j = sigma * c_areas
    phi_ind = np.sum((1 / (4 * np.pi * EPSILON_0)) * q_j[np.newaxis, :] / c_dist, axis=1)
    
    phi_total = phi_src + phi_ind

    # Electric field calculation (E = -\nabla \phi)
    s_centroids = source_geo.triangles_center
    s_normals = source_geo.face_normals
    s_areas = source_geo.area_faces

    coeff_src = rho / (4 * np.pi * EPSILON_0)

    s_c = s_centroids[np.newaxis, :, :]
    v = s_c - r_target_bc
    d = np.linalg.norm(v, axis=-1)
    d[d == 0] = 1e-12
    d_expand = d[:, :, np.newaxis]

    n = s_normals[np.newaxis, :, :]
    v_dot_n = np.sum(v * n, axis=-1)
    v_dot_n_expand = v_dot_n[:, :, np.newaxis]

    grad_src_term = (-n + (v_dot_n_expand * v) / (d_expand**2)) / d_expand
    E_src_integrand = -grad_src_term / 2 * s_areas[np.newaxis, :, np.newaxis]
    E_src = -coeff_src * np.sum(E_src_integrand, axis=1)

    c_dist_expand = c_dist[:, :, np.newaxis]
    E_ind_term = c_diff / (c_dist_expand**3)
    E_ind = np.sum((q_j[np.newaxis, :, np.newaxis] / (4 * np.pi * EPSILON_0)) * E_ind_term, axis=1)

    E_total = E_src + E_ind

    return phi_total, E_total

def render_results(source_geo, conductor_geo, sigma, rho, save_path):
    print("rendering results")
    print("Preparing visualisation meshes...")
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

    X, Y, Z = np.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
    #points = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    grid = pv.StructuredGrid(X, Y, Z)

    print("Evaluating points over grid domain")
    phi_total, E_total = eval_total_field(grid.points, source_geo, rho, conductor_geo, sigma)

    grid = pv.StructuredGrid(X, Y, Z)
    grid.point_data["Potential (V)"] = phi_total
    grid.point_data["Electric Field (V/m)"] = E_total

    # Field slices
    slices = grid.slice_orthogonal()

    # Compute streamlines
    seed_points = source_geo.triangles_center + source_geo.face_normals * 0.05
    seeds = pv.PolyData(seed_points)

        #try:
        #    streamlines = grid.streamlines_from_source(seeds, vectors="Electric Field (V/m)", max_time=100.0, initial_step_length=0.01)
        #except Exception as e:
        #    streamlines = None
    glyphs = grid.glyph(orient="Electric Field (V/m)", scale="Electric Field (V/m)", factor=0.1)

    plotter = pv.Plotter()
    plotter.add_mesh(conductor_mesh, scalars="Surface Charge Density (C/m^2)", cmap="coolwarm")
    plotter.add_mesh(source_mesh, color="white", style="wireframe", label="Source Volume")
    plotter.add_mesh(slices, scalars="Potential (V)", cmap="viridis", opacity=0.75, show_scalar_bar=True)

        #if streamlines is not None and streamlines.n_points > 0:
        #    plotter.add_mesh(streamlines.tube(radius=0.01), color="white", opacity=0.6)
        #else:
        #    plotter.add_mesh(glyphs, color="white", opacity=0.5)

    plotter.add_axes()
    if save_path:
        plotter.screenshot(save_path)
        print(f"Screenshot saved to {save_path}")
    else:
        plotter.show()

def main():
    print('Initializing MoM solver...')

    print("No source geometry defined, generating UV sphere")

    source_geo = trimesh.creation.uv_sphere(0.5)
    source_geo.apply_translation([0, 0, 3.5])
    rho = 1e-6

    print("Loading conductor mesh")
    conductor_geo = trimesh.load(con_src)
    conductor_geo.apply_translation([0, 0, 0])
    angle = 3 * np.pi / 2
    direction = [1, 0, 0]
    rotation_matrix = trimesh.transformations.rotation_matrix(angle, direction)
    conductor_geo.apply_transform(rotation_matrix)

    if not isinstance(conductor_geo, trimesh.Trimesh):
        conductor_geo = conductor_geo.dump(concatenate=True)
    trimesh.repair.fix_normals(conductor_geo)

    fld_centroids = conductor_geo.triangles_center
    phi_src = calc_source_potential(fld_centroids, source_geo, rho)

    print("Assembling MoM impedence matrix=========================================================")
    N = len(conductor_geo.faces)
    fld_areas = conductor_geo.area_faces
    c_i = fld_centroids[:, np.newaxis, :]
    c_j = fld_centroids[np.newaxis, :, :]
    diff = c_i - c_j
    dist = np.linalg.norm(diff, axis=-1)

    #Initialize Z matrix
    Z = np.zeros((N,N))

    # Off-diagonal: Point charge approximation
    # Z_ij = A_j / (4 * pi * epsilon_0 * |r_i - r_j|)
    np.fill_diagonal(dist, np.inf)
    Z_off = fld_areas[np.newaxis, :] / (4 * np.pi * EPSILON_0 * dist)

    # Diagonal: equivalent-area disk approximation
    # Z_ii = 1 / (4 * pi * epsilon_0) * 2 * sqrt(A_i / pi)
    # Z_{ii} = \frac{1}{4 \pi \epsilon_0} \cdot 2 \sqrt{\frac{A_i}{\pi}}
    diag_vals = (1 / (4 * np.pi * EPSILON_0)) * 2 * np.sqrt(fld_areas / np.pi)

    Z = Z_off
    np.fill_diagonal(Z, diag_vals)

    M = np.zeros((N + 1, N + 1))
    M[:N, :N] = Z
    M[:N, N] = -1.0
    M[N, :N] = fld_areas
    M[N, N] = 0.0

    b = np.zeros(N+1)
    b[:N] = -phi_src
    b[N] = 0.0

    x = scipy.linalg.solve(M, b)

    sigma = x[:N]
    V_0 = x[N]

    print("========================================================================================")
    print("MoM complete.")
    print(f"V_0 (Conductor Potential = {V_0:.4f} V")
    q_net = np.sum(sigma * conductor_geo.area_faces)
    print(f"Net induced charge on conductor constraint check = {q_net:.4e} C (should be ~0)")

    import sys
    save_path = ""

    render_results(source_geo, conductor_geo, sigma, rho, save_path)

if __name__ == '__main__':
    main()
