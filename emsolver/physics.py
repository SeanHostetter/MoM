import numpy as np

EPSILON_0 = 8.8541878128e-12


def calc_source_potential(fld_centroids, source_geo, rho):
    src_centroids = source_geo.triangles_center
    src_normals = source_geo.face_normals
    src_areas = source_geo.area_faces

    fld_centroids_bc = fld_centroids[:, np.newaxis, :]
    src_centroids_bc = src_centroids[np.newaxis, :, :]

    diff = src_centroids_bc - fld_centroids_bc
    dist = np.linalg.norm(diff, axis=-1)
    dist[dist == 0] = 1e-12

    # (r' - r) . n'
    src_normals_bc = src_normals[np.newaxis, :, :]
    dot_prod = np.sum(diff * src_normals_bc, axis=-1)

    # Surface integral via divergence theorem: sum( ((r' - r) . n') / (2 |r - r'|) * A )
    integrand = dot_prod / (2 * dist) * src_areas[np.newaxis, :]
    surface_int = np.sum(integrand, axis=1)

    coeff = rho / (4 * np.pi * EPSILON_0)
    return coeff * surface_int


def eval_total_field(r_eval, source_geo, rho, conductor_geo, sigma):
    phi_src = calc_source_potential(r_eval, source_geo, rho)

    c_centroids = conductor_geo.triangles_center
    c_areas = conductor_geo.area_faces

    r_target_bc = r_eval[:, np.newaxis, :]
    c_prime_bc = c_centroids[np.newaxis, :, :]

    c_diff = r_target_bc - c_prime_bc
    c_dist = np.linalg.norm(c_diff, axis=-1)
    c_dist[c_dist == 0] = 1e-12

    # Phi_ind(r) = sum( (sigma_j * A_j) / (4 * pi * epsilon_0 * |r - r'|) )
    q_j = sigma * c_areas
    phi_ind = np.sum((1 / (4 * np.pi * EPSILON_0)) * q_j[np.newaxis, :] / c_dist, axis=1)
    phi_total = phi_src + phi_ind

    # Electric field calculation (E = -grad phi)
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
