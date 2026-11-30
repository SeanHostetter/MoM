import numpy as np
import scipy.linalg

from .physics import EPSILON_0


def solve_mom(conductor_geo, phi_src):
    fld_centroids = conductor_geo.triangles_center
    fld_areas = conductor_geo.area_faces
    N = len(conductor_geo.faces)

    c_i = fld_centroids[:, np.newaxis, :]
    c_j = fld_centroids[np.newaxis, :, :]
    dist = np.linalg.norm(c_i - c_j, axis=-1)

    # Off-diagonal: point charge approximation Z_ij = A_j / (4 * pi * epsilon_0 * |r_i - r_j|)
    np.fill_diagonal(dist, np.inf)
    Z = fld_areas[np.newaxis, :] / (4 * np.pi * EPSILON_0 * dist)

    # Diagonal: equivalent-area disk approximation
    diag_vals = (1 / (4 * np.pi * EPSILON_0)) * 2 * np.sqrt(fld_areas / np.pi)
    np.fill_diagonal(Z, diag_vals)

    # Block matrix system with net zero charge constraint
    # [ Z , -1 ] [ sigma ]   [ -phi_src ]
    # [ A ,  0 ] [  V_0  ] = [    0     ]
    M = np.zeros((N + 1, N + 1))
    M[:N, :N] = Z
    M[:N, N] = -1.0
    M[N, :N] = fld_areas
    M[N, N] = 0.0

    b = np.zeros(N + 1)
    b[:N] = -phi_src
    b[N] = 0.0

    x = scipy.linalg.solve(M, b)
    sigma = x[:N]
    V_0 = x[N]
    return sigma, V_0
