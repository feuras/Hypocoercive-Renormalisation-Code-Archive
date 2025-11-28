#!/usr/bin/env python3
"""
UIH RG contraction test with explicit non-UIH error.

This script:

  - samples random finite dimensional UIH generators K = G + J
    with Fisher operator A = -G having log-uniform spectrum,

  - adds a random "non-UIH" error matrix E, scaled so that
    ||E||_F = e_scale * ||K||_F at the UV scale,

  - applies Fisher-compatible RG by projecting onto the slowest
    Fisher modes along a dimension ladder,

  - tracks how the error contracts in Frobenius norm across RG:

        e_norm[level] = ||E_level||_F / ||E_0||_F

    and how large it is relative to the UIH part:

        rel_norm[level] = ||E_level||_F / ||K_level||_F

  - aggregates statistics over many random samples using multiprocessing.
"""

import math
import statistics as st
from multiprocessing import Pool, cpu_count

import numpy as np


# ---------- UIH sampling utilities ----------

def sample_GJ(n, kappa_max=30.0, j_scale=0.3, rng=None):
    """
    Sample a random Fisher operator A and UIH pair (G, J) in dimension n.

    A is constructed with eigenvalues log-uniform in [1, kappa_max],
    then rescaled so that the smallest eigenvalue is exactly 1.

    G = -A, J is a random antisymmetric matrix scaled by j_scale.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Log-uniform eigenvalues
    vals = np.exp(rng.uniform(0.0, math.log(kappa_max), size=n))
    vals /= vals.min()  # ensure min eigenvalue = 1

    # Random orthogonal basis
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A = Q @ np.diag(vals) @ Q.T

    G = -A

    # Random antisymmetric J
    X = rng.normal(size=(n, n))
    J = X - X.T
    J *= j_scale

    return A, G, J


def rg_project(A, G, J, E, keep):
    """
    Fisher-compatible RG projection onto the 'keep' slowest Fisher modes.

    A is symmetric positive definite. We diagonalise A, take the 'keep'
    smallest eigenvalues, and project (A, G, J, E) into that subspace.
    """
    vals, vecs = np.linalg.eigh(A)
    idx = np.argsort(vals)
    idx_keep = idx[:keep]
    P = vecs[:, idx_keep]

    A2 = P.T @ A @ P
    G2 = P.T @ G @ P
    J2 = P.T @ J @ P
    E2 = P.T @ E @ P
    return A2, G2, J2, E2


# ---------- Single trial with error ----------

def single_trial_error(args):
    """
    Perform one full RG trajectory for K = G + J plus error E.

    Args:
        n_list: tuple of dimensions (n0, n1, ..., nL) with n0 > n1 > ...,
        kappa_max: condition number bound for A,
        j_scale: scale of antisymmetric part J,
        e_scale: initial error size as fraction of ||K||_F,
        seed: integer seed for RNG.

    Returns:
        (e_norms, rel_norms) or None on failure.

        e_norms[level] = ||E_level||_F / ||E_0||_F
        rel_norms[level] = ||E_level||_F / ||K_level||_F
    """
    n_list, kappa_max, j_scale, e_scale, seed = args
    rng = np.random.default_rng(seed)

    n0 = n_list[0]

    # Sample UIH base K = G + J
    A, G, J = sample_GJ(n0, kappa_max=kappa_max, j_scale=j_scale, rng=rng)
    K = G + J

    # Sample random full error matrix and scale it relative to ||K||_F
    X = rng.normal(size=(n0, n0))
    K_norm = np.linalg.norm(K, ord="fro")
    X_norm = np.linalg.norm(X, ord="fro")
    if X_norm == 0 or K_norm == 0:
        return None

    E0 = (e_scale * K_norm / X_norm) * X

    # Initial norms
    E_k = E0.copy()
    A_k, G_k, J_k = A.copy(), G.copy(), J.copy()
    K_k = K.copy()

    E0_norm = np.linalg.norm(E0, ord="fro")

    e_norms = []
    rel_norms = []

    current_dim = n0

    for idx, keep in enumerate(n_list):
        if keep < current_dim:
            A_k, G_k, J_k, E_k = rg_project(A_k, G_k, J_k, E_k, keep)
            K_k = G_k + J_k
            current_dim = keep

        Ek_norm = np.linalg.norm(E_k, ord="fro")
        Kk_norm = np.linalg.norm(K_k, ord="fro")

        # Sanity: avoid division by zero, though Kk_norm should never be zero
        if E0_norm == 0 or Kk_norm == 0:
            return None

        e_norms.append(Ek_norm / E0_norm)
        rel_norms.append(Ek_norm / Kk_norm)

    return e_norms, rel_norms


# ---------- Scan driver ----------

def run_error_scan(
    N=50000,
    n_list=(32, 28, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 1),
    kappa_max=30.0,
    j_scale=0.3,
    e_scale=0.5,
    n_workers=22,
):
    """
    Run N random UIH-plus-error samples and RG trajectories.

    Prints summary statistics for:

      - e_norm[level] = ||E_level||_F / ||E_0||_F
      - rel_norm[level] = ||E_level||_F / ||K_level||_F

    and monotonicity counts for e_norm across RG levels.

    Returns:
        e_norm_matrix: list of [e_norm_0, ..., e_norm_L] for each valid sample,
        rel_norm_matrix: list of [rel_0, ..., rel_L] for each valid sample.
    """
    print(
        f"Running {N} trials with dims {n_list}, "
        f"kappa_max={kappa_max}, j_scale={j_scale}, "
        f"e_scale={e_scale}, workers={n_workers}"
    )

    seeds = list(range(N))
    args = [(n_list, kappa_max, j_scale, e_scale, s) for s in seeds]

    if n_workers is None or n_workers <= 0:
        n_workers = cpu_count()

    with Pool(processes=n_workers) as pool:
        results = pool.map(single_trial_error, args)

    e_norm_matrix = []
    rel_norm_matrix = []
    for res in results:
        if res is None:
            continue
        e_norms, rel_norms = res
        e_norm_matrix.append(e_norms)
        rel_norm_matrix.append(rel_norms)

    M = len(e_norm_matrix)
    if M == 0:
        print("No valid samples.")
        return [], []

    L = len(n_list)
    print(f"Valid samples: {M}/{N}")

    # Stats for e_norm
    print("\nError norm contraction (absolute, relative to UV E0):")
    for level in range(L):
        col = [row[level] for row in e_norm_matrix]
        emin, emax, emean = min(col), max(col), st.mean(col)
        print(
            f"Level {level} (dim={n_list[level]}): "
            f"||E_k||/||E_0|| min={emin:.6f}, "
            f"max={emax:.6f}, mean={emean:.66f}"
        )

    # Stats for rel_norm
    print("\nError size relative to UIH part K:")
    for level in range(L):
        col = [row[level] for row in rel_norm_matrix]
        rmin, rmax, rmean = min(col), max(col), st.mean(col)
        print(
            f"Level {level} (dim={n_list[level]}): "
            f"||E_k||/||K_k|| min={rmin:.6f}, "
            f"max={rmax:.6f}, mean={rmean:.6f}"
        )

    # Monotonicity of e_norm between successive levels
    print("\nMonotonicity of ||E_k||/||E_0|| per RG step:")
    up_counts = [0] * (L - 1)
    down_counts = [0] * (L - 1)
    same_counts = [0] * (L - 1)

    for row in e_norm_matrix:
        for i in range(L - 1):
            if row[i + 1] > row[i]:
                up_counts[i] += 1
            elif row[i + 1] < row[i]:
                down_counts[i] += 1
            else:
                same_counts[i] += 1

    for i in range(L - 1):
        print(
            f"Level {i}->{i+1}: "
            f"up={up_counts[i]}, "
            f"down={down_counts[i]}, "
            f"same={same_counts[i]}"
        )

    # UV to IR contraction of absolute error norm
    up_uv_ir = sum(1 for row in e_norm_matrix if row[-1] > row[0])
    down_uv_ir = sum(1 for row in e_norm_matrix if row[-1] < row[0])
    same_uv_ir = M - up_uv_ir - down_uv_ir
    print(
        f"\nUV->IR (0->{L-1}) for ||E_k||/||E_0||: "
        f"up={up_uv_ir}, down={down_uv_ir}, same={same_uv_ir}"
    )

    return e_norm_matrix, rel_norm_matrix


if __name__ == "__main__":
    # Default large scale run.
    # You can reduce N to sanity check first.
    e_norm_matrix, rel_norm_matrix = run_error_scan(
        N=100000,
        n_list=(32, 28, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 1),
        kappa_max=30.0,
        j_scale=0.3,
        e_scale=0.5,
        n_workers=22,
    )
