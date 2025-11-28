#!/usr/bin/env python3
"""
UIH hypocoercive index RG scan (multi scale, multi core).

This script:

  * samples random finite dimensional UIH generators K = G + J,
    with Fisher operator A = -G having log uniform spectrum,

  * performs a Fisher compatible RG step by projecting onto the eigenspace
    of the k smallest eigenvalues of A,

  * tracks the hypocoercive index r = lambda_hyp / lambda_F across
    several RG scales n0 -> n1 -> n2 -> ...,

  * aggregates statistics over many random samples, using multiprocessing.

Intended to be run on a multi core machine with 22 workers by default.
"""

import math
import statistics as st
from multiprocessing import Pool, cpu_count

import numpy as np


# ---------- UIH sampling utilities ----------

def sample_GJ(n, kappa_max=30.0, j_scale=0.3, rng=None):
    """
    Sample a random Fisher operator A and UIH pair (G, J) in dimension n.

    A is constructed with eigenvalues log uniform in [1, kappa_max],
    then rescaled so that the smallest eigenvalue is exactly 1.

    G = -A, J is a random antisymmetric matrix scaled by j_scale.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Log uniform eigenvalues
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


def hypo_index(A, G, J, tol=1e-10):
    """
    Compute Fisher gap lambda_F, hypocoercive rate lambda_hyp,
    and index r = lambda_hyp / lambda_F for K = G + J.

    Returns (lambda_F, lambda_hyp, r) or None if no decaying modes are found.
    """
    vals = np.linalg.eigvalsh(A)
    lamF = float(vals.min().real)

    K = G + J
    evals = np.linalg.eigvals(K)
    decay = -evals.real
    pos = decay[decay > tol]
    if pos.size == 0:
        return None

    lam_hyp = float(pos.min())
    r = lam_hyp / lamF
    return lamF, lam_hyp, r


def rg_project(A, G, J, keep):
    """
    Fisher compatible RG projection onto the 'keep' slowest Fisher modes.

    A is symmetric positive definite. We diagonalise A, take the 'keep'
    smallest eigenvalues, and project (A, G, J) into that subspace.
    """
    vals, vecs = np.linalg.eigh(A)
    idx = np.argsort(vals)
    idx_keep = idx[:keep]
    P = vecs[:, idx_keep]

    A2 = P.T @ A @ P
    G2 = P.T @ G @ P
    J2 = P.T @ J @ P
    return A2, G2, J2


# ---------- Single trial ----------

def single_trial(args):
    """
    Perform one full RG trajectory for a random UIH generator.

    Args:
        n_list: tuple of dimensions (n0, n1, ..., nL) with n0 > n1 > ...,
        kappa_max: condition number bound for A,
        j_scale: scale of antisymmetric part J,
        seed: integer seed for RNG.

    Returns:
        (r_values, lambdaF_values) or None on failure.
    """
    n_list, kappa_max, j_scale, seed = args
    rng = np.random.default_rng(seed)

    n0 = n_list[0]
    A, G, J = sample_GJ(n0, kappa_max=kappa_max, j_scale=j_scale, rng=rng)

    r_vals = []
    lamF_vals = []

    A_k, G_k, J_k = A, G, J
    current_dim = n0

    for keep in n_list:
        if keep < current_dim:
            A_k, G_k, J_k = rg_project(A_k, G_k, J_k, keep)
            current_dim = keep

        out = hypo_index(A_k, G_k, J_k)
        if out is None:
            return None
        lamF, lamH, r = out
        lamF_vals.append(lamF)
        r_vals.append(r)

    return r_vals, lamF_vals


# ---------- Scan driver ----------

def run_scan(
    N=50000,
    n_list=(16, 12, 8, 4),
    kappa_max=30.0,
    j_scale=0.3,
    n_workers=22,
):
    """
    Run N random UIH samples and RG trajectories, using up to n_workers cores.

    Prints summary statistics for r at each RG level, monotonicity counts,
    UV to IR comparisons, and a simple correlation corr(r0, r_IR - r0).

    Returns:
        r_matrix: list of [r0, r1, ..., rL] for each valid sample,
        lamF_matrix: same for lambda_F.
    """
    print(
        f"Running {N} trials with dims {n_list}, "
        f"kappa_max={kappa_max}, j_scale={j_scale}, workers={n_workers}"
    )

    seeds = list(range(N))
    args = [(n_list, kappa_max, j_scale, s) for s in seeds]

    if n_workers is None or n_workers <= 0:
        n_workers = cpu_count()

    with Pool(processes=n_workers) as pool:
        results = pool.map(single_trial, args)

    r_matrix = []
    lamF_matrix = []
    for res in results:
        if res is None:
            continue
        r_vals, lamF_vals = res
        r_matrix.append(r_vals)
        lamF_matrix.append(lamF_vals)

    M = len(r_matrix)
    if M == 0:
        print("No valid samples.")
        return [], []

    L = len(n_list)
    print(f"Valid samples: {M}/{N}")

    # r statistics at each level
    for level in range(L):
        col = [r_list[level] for r_list in r_matrix]
        rmin, rmax, rmean = min(col), max(col), st.mean(col)
        print(
            f"Level {level} (dim={n_list[level]}): "
            f"r min={rmin:.6f}, max={rmax:.6f}, mean={rmean:.6f}"
        )

    # monotonicity between successive levels
    up_counts = [0] * (L - 1)
    down_counts = [0] * (L - 1)
    same_counts = [0] * (L - 1)

    for r_vals in r_matrix:
        for i in range(L - 1):
            if r_vals[i + 1] > r_vals[i]:
                up_counts[i] += 1
            elif r_vals[i + 1] < r_vals[i]:
                down_counts[i] += 1
            else:
                same_counts[i] += 1

    for i in range(L - 1):
        print(
            f"Level {i}->{i+1}: "
            f"r_up={up_counts[i]}, "
            f"r_down={down_counts[i]}, "
            f"r_same={same_counts[i]}"
        )

    # overall UV to IR comparison
    up_uv_ir = sum(1 for r_vals in r_matrix if r_vals[-1] > r_vals[0])
    down_uv_ir = sum(1 for r_vals in r_matrix if r_vals[-1] < r_vals[0])
    same_uv_ir = M - up_uv_ir - down_uv_ir
    print(
        f"UV->IR (0->{L-1}): "
        f"r_up={up_uv_ir}, r_down={down_uv_ir}, r_same={same_uv_ir}"
    )

    # correlation between r0 and net change r_IR - r0
    r0 = np.array([row[0] for row in r_matrix])
    rIR = np.array([row[-1] for row in r_matrix])
    delta = rIR - r0
    corr = float(np.corrcoef(r0, delta)[0, 1])
    print(f"Corr(r0, rIR - r0) = {corr:.6f}")

    return r_matrix, lamF_matrix


if __name__ == "__main__":
    # Default large scale run.
    # You can start with smaller N (e.g. 5000) to sanity check.
    r_matrix, lamF_matrix = run_scan(
        N=100000,
        n_list=(32, 28, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 1),
        kappa_max=30.0,
        j_scale=0.3,
        n_workers=22,
    )
