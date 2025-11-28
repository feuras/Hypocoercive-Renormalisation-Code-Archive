#!/usr/bin/env python3
"""
uih_rg_hypo_scan.py

Scan hypocoercive index r = lambda_hyp / lambda_F
under a simple Fisher-compatible RG projection:

    n0 -> n1 -> n2

using random SPD G and antisymmetric J.

Designed to be run with ~22 CPU cores via multiprocessing.Pool.
"""

import numpy as np
import math
import statistics as st
from multiprocessing import Pool, cpu_count


def sample_GJ(n, kappa_max=30.0, rng=None):
    """Sample a random SPD A and antisymmetric J, then set G = -A."""
    if rng is None:
        rng = np.random.default_rng()

    # Log-uniform eigenvalues for A = -G
    vals = np.exp(rng.uniform(0.0, math.log(kappa_max), size=n))
    vals /= vals.min()  # enforce min eigenvalue = 1
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A = Q @ np.diag(vals) @ Q.T  # SPD
    G = -A

    # Random antisymmetric J
    X = rng.normal(size=(n, n))
    J = X - X.T
    J *= 0.3

    return A, G, J


def hypo_index(A, G, J, tol=1e-10):
    """Return (lambda_F, lambda_hyp, r) for given Fisher A = -G and K = G + J."""
    vals = np.linalg.eigvalsh(A)
    lamF = float(vals.min().real)

    K = G + J
    evals = np.linalg.eigvals(K)
    decay = -evals.real
    pos = decay[decay > tol]
    if pos.size == 0:
        # degenerate or unstable, treat as invalid
        return None

    lam_hyp = float(pos.min())
    r = lam_hyp / lamF
    return lamF, lam_hyp, r


def rg_project(A, G, J, keep):
    """
    Project onto the Fisher eigenspace spanned by the 'keep'
    smallest eigenvalues of A, in the Euclidean metric.
    """
    vals, vecs = np.linalg.eigh(A)
    idx = np.argsort(vals)
    idx_keep = idx[:keep]
    P = vecs[:, idx_keep]  # columns orthonormal

    A2 = P.T @ A @ P
    G2 = P.T @ G @ P
    J2 = P.T @ J @ P
    return A2, G2, J2


def single_trial(args):
    """
    One Monte Carlo trial:

      n0 -> n1 -> n2

    returning (r0, r1, r2) or None if something went singular.
    """
    n0, n1, n2, kappa_max, seed = args
    rng = np.random.default_rng(seed)

    A, G, J = sample_GJ(n0, kappa_max=kappa_max, rng=rng)
    out0 = hypo_index(A, G, J)
    if out0 is None:
        return None
    lamF0, lamH0, r0 = out0

    A1, G1, J1 = rg_project(A, G, J, n1)
    out1 = hypo_index(A1, G1, J1)
    if out1 is None:
        return None
    lamF1, lamH1, r1 = out1

    A2, G2, J2 = rg_project(A1, G1, J1, n2)
    out2 = hypo_index(A2, G2, J2)
    if out2 is None:
        return None
    lamF2, lamH2, r2 = out2

    return (r0, r1, r2)


def run_scan(
    N=5000,
    n0=12,
    n1=8,
    n2=4,
    kappa_max=30.0,
    n_workers=22,
):
    """Run many trials in parallel and summarise statistics."""
    print(f"Running {N} trials with dimensions {n0}->{n1}->{n2}, "
          f"kappa_max={kappa_max}, workers={n_workers}")

    seeds = list(range(N))
    args = [(n0, n1, n2, kappa_max, s) for s in seeds]

    if n_workers is None or n_workers <= 0:
        n_workers = cpu_count()

    with Pool(processes=n_workers) as pool:
        results = pool.map(single_trial, args)

    rs0, rs1, rs2 = [], [], []
    up01 = up12 = up02 = 0

    for r_tuple in results:
        if r_tuple is None:
            continue
        r0, r1, r2 = r_tuple
        rs0.append(r0)
        rs1.append(r1)
        rs2.append(r2)
        if r1 > r0:
            up01 += 1
        if r2 > r1:
            up12 += 1
        if r2 > r0:
            up02 += 1

    M = len(rs0)
    if M == 0:
        print("No valid samples.")
        return

    def summary(arr):
        return (min(arr), max(arr), st.mean(arr))

    print(f"Valid samples: {M}/{N}")
    print(f"r0: min, max, mean = {summary(rs0)}")
    print(f"r1: min, max, mean = {summary(rs1)}")
    print(f"r2: min, max, mean = {summary(rs2)}")
    print(f"r1 > r0 in {up01} cases")
    print(f"r2 > r1 in {up12} cases")
    print(f"r2 > r0 in {up02} cases")


if __name__ == "__main__":
    run_scan(
        N=5000,
        n0=12,
        n1=8,
        n2=4,
        kappa_max=30.0,
        n_workers=22,
    )
