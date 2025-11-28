#!/usr/bin/env python3
"""
05_rg_random_GJ_hypocoercivity_scan.py

Random G + J universality scan in finite dimensions.

Goal: sample a wide class of finite-dimensional metriplectic generators

    K = G + J

with G symmetric negative definite (dissipative Fisher metric sector)
and J real skew (reversible sector), and measure the index

    r = λ_hyp / λ_F,

where

  - λ_F    is the Fisher gap: the smallest eigenvalue of -G,
  - λ_hyp  is the hypocoercive rate: the smallest positive -Re λ
            over eigenvalues λ of K.

We construct -G as a random SPD matrix with controlled spectrum:

  1. Draw eigenvalues d_i for -G from a log-uniform distribution
     in [1, κ_max], renormalising so min d_i = 1.
  2. Draw a random orthogonal matrix Q from the QR factorisation
     of a Gaussian matrix.
  3. Set -G = Q diag(d_i) Qᵀ, so G = -Q diag(d_i) Qᵀ.

We then draw J as a random Gaussian skew-symmetric matrix

    J = (R - Rᵀ) / 2

scaled by a factor J_scale, and form K = G + J.

For each sample we compute:

    eig(-G)          full spectrum of -G,
    λ_F              min eig(-G),
    κ = λ_max / λ_F  condition number of -G,
    eig(K)           spectrum of K,
    λ_hyp            = -max{Re λ : Re λ < 0},
    r = λ_hyp / λ_F.

We record the distribution of r and check numerically that

    r ≥ 1      (hypocoercive enhancement over Fisher gap),
    r ≤ κ      (bounded by Fisher condition number),

for a broad random ensemble of (G, J).

Defaults:

    dim = 6, n_samples = 1000,
    κ_max = 20, J_scale = 1.0.

Usage (no arguments):

    py 05_rg_random_GJ_hypocoercivity_scan.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np


@dataclass
class RandomGJParams:
    dim: int
    n_samples: int
    kappa_max: float
    J_scale: float
    seed: int


def sample_random_G(params: RandomGJParams, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct a random symmetric negative definite G and its SPD partner -G.

    Steps:
      - Draw eigenvalues d_i for -G from log-uniform in [1, kappa_max].
      - Renormalise so min(d_i) = 1.
      - Draw random orthogonal Q from Gaussian QR.
      - Set -G = Q diag(d_i) Qᵀ, G = -(-G).
    """
    dim = params.dim
    log_min, log_max = 0.0, float(np.log(params.kappa_max))
    d = np.exp(rng.uniform(log_min, log_max, size=dim))

    # Renormalise so min eigenvalue is exactly 1.
    d /= d.min()
    diag = np.diag(d)

    # Random orthogonal Q from QR of a Gaussian matrix.
    X = rng.normal(size=(dim, dim))
    Q, _ = np.linalg.qr(X)

    minus_G = Q @ diag @ Q.T  # SPD
    G = -minus_G
    return G, minus_G


def sample_random_J(params: RandomGJParams, rng: np.random.Generator) -> np.ndarray:
    """
    Construct a random real skew-symmetric J with controlled scale.

        J = J_scale * (R - Rᵀ) / 2

    where R is a Gaussian matrix.
    """
    dim = params.dim
    R = rng.normal(size=(dim, dim))
    J = (R - R.T) / 2.0
    return params.J_scale * J


def fisher_gap_from_minus_G(minus_G: np.ndarray, tol: float = 1e-10) -> Tuple[float, float, float]:
    """
    Compute Fisher gap λ_F, maximum eigenvalue λ_max and condition number κ of -G.

    minus_G is SPD (up to numerical noise). We use eigvalsh for symmetry.
    """
    eigvals = np.linalg.eigvalsh(minus_G)
    positive = eigvals[eigvals > tol]
    if positive.size == 0:
        raise RuntimeError("minus_G appears non-positive or degenerate.")
    lam_min = float(np.min(positive))
    lam_max = float(np.max(positive))
    kappa = lam_max / lam_min
    return lam_min, lam_max, kappa


def hypocoercive_rate_from_K(K: np.ndarray, tol_zero: float = 1e-12) -> float:
    """
    Compute hypocoercive rate λ_hyp for a real matrix K:

        λ_hyp = smallest positive value of -Re λ,

    where λ ranges over eigenvalues of K with Re λ < 0.

    We assume G is negative definite so K is strictly stable.
    """
    eigvals = np.linalg.eigvals(K)
    re = eigvals.real
    negative = re[re < -tol_zero]
    if negative.size == 0:
        raise RuntimeError("No strictly stable eigenvalues found for K.")
    lambda_max_re = float(np.max(negative))  # closest to zero from the left
    return -lambda_max_re


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Random G + J hypocoercivity scan: sample random symmetric negative definite G and "
            "skew J, form K = G + J, and measure r = λ_hyp / λ_F versus the condition number κ "
            "of -G across an ensemble."
        )
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=6,
        help="Dimension of state space (size of G and J). Default: 6.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=250000,
        help="Number of random (G, J) samples. Default: 1000.",
    )
    parser.add_argument(
        "--kappa-max",
        type=float,
        default=20.0,
        help="Maximum target condition number for -G (approximate). Default: 20.0.",
    )
    parser.add_argument(
        "--J-scale",
        type=float,
        default=1.0,
        help="Scale factor for random skew J. Default: 1.0.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=12345,
        help="Random seed. Default: 12345.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="05_rg_random_GJ_hypocoercivity_scan_output.npz",
        help="Output .npz file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out).expanduser().resolve()

    if args.dim < 2:
        raise ValueError("dim must be at least 2.")
    if args.n_samples < 1:
        raise ValueError("n_samples must be at least 1.")
    if args.kappa_max <= 1.0:
        raise ValueError("kappa_max must be > 1.0.")

    params = RandomGJParams(
        dim=args.dim,
        n_samples=args.n_samples,
        kappa_max=args.kappa_max,
        J_scale=args.J_scale,
        seed=args.seed,
    )

    rng = np.random.default_rng(params.seed)

    lambda_F_arr = np.zeros(params.n_samples, dtype=float)
    lambda_max_arr = np.zeros(params.n_samples, dtype=float)
    kappa_arr = np.zeros(params.n_samples, dtype=float)
    lambda_hyp_arr = np.zeros(params.n_samples, dtype=float)
    r_arr = np.zeros(params.n_samples, dtype=float)

    n_valid = 0
    n_r_lt_1 = 0
    n_r_gt_kappa = 0

    print(
        f"Sampling random G + J generators: dim = {params.dim}, "
        f"n_samples = {params.n_samples}, kappa_max ≈ {params.kappa_max}, J_scale = {params.J_scale}"
    )
    print("")

    for idx in range(params.n_samples):
        G, minus_G = sample_random_G(params, rng)
        J = sample_random_J(params, rng)
        K = G + J

        lam_F, lam_max, kappa = fisher_gap_from_minus_G(minus_G)
        lam_hyp = hypocoercive_rate_from_K(K)

        r = lam_hyp / lam_F

        lambda_F_arr[idx] = lam_F
        lambda_max_arr[idx] = lam_max
        kappa_arr[idx] = kappa
        lambda_hyp_arr[idx] = lam_hyp
        r_arr[idx] = r

        n_valid += 1
        if r < 1.0 - 1e-6:
            n_r_lt_1 += 1
        if r > kappa * (1.0 + 1e-6):
            n_r_gt_kappa += 1

        if (idx + 1) % max(1, params.n_samples // 10) == 0:
            print(
                f"  sample {idx + 1}/{params.n_samples}: "
                f"λ_F = {lam_F:.3e}, κ = {kappa:.2f}, λ_hyp = {lam_hyp:.3e}, r = {r:.3f}"
            )

    if n_valid == 0:
        raise RuntimeError("No valid samples produced; check parameters.")

    r_min = float(np.min(r_arr))
    r_max = float(np.max(r_arr))
    r_mean = float(np.mean(r_arr))
    kappa_min = float(np.min(kappa_arr))
    kappa_max_obs = float(np.max(kappa_arr))

    print("")
    print("Summary over random G + J ensemble:")
    print(f"  valid samples           = {n_valid}")
    print(f"  r: mean = {r_mean:.6f}, min = {r_min:.6f}, max = {r_max:.6f}")
    print(f"  κ: min = {kappa_min:.6f}, max = {kappa_max_obs:.6f}")
    print(f"  violations of r ≥ 1     = {n_r_lt_1}")
    print(f"  violations of r ≤ κ     = {n_r_gt_kappa}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        dim=params.dim,
        n_samples=params.n_samples,
        kappa_max_target=params.kappa_max,
        J_scale=params.J_scale,
        seed=params.seed,
        lambda_F=lambda_F_arr,
        lambda_max=lambda_max_arr,
        kappa=kappa_arr,
        lambda_hyp=lambda_hyp_arr,
        r=r_arr,
        n_valid=n_valid,
        n_r_lt_1=n_r_lt_1,
        n_r_gt_kappa=n_r_gt_kappa,
        script="05_rg_random_GJ_hypocoercivity_scan.py",
        description=(
            "Random G + J hypocoercivity scan: eigenvalues of -G and K = G + J "
            "and index r = λ_hyp / λ_F across a random ensemble of symmetric negative "
            "definite G and skew J."
        ),
    )
    print(f"\nWrote random G + J hypocoercivity data to {out_path}")


if __name__ == "__main__":
    main()
