#!/usr/bin/env python3
"""
02_rg_rho_u_ring_block_vs_random.py

Real-space RG on the linear ρ–u ring with Fisher-compatible block averaging
versus random coarse graining.

Model (real-space, periodic ring of N sites):

    ∂t ρ = D_rho L ρ − c D u
    ∂t u = D_u   L u − c D ρ

with discrete Laplacian L and central derivative D,

    (L f)_i = f_{i+1} − 2 f_i + f_{i−1},
    (D f)_i = (f_{i+1} − f_{i−1}) / 2,

indices taken modulo N. We assemble K on R^{2N} in the coordinate order

    x = (ρ_0,…,ρ_{N−1}, u_0,…,u_{N−1}),

as

    K =
        [ D_rho L      −c D ]
        [ −c D         D_u L ].

The symmetric part G = (K + Kᵀ)/2 = diag(D_rho L, D_u L) is negative
semidefinite; J = (K − Kᵀ)/2 is real skew.

On each RG step we:

  1. Construct a coisometry R_good implementing block averaging over
     adjacent sites, separately for ρ and u:

         ρ'_j = (ρ_{2j} + ρ_{2j+1}) / sqrt(2),   j = 0,…,N/2−1,
         u'_j = (u_{2j} + u_{2j+1}) / sqrt(2).

     This gives R_good ∈ R^{2(N/2) × 2N} with R_good R_goodᵀ = I.

  2. Construct a “bad” random coisometry R_bad with orthonormal rows,
     drawn from a Gaussian ensemble and orthonormalised by QR.

  3. For each R (good and bad), form a coarse generator

         K_raw' = R K Rᵀ,
         G_raw' = (K_raw' + K_raw'ᵀ)/2,

     compute the Fisher gap λ_F' as the smallest positive eigenvalue
     of −G_raw', and rescale time to keep the Fisher gap fixed:

         s = λ_F / λ_F',   K' = s K_raw',

     where λ_F is the Fisher gap before the RG step. This is the
     “entropy clock” rescaling.

  4. Compute, for each K and K', the hypocoercive rate λ_hyp and index

         r = λ_hyp / λ_F,

     with λ_hyp defined as the smallest positive −Re λ over eigenvalues
     of K.

We start from a moderate N and iterate block RG until the lattice is
small (N < 8), tracking r_good and r_bad over steps.

Usage (no arguments, default N = 256, D_rho = 0.2, D_u = 0.1, c = 1):

    py 02_rg_rho_u_ring_block_vs_random.py

This writes a summary file:

    02_rg_rho_u_ring_block_vs_random_output.npz

containing N_list, r_good_list, r_bad_list and λ_F at each step.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np


@dataclass
class ModelParams:
    N: int
    D_rho: float
    D_u: float
    c: float


def build_L_and_D(N: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build discrete Laplacian L and central derivative D on an N-site ring.

    L f_i = f_{i+1} − 2 f_i + f_{i−1}
    D f_i = (f_{i+1} − f_{i−1}) / 2

    with periodic wrap.
    """
    I = np.eye(N)
    L = np.roll(I, +1, axis=1) - 2.0 * I + np.roll(I, -1, axis=1)
    D = 0.5 * (np.roll(I, -1, axis=1) - np.roll(I, +1, axis=1))
    return L, D


def build_K_real_space(params: ModelParams) -> np.ndarray:
    """
    Build the 2N×2N real-space generator K for the ρ–u ring.

    Coordinate order: (ρ_0,…,ρ_{N−1}, u_0,…,u_{N−1}).
    """
    N = params.N
    D_rho = params.D_rho
    D_u = params.D_u
    c = params.c

    L, D = build_L_and_D(N)

    K = np.zeros((2 * N, 2 * N), dtype=float)

    # Top-left: D_rho L
    K[0:N, 0:N] = D_rho * L
    # Bottom-right: D_u L
    K[N:2 * N, N:2 * N] = D_u * L
    # Cross blocks: −c D
    K[0:N, N:2 * N] = -c * D
    K[N:2 * N, 0:N] = -c * D

    return K


def decompose_G_from_K(K: np.ndarray) -> np.ndarray:
    """
    Extract the symmetric part G = (K + Kᵀ)/2.
    """
    return 0.5 * (K + K.T)


def fisher_gap_from_G(G: np.ndarray, tol: float = 1e-10) -> float:
    """
    Compute the Fisher gap λ_F = smallest positive eigenvalue of −G.

    Zero eigenvalues correspond to conserved modes (constant ρ, constant u).
    """
    eigvals = np.linalg.eigvalsh(-G)
    positive = eigvals[eigvals > tol]
    if positive.size == 0:
        return 0.0
    return float(np.min(positive))


def hypocoercive_rate_from_K(K: np.ndarray, tol: float = 1e-12) -> float:
    """
    Compute λ_hyp = smallest positive −Re λ over eigenvalues of K.

    For a stable K, all nonzero eigenvalues have negative real part.
    """
    eigvals = np.linalg.eigvals(K)
    re = np.real(eigvals)
    negative = re[re < -tol]
    if negative.size == 0:
        return 0.0
    lambda_max_re = np.max(negative)  # closest to zero from the left
    return -float(lambda_max_re)


def build_R_block(N: int) -> np.ndarray:
    """
    Build Fisher-compatible block-averaging R_good ∈ R^{2(N/2) × 2N}.

    For each block j = 0,…,N/2−1:

        ρ'_j = (ρ_{2j} + ρ_{2j+1}) / sqrt(2)
        u'_j = (u_{2j} + u_{2j+1}) / sqrt(2).

    The 2(N/2) rows are orthonormal: R_good R_goodᵀ = I.
    """
    if N % 2 != 0:
        raise ValueError("N must be even to build block-averaging R.")
    Nb = N // 2
    dim_fine = 2 * N
    dim_coarse = 2 * Nb

    R = np.zeros((dim_coarse, dim_fine), dtype=float)
    s = 1.0 / np.sqrt(2.0)

    # ρ block rows
    for j in range(Nb):
        row = j
        R[row, 2 * j] = s
        R[row, 2 * j + 1] = s

    # u block rows
    offset_fine = N
    offset_row = Nb
    for j in range(Nb):
        row = offset_row + j
        R[row, offset_fine + 2 * j] = s
        R[row, offset_fine + 2 * j + 1] = s

    # Sanity check: R Rᵀ ≈ I
    RRt = R @ R.T
    if not np.allclose(RRt, np.eye(dim_coarse), atol=1e-10):
        raise RuntimeError("Block R is not numerically orthonormal.")
    return R


def build_R_random(dim_fine: int, dim_coarse: int, rng: np.random.Generator) -> np.ndarray:
    """
    Build a random coisometry R_bad ∈ R^{dim_coarse × dim_fine} with orthonormal rows.

    We draw a Gaussian matrix X ∈ R^{dim_fine × dim_coarse}, compute its QR
    factorisation X = Q R with Q having orthonormal columns, and set

        R_bad = Qᵀ,

    which then has orthonormal rows and maps R^{dim_fine} → R^{dim_coarse}.
    """
    if dim_coarse > dim_fine:
        raise ValueError("dim_coarse must be ≤ dim_fine for a coisometry.")
    X = rng.normal(size=(dim_fine, dim_coarse))
    Q, _ = np.linalg.qr(X)
    R = Q.T  # shape (dim_coarse, dim_fine), R Rᵀ = I
    return R


def rg_step_with_entropy_clock(K: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """
    Perform a single RG step on K using an externally provided R.

    This is a helper that expects the caller to have constructed an
    appropriate R and will:

        1. Compute λ_F_old from G_old = (K + Kᵀ)/2.
        2. Apply R to form K_raw' = R K Rᵀ.
        3. Compute λ_F_new from G_raw' = (K_raw' + K_raw'ᵀ)/2.
        4. Rescale time: K' = (λ_F_old / λ_F_new) K_raw'.

    Returns:
        K_prime      the coarse generator after entropy clock rescaling.
        lambda_F_old λ_F before the RG step.
        lambda_F_new λ_F after coarse graining, before rescaling.
    """
    G_old = decompose_G_from_K(K)
    lambda_F_old = fisher_gap_from_G(G_old)

    # The caller will insert the appropriate R; this function is a template.
    raise NotImplementedError("Use rg_step_good / rg_step_bad wrappers.")


def rg_step(K: np.ndarray, R: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """
    Generic RG step with given coisometry R.

    1. Compute λ_F_old from G_old = (K + Kᵀ)/2.
    2. Compute K_raw' = R K Rᵀ.
    3. Compute λ_F_new from G_raw' = (K_raw' + K_raw'ᵀ)/2.
    4. Rescale time to keep λ_F fixed: K' = (λ_F_old / λ_F_new) K_raw'.

    Returns:
        K_prime      coarse generator after entropy clock rescaling.
        lambda_F_old λ_F before the step.
        lambda_F_new λ_F after coarse graining, before rescaling.
    """
    G_old = decompose_G_from_K(K)
    lambda_F_old = fisher_gap_from_G(G_old)
    if lambda_F_old <= 0.0:
        raise RuntimeError("Non-positive Fisher gap before RG step.")

    K_raw = R @ K @ R.T
    G_raw = decompose_G_from_K(K_raw)
    lambda_F_new = fisher_gap_from_G(G_raw)
    if lambda_F_new <= 0.0:
        raise RuntimeError("Non-positive Fisher gap after coarse graining.")

    s = lambda_F_old / lambda_F_new
    K_prime = s * K_raw
    return K_prime, lambda_F_old, lambda_F_new


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Real-space RG on the ρ–u ring with Fisher-compatible block R "
            "versus random R, tracking the hypocoercive index r."
        )
    )
    parser.add_argument(
        "--N",
        type=int,
        default=256,
        help="Initial number of lattice sites (even). Default: 256.",
    )
    parser.add_argument(
        "--D-rho",
        type=float,
        default=0.2,
        help="Diffusivity for ρ field D_rho. Default: 0.2.",
    )
    parser.add_argument(
        "--D-u",
        type=float,
        default=0.1,
        help="Diffusivity for u field D_u. Default: 0.1.",
    )
    parser.add_argument(
        "--c",
        type=float,
        default=1.0,
        help="Reversible coupling strength c. Default: 1.0.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=12345,
        help="Random seed for R_bad. Default: 12345.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="02_rg_rho_u_ring_block_vs_random_output.npz",
        help=(
            "Path to output .npz file. Default: "
            "02_rg_rho_u_ring_block_vs_random_output.npz"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out).expanduser().resolve()

    if args.N < 8 or args.N % 2 != 0:
        raise ValueError("Initial N must be an even integer ≥ 8.")

    params = ModelParams(
        N=args.N,
        D_rho=args.D_rho,
        D_u=args.D_u,
        c=args.c,
    )

    rng = np.random.default_rng(args.seed)

    # Build initial K at finest scale.
    N_current = params.N
    K_good = build_K_real_space(params)
    K_bad = K_good.copy()

    # Containers for RG flow data.
    N_list = []
    r_good_list = []
    r_bad_list = []
    lambda_F_good_list = []
    lambda_F_bad_list = []

    step = 0
    while N_current >= 8:
        dim_fine = 2 * N_current

        # Compute r for current good and bad generators.
        G_good = decompose_G_from_K(K_good)
        lambda_F_good = fisher_gap_from_G(G_good)
        lambda_hyp_good = hypocoercive_rate_from_K(K_good)
        r_good = lambda_hyp_good / lambda_F_good

        G_bad = decompose_G_from_K(K_bad)
        lambda_F_bad = fisher_gap_from_G(G_bad)
        lambda_hyp_bad = hypocoercive_rate_from_K(K_bad)
        r_bad = lambda_hyp_bad / lambda_F_bad

        N_list.append(N_current)
        r_good_list.append(r_good)
        r_bad_list.append(r_bad)
        lambda_F_good_list.append(lambda_F_good)
        lambda_F_bad_list.append(lambda_F_bad)

        print(f"Step {step}: N = {N_current}")
        print(f"  good RG: λ_F = {lambda_F_good:.8e}, λ_hyp = {lambda_hyp_good:.8e}, r = {r_good:.8f}")
        print(f"  bad  RG: λ_F = {lambda_F_bad:.8e}, λ_hyp = {lambda_hyp_bad:.8e}, r = {r_bad:.8f}")

        # Prepare next K_good and K_bad via RG if we can still coarse-grain.
        if N_current // 2 < 4:
            break

        # Build R_good (block averaging) and R_bad (random).
        R_good = build_R_block(N_current)
        R_bad = build_R_random(dim_fine=dim_fine, dim_coarse=dim_fine // 2, rng=rng)

        # Apply RG with entropy clock separately.
        K_good, lambda_F_old_g, lambda_F_new_g = rg_step(K_good, R_good)
        K_bad, lambda_F_old_b, lambda_F_new_b = rg_step(K_bad, R_bad)

        # Sanity: Fisher gap is preserved after rescaling, up to numerical noise.
        G_good_post = decompose_G_from_K(K_good)
        G_bad_post = decompose_G_from_K(K_bad)
        lambda_F_good_post = fisher_gap_from_G(G_good_post)
        lambda_F_bad_post = fisher_gap_from_G(G_bad_post)
        print(f"    good RG: λ_F(old) = {lambda_F_old_g:.8e}, λ_F(new pre-scale) = {lambda_F_new_g:.8e}, λ_F(post) = {lambda_F_good_post:.8e}")
        print(f"    bad  RG: λ_F(old) = {lambda_F_old_b:.8e}, λ_F(new pre-scale) = {lambda_F_new_b:.8e}, λ_F(post) = {lambda_F_bad_post:.8e}")

        N_current //= 2
        step += 1
        print("")

    # Convert lists to arrays and save.
    N_arr = np.array(N_list, dtype=int)
    r_good_arr = np.array(r_good_list, dtype=float)
    r_bad_arr = np.array(r_bad_list, dtype=float)
    lambda_F_good_arr = np.array(lambda_F_good_list, dtype=float)
    lambda_F_bad_arr = np.array(lambda_F_bad_list, dtype=float)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        N=N_arr,
        r_good=r_good_arr,
        r_bad=r_bad_arr,
        lambda_F_good=lambda_F_good_arr,
        lambda_F_bad=lambda_F_bad_arr,
        D_rho=params.D_rho,
        D_u=params.D_u,
        c=params.c,
        seed=args.seed,
        script="02_rg_rho_u_ring_block_vs_random.py",
        description=(
            "RG flow of the hypocoercive index r on a ρ–u ring under "
            "Fisher-compatible block coarse graining versus random coarse graining."
        ),
    )
    print(f"\nWrote RG flow data to {out_path}")


if __name__ == "__main__":
    main()
