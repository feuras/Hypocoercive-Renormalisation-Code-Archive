#!/usr/bin/env python3
"""
01_rg_rho_u_ring_linear_modes.py

Linear ρ–u ring: hydrodynamic K = G + J on a periodic lattice and
per-mode hypocoercive index r(k).

Default usage (no arguments):

    py 01_rg_rho_u_ring_linear_modes.py

This will run with N = 128, D_rho = 0.2, D_u = 0.1, c = 1.0 and write

    01_rg_rho_u_ring_linear_modes_output.npz

in the current directory.

You can override parameters, output path, and enable plotting with:

    py 01_rg_rho_u_ring_linear_modes.py --N 256 --D-rho 0.2 --D-u 0.1 --c 1.0 --plot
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


def fourier_modes(N: int) -> np.ndarray:
    """
    Return the Fourier wave numbers k_j = 2π j / N for j = 0,…,N−1.
    """
    j = np.arange(N, dtype=float)
    return 2.0 * np.pi * j / float(N)


def laplacian_eigvals(k: np.ndarray) -> np.ndarray:
    """
    Discrete Laplacian eigenvalues for L f_i = f_{i+1} − 2 f_i + f_{i−1}.

    L̂(k) = −4 sin²(k / 2).
    """
    return -4.0 * np.sin(0.5 * k) ** 2


def derivative_eigvals(k: np.ndarray) -> np.ndarray:
    """
    Discrete central derivative eigenvalues for

        (D f)_i = (f_{i+1} − f_{i−1}) / 2.

    D̂(k) = i sin(k).
    """
    return 1j * np.sin(k)


def K_block(lam_L: float, lam_D: complex, params: ModelParams) -> np.ndarray:
    """
    Construct the 2×2 K(k) block in Fourier space for a given mode.

        K(k) =
            [ D_rho L̂(k)        −c D̂(k) ]
            [ −c D̂(k)           D_u L̂(k) ].
    """
    D_rho = params.D_rho
    D_u = params.D_u
    c = params.c

    return np.array(
        [
            [D_rho * lam_L, -c * lam_D],
            [-c * lam_D, D_u * lam_L],
        ],
        dtype=complex,
    )


def fisher_gap_from_Gk(lam_L: float, params: ModelParams) -> float:
    """
    Fisher gap λ_F(k) = min eigenvalue of −G(k) on this mode.

    Since G(k) = diag(D_rho L̂(k), D_u L̂(k)) and L̂(k) ≤ 0 for k ≠ 0,
    we have

        −G(k) = diag(−D_rho L̂(k), −D_u L̂(k))

    with both diagonal entries ≥ 0. The gap is simply

        λ_F(k) = min(D_rho, D_u) * (−L̂(k)).
    """
    if lam_L >= 0:
        # This should only occur at k = 0; caller should skip that mode.
        return 0.0
    return min(params.D_rho, params.D_u) * (-lam_L)


def hypocoercive_rate_from_Kk(Kk: np.ndarray, tol: float = 1e-12) -> float:
    """
    Compute λ_hyp(k) = smallest positive −Re λ over eigenvalues of K(k).

    For these 2×2 blocks all eigenvalues have strictly negative real part
    for k ≠ 0, so this is simply

        λ_hyp(k) = −max(Re λ).
    """
    eigvals = np.linalg.eigvals(Kk)
    re = np.real(eigvals)
    negative = re[re < -tol]
    if negative.size == 0:
        return 0.0
    lambda_max_re = np.max(negative)
    return -lambda_max_re


def compute_mode_data(params: ModelParams) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute λ_F(k), λ_hyp(k) and r(k) for all nonzero Fourier modes.

    Returns:
        k_nonzero   array of k values for j = 1,…,N−1
        lambda_F    λ_F(k) for each k
        lambda_hyp  λ_hyp(k) for each k
        r_vals      r(k) = λ_hyp(k) / λ_F(k)
    """
    k_all = fourier_modes(params.N)
    lam_L_all = laplacian_eigvals(k_all)
    lam_D_all = derivative_eigvals(k_all)

    k_nonzero = k_all[1:]
    lam_L_nonzero = lam_L_all[1:]
    lam_D_nonzero = lam_D_all[1:]

    lambda_F = np.empty_like(k_nonzero, dtype=float)
    lambda_hyp = np.empty_like(k_nonzero, dtype=float)

    for idx, (lam_L, lam_D) in enumerate(zip(lam_L_nonzero, lam_D_nonzero)):
        lam_F = fisher_gap_from_Gk(lam_L, params)
        lambda_F[idx] = lam_F

        Kk = K_block(lam_L, lam_D, params)
        lam_hyp = hypocoercive_rate_from_Kk(Kk)
        lambda_hyp[idx] = lam_hyp

    r_vals = lambda_hyp / lambda_F
    return k_nonzero, lambda_F, lambda_hyp, r_vals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Linear ρ–u ring: compute per-mode Fisher gap λ_F(k), "
            "hypocoercive rate λ_hyp(k), and index r(k) on a periodic lattice."
        )
    )
    parser.add_argument(
        "--N",
        type=int,
        default=512,
        help="Number of lattice sites (periodic ring). Default: 128.",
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
        "--out",
        type=str,
        default="01_rg_rho_u_ring_linear_modes_output.npz",
        help=(
            "Path to output .npz file. Default: "
            "01_rg_rho_u_ring_linear_modes_output.npz"
        ),
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="If set, generate a PDF/PNG plot of r(k) versus k.",
    )
    return parser.parse_args()


def maybe_plot(k_nonzero: np.ndarray, r_vals: np.ndarray, params: ModelParams, r_star_theory: float, out_path: Path) -> None:
    """
    Optionally plot r(k) versus k and save to files next to the .npz output.

    This requires matplotlib. If it is not available, the function
    reports and returns.
    """
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("matplotlib not available; skipping plot generation.")
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_nonzero, r_vals, marker="o", linestyle="none", markersize=3, label="r(k) from spectrum")

    ax.axhline(1.0, color="grey", linestyle="--", linewidth=1.0, label="UV limit r = 1")
    ax.axhline(r_star_theory, color="black", linestyle="-", linewidth=1.0, label=f"IR limit r⋆ = {r_star_theory:.3f}")

    ax.set_xlabel("k")
    ax.set_ylabel("r(k)")
    ax.set_title(f"ρ–u ring: r(k) for N={params.N}, Dρ={params.D_rho}, Du={params.D_u}, c={params.c}")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    pdf_path = out_path.with_suffix(".pdf")
    png_path = out_path.with_suffix(".png")
    fig.tight_layout()
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    print(f"Saved plot to {pdf_path} and {png_path}")


def main() -> None:
    args = parse_args()
    out_path = Path(args.out).expanduser().resolve()

    params = ModelParams(
        N=args.N,
        D_rho=args.D_rho,
        D_u=args.D_u,
        c=args.c,
    )

    if params.N < 4 or params.N % 2 != 0:
        raise ValueError("N should be an even integer ≥ 4 for a sensible ring discretisation.")

    print(f"Computing mode data for N = {params.N}, D_rho = {params.D_rho}, D_u = {params.D_u}, c = {params.c}.")

    k_nonzero, lambda_F, lambda_hyp, r_vals = compute_mode_data(params)

    D_min = min(params.D_rho, params.D_u)
    r_star_theory = (params.D_rho + params.D_u) / (2.0 * D_min)

    r_min = float(np.min(r_vals))
    r_max = float(np.max(r_vals))
    r_mean = float(np.mean(r_vals))
    print(f"r⋆(theory, k → 0) = {r_star_theory:.8f}")
    print(f"r(k) numeric       = mean {r_mean:.8f}, min {r_min:.8f}, max {r_max:.8f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        N=params.N,
        D_rho=params.D_rho,
        D_u=params.D_u,
        c=params.c,
        k=k_nonzero,
        lambda_F=lambda_F,
        lambda_hyp=lambda_hyp,
        r=r_vals,
        r_star_theory=r_star_theory,
        script="01_rg_rho_u_ring_linear_modes.py",
        description=(
            "Linear ρ–u ring per-mode Fisher gaps, hypocoercive rates and r(k); "
            "interpolates between r⋆ in the infrared and 1 in the ultraviolet."
        ),
    )
    print(f"Wrote data to {out_path}")

    if args.plot:
        maybe_plot(k_nonzero, r_vals, params, r_star_theory, out_path)


if __name__ == "__main__":
    main()
