#!/usr/bin/env python3
"""
04_rg_qubit_gkls_hypocoercivity.py

Qubit GKLS flagship: explicit hypocoercivity and r index in the Bloch picture.

We consider a single qubit with Hamiltonian and Lindblad operators

    H  = (Ω / 2) σ_z
    Lx = sqrt(γ_x) σ_x
    Ly = sqrt(γ_y) σ_y

so that the GKLS generator acting on the density matrix ρ is

    L(ρ) = -i [H, ρ]
           + Lx ρ Lx† - 1/2 {Lx† Lx, ρ}
           + Ly ρ Ly† - 1/2 {Ly† Ly, ρ}.

In Bloch form, with

    ρ = 1/2 (I + r_x σ_x + r_y σ_y + r_z σ_z),

the dynamics are linear:

    d r / dt = M r,

for a 3×3 real Bloch generator M. For this model M has the structure

    M =
        [ G_xx   J_xy    0 ]
        [ -J_xy  G_yy    0 ]
        [  0      0     G_zz ],

with G symmetric (dissipative) and J skew (Hamiltonian rotation).

This script:

  1. Builds the full GKLS generator L(ρ) from H, Lx, Ly.
  2. Constructs the 3×3 Bloch generator M using
         M_ik = 1/2 Tr(σ_i L(σ_k)),   i,k ∈ {x,y,z}.
  3. Extracts the 2×2 x–y block K_xy = M_xy, decomposes
         G_xy = (K_xy + K_xyᵀ)/2,   J_xy = (K_xy - K_xyᵀ)/2,
     and computes
         λ_F    = smallest eigenvalue of -G_xy,
         λ_hyp  = smallest positive -Re λ over eigenvalues of K_xy,
         r      = λ_hyp / λ_F.
     For the default parameters we find G_xy diagonal with
         -G_xy = diag(D_x, D_y)
     and r matches the two-field formula
         r⋆ = (D_x + D_y) / (2 min(D_x, D_y)).

  4. Integrates the Bloch equation in the x–y plane
         d r_xy / dt = K_xy r_xy
     from an initial condition r_xy(0) along the slow eigenvector
     of K_xy, and tracks the norm ||r_xy(t)||.

  5. Fits log ||r_xy|| versus t over an intermediate window
     [0.2 T_final, 0.8 T_final] to obtain λ_fit and compares λ_fit to λ_hyp.

Defaults:

    γ_x = 1.0, γ_y = 2.0, Ω = 1.5,
    T_final = 20.0, dt = 1e-3, sample_stride = 20.

Usage (no arguments):

    py 04_rg_qubit_gkls_hypocoercivity.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np


@dataclass
class GKLSParams:
    gamma_x: float
    gamma_y: float
    Omega: float
    T_final: float
    dt: float
    sample_stride: int


def pauli_matrices() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (I, σ_x, σ_y, σ_z) as 2×2 complex arrays.
    """
    I2 = np.eye(2, dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    return I2, sx, sy, sz


def gkls_L_factory(params: GKLSParams):
    """
    Build a callable L(ρ) implementing the GKLS generator for the given parameters.
    """

    I2, sx, sy, sz = pauli_matrices()

    H = 0.5 * params.Omega * sz
    Lx = np.sqrt(params.gamma_x) * sx
    Ly = np.sqrt(params.gamma_y) * sy
    Ls = [Lx, Ly]

    def L_of(rho: np.ndarray) -> np.ndarray:
        """GKLS generator L(ρ)."""
        term = -1j * (H @ rho - rho @ H)
        for L in Ls:
            LdL = L.conj().T @ L
            term += L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)
        return term

    # Quick sanity: trace-preserving and unital.
    LI = L_of(I2)
    tr_LI = np.trace(LI)
    if abs(tr_LI) > 1e-10 or np.linalg.norm(LI) > 1e-10:
        raise RuntimeError("GKLS generator is not trace-preserving and unital as expected.")

    return L_of


def bloch_generator(params: GKLSParams) -> np.ndarray:
    """
    Construct the 3×3 Bloch generator M via

        M_ik = 1/2 Tr(σ_i L(σ_k)),

    for i,k ∈ {x,y,z}. We ignore the identity component since the channel
    is unital (L(I) = 0).
    """
    I2, sx, sy, sz = pauli_matrices()
    paulis = [sx, sy, sz]

    L_of = gkls_L_factory(params)

    M = np.zeros((3, 3), dtype=float)
    for i, Si in enumerate(paulis):
        for k, Sk in enumerate(paulis):
            val = np.trace(Si @ L_of(Sk))
            # For this model M is real; we guard against small imaginary noise.
            if abs(val.imag) > 1e-8:
                raise RuntimeError(f"Unexpected imaginary part in Bloch generator entry ({i},{k}).")
            M[i, k] = 0.5 * val.real
    return M


def decompose_G_J(K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decompose a real matrix K into symmetric G and skew J parts:

        G = (K + Kᵀ)/2,  J = (K - Kᵀ)/2.
    """
    G = 0.5 * (K + K.T)
    J = 0.5 * (K - K.T)
    return G, J


def fisher_gap_from_G(G: np.ndarray, tol: float = 1e-10) -> float:
    """
    Fisher gap λ_F = smallest positive eigenvalue of -G for a 2×2 G.

    We assume G is negative definite on the sector of interest, so -G is
    positive definite.
    """
    eigvals = np.linalg.eigvalsh(-G)
    positive = eigvals[eigvals > tol]
    if positive.size == 0:
        return 0.0
    return float(np.min(positive))


def slow_mode_eigenpair(K: np.ndarray, tol_zero: float = 1e-12) -> Tuple[complex, np.ndarray]:
    """
    Return the slowest decaying eigenpair (λ_slow, v_slow) of K, where

        Re(λ_slow) < 0

    has maximal real part among all strictly stable eigenvalues.
    """
    eigvals, eigvecs = np.linalg.eig(K)
    re = eigvals.real
    mask = re < -tol_zero
    if not np.any(mask):
        raise RuntimeError("No strictly stable eigenvalues found for K.")
    re_neg = re[mask]
    vals_neg = eigvals[mask]
    vecs_neg = eigvecs[:, mask]
    idx = int(np.argmax(re_neg))
    lambda_slow = vals_neg[idx]
    v_slow = vecs_neg[:, idx]
    return lambda_slow, v_slow


def rk4_step_linear(
    K: np.ndarray,
    r: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    One RK4 step for the linear system dr/dt = K r.
    """
    k1 = K @ r
    k2 = K @ (r + 0.5 * dt * k1)
    k3 = K @ (r + 0.5 * dt * k2)
    k4 = K @ (r + dt * k3)
    r_next = r + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return r_next


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Qubit GKLS hypocoercivity: build Bloch generator from H, Lx, Ly, "
            "compute G and J on the x–y plane, and verify that the decay of "
            "||r_xy|| matches λ_hyp from the spectrum."
        )
    )
    parser.add_argument(
        "--gamma-x",
        type=float,
        default=1.0,
        help="Lindblad rate γ_x for Lx = sqrt(γ_x) σ_x. Default: 1.0.",
    )
    parser.add_argument(
        "--gamma-y",
        type=float,
        default=2.0,
        help="Lindblad rate γ_y for Ly = sqrt(γ_y) σ_y. Default: 2.0.",
    )
    parser.add_argument(
        "--Omega",
        type=float,
        default=1.5,
        help="Hamiltonian frequency Ω in H = Ω σ_z / 2. Default: 1.5.",
    )
    parser.add_argument(
        "--T-final",
        type=float,
        default=20.0,
        help="Final integration time T for Bloch dynamics. Default: 20.0.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=1e-3,
        help="Time step dt for RK4. Default: 1e-3.",
    )
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=20,
        help="Record norm every this many steps. Default: 20.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="04_rg_qubit_gkls_hypocoercivity_output.npz",
        help="Output .npz file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out).expanduser().resolve()

    params = GKLSParams(
        gamma_x=args.gamma_x,
        gamma_y=args.gamma_y,
        Omega=args.Omega,
        T_final=args.T_final,
        dt=args.dt,
        sample_stride=args.sample_stride,
    )

    # Build Bloch generator.
    M = bloch_generator(params)

    # Extract x–y block K_xy and decompose.
    K_xy = M[0:2, 0:2]
    G_xy, J_xy = decompose_G_J(K_xy)

    lambda_F = fisher_gap_from_G(G_xy)
    lambda_slow, v_slow = slow_mode_eigenpair(K_xy)
    lambda_hyp = -lambda_slow.real

    # Theoretical r⋆ from diagonal -G_xy.
    D_vals = np.diag(-G_xy)
    D_x = float(D_vals[0])
    D_y = float(D_vals[1])
    D_min = min(D_x, D_y)
    r_numeric = lambda_hyp / lambda_F if lambda_F > 0 else np.nan
    r_star_theory = (D_x + D_y) / (2.0 * D_min) if D_min > 0 else np.nan

    print("Bloch generator M (x,y,z):")
    print(M)
    print("")
    print("x–y block K_xy:")
    print(K_xy)
    print("")
    print("Symmetric G_xy and skew J_xy on x–y plane:")
    print("G_xy =")
    print(G_xy)
    print("J_xy =")
    print(J_xy)
    print("")
    print("Spectral data on x–y plane:")
    print(f"  λ_F (Fisher gap from -G_xy)   = {lambda_F:.8e}")
    print(f"  λ_slow (Re, Im)               = ({lambda_slow.real:.8e}, {lambda_slow.imag:.8e})")
    print(f"  λ_hyp (= -Re λ_slow)          = {lambda_hyp:.8e}")
    print(f"  D_x, D_y from -G_xy           = ({D_x:.8e}, {D_y:.8e})")
    print(f"  r (numeric)                   = {r_numeric:.8f}")
    print(f"  r⋆ (two-field formula)        = {r_star_theory:.8f}")
    print("")

    # Prepare initial condition along slow eigenvector in x–y plane.
    v_real = v_slow.real
    norm_v = np.linalg.norm(v_real)
    if norm_v < 1e-8:
        v_real = v_slow.imag
        norm_v = np.linalg.norm(v_real)
    if norm_v < 1e-12:
        raise RuntimeError("Slow eigenvector has negligible real and imaginary parts.")
    v_real /= norm_v

    # Use a modest amplitude; linearity means amplitude only shifts log-norm vertically.
    amp = 1.0
    r0_xy = amp * v_real

    # Time integration for dr/dt = K_xy r.
    dt = params.dt
    n_steps = int(np.round(params.T_final / dt))
    sample_stride = max(1, params.sample_stride)

    n_samples = n_steps // sample_stride + 1
    t_samples = np.zeros(n_samples, dtype=float)
    norm_samples = np.zeros(n_samples, dtype=float)

    t_samples[0] = 0.0
    norm_samples[0] = float(np.linalg.norm(r0_xy))

    print(
        f"Integrating Bloch x–y dynamics: T_final = {params.T_final}, "
        f"dt = {dt}, steps = {n_steps}"
    )
    print(
        f"  Initial condition: slow eigenvector direction, |r_xy(0)| = {norm_samples[0]:.6f}"
    )
    print("")

    r_xy = r0_xy.copy()
    t = 0.0
    sample_idx = 1

    for step in range(1, n_steps + 1):
        r_xy = rk4_step_linear(K_xy, r_xy, dt)
        t += dt

        if step % sample_stride == 0 and sample_idx < n_samples:
            t_samples[sample_idx] = t
            norm_samples[sample_idx] = float(np.linalg.norm(r_xy))
            sample_idx += 1

        if step % (n_steps // 10 or 1) == 0:
            print(f"  step {step}/{n_steps}, t = {t:.3f}")

    t_samples = t_samples[:sample_idx]
    norm_samples = norm_samples[:sample_idx]

    # Fit log ||r_xy|| over [0.2 T_final, 0.8 T_final].
    lambda_fit = np.nan
    if t_samples.size > 5:
        mask = np.isfinite(norm_samples) & (norm_samples > 0.0)
        t_valid = t_samples[mask]
        norm_valid = norm_samples[mask]

        if t_valid.size > 5:
            t_min_fit = 0.2 * params.T_final
            t_max_fit = 0.8 * params.T_final
            mask_fit = (t_valid >= t_min_fit) & (t_valid <= t_max_fit)
            t_fit = t_valid[mask_fit]
            norm_fit = norm_valid[mask_fit]

            if t_fit.size >= 5:
                log_norm_fit = np.log(norm_fit)
                if np.all(np.isfinite(log_norm_fit)):
                    coeffs = np.polyfit(t_fit, log_norm_fit, 1)
                    slope = coeffs[0]
                    lambda_fit = -slope
                    print("")
                    print(f"Fit window: t ∈ [{t_min_fit:.3f}, {t_max_fit:.3f}] with {t_fit.size} samples.")

    if np.isfinite(lambda_fit):
        print("")
        print("Fitted decay exponent from Bloch x–y dynamics:")
        print(f"  λ_fit ≈ {lambda_fit:.8e}")
        print(f"  ratio λ_fit / λ_hyp ≈ {lambda_fit / lambda_hyp:.6f}")
    else:
        print("")
        print("Unable to obtain a robust λ_fit from the Bloch x–y run.")

    # Save results.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        gamma_x=params.gamma_x,
        gamma_y=params.gamma_y,
        Omega=params.Omega,
        T_final=params.T_final,
        dt=params.dt,
        sample_stride=params.sample_stride,
        M=M,
        K_xy=K_xy,
        G_xy=G_xy,
        J_xy=J_xy,
        lambda_F=lambda_F,
        lambda_slow=lambda_slow,
        lambda_hyp=lambda_hyp,
        D_x=D_x,
        D_y=D_y,
        r_numeric=r_numeric,
        r_star_theory=r_star_theory,
        t=t_samples,
        norm_xy=norm_samples,
        lambda_fit=lambda_fit,
        script="04_rg_qubit_gkls_hypocoercivity.py",
        description=(
            "Qubit GKLS hypocoercivity in the Bloch picture: explicit x–y block "
            "K_xy with symmetric G_xy and skew J_xy, numerical λ_F and λ_hyp, "
            "and a time-domain check that ||r_xy(t)|| decays with exponent λ_hyp."
        ),
    )
    print(f"\nWrote GKLS Bloch hypocoercivity data to {out_path}")


if __name__ == "__main__":
    main()
