#!/usr/bin/env python3
"""
03_rg_rho_u_ring_nonlinear_decay.py

Nonlinear ρ–u ring: verify that small perturbations decay with exponent
λ_hyp from the linear K = G + J, and that the entropy-clock index
r = λ_hyp / λ_F matches the linear hypocoercive prediction even with
weak nonlinear advection terms.

Model (real-space, periodic ring of N sites):

    ∂t ρ = D_rho L ρ − c D u − α D(ρ u)
    ∂t u = D_u   L u − c D ρ − β D(u² / 2)

where

    (L f)_i = f_{i+1} − 2 f_i + f_{i−1}
    (D f)_i = (f_{i+1} − f_{i−1}) / 2

with periodic wrap. D_rho > 0, D_u > 0, c > 0, α and β are small
nonlinear coupling strengths.

Linearisation around ρ = ρ0 constant, u = 0 gives

    ∂t δρ = D_rho L δρ − c D δu
    ∂t δu = D_u   L δu − c D δρ,

which is exactly the linear ρ–u ring K = G + J used in scripts 01 and 02.

Flagship design:

  1. Build K for the linearised model and compute λ_F, λ_hyp, r.

  2. Compute the slow hypocoercive eigenmode: the eigenvector v_slow of K
     with maximal real part among nonzero eigenvalues with Re(λ) < 0.
     Set the initial perturbation x0 ∝ Re(v_slow) (or Im if needed).

  3. Integrate the full nonlinear system from this tiny slow-mode perturbation
     around (ρ0, 0) using explicit RK4 up to a final time T, with weak α, β.

  4. Sample a Fisher-type norm

         ||x||_F^2 = D_rho δρᵀ (−L) δρ + D_u δuᵀ (−L) δu

     with δρ, δu mean-subtracted.

  5. Fit log ||x||_F versus t over a clean time window
     [0.2 T_final, 0.8 T_final], using only finite, positive samples,
     to estimate λ_fit and compare to λ_hyp.

Defaults are chosen to be near-linear but with visible nonlinearity:

    N = 64, D_rho = 0.2, D_u = 0.1, c = 1.0,
    α = 0.003, β = 0.003, ρ0 = 1.0,
    T_final = 800.0, dt = 0.01, amp = 5e-4.

Usage (no arguments):

    py 03_rg_rho_u_ring_nonlinear_decay.py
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
    alpha: float
    beta: float
    rho0: float
    T_final: float
    dt: float
    sample_stride: int
    seed: int
    amp: float  # scaling for slow-mode eigenvector


def build_L_and_D(N: int) -> Tuple[np.ndarray, np.ndarray]:
    I = np.eye(N)
    L = np.roll(I, +1, axis=1) - 2.0 * I + np.roll(I, -1, axis=1)
    D = 0.5 * (np.roll(I, -1, axis=1) - np.roll(I, +1, axis=1))
    return L, D


def build_K_linear(params: ModelParams, L: np.ndarray, D: np.ndarray) -> np.ndarray:
    N = params.N
    D_rho = params.D_rho
    D_u = params.D_u
    c = params.c

    K = np.zeros((2 * N, 2 * N), dtype=float)
    K[0:N, 0:N] = D_rho * L
    K[N:2 * N, N:2 * N] = D_u * L
    K[0:N, N:2 * N] = -c * D
    K[N:2 * N, 0:N] = -c * D
    return K


def decompose_G_from_K(K: np.ndarray) -> np.ndarray:
    return 0.5 * (K + K.T)


def fisher_gap_from_G(G: np.ndarray, tol: float = 1e-10) -> float:
    eigvals = np.linalg.eigvalsh(-G)
    positive = eigvals[eigvals > tol]
    if positive.size == 0:
        return 0.0
    return float(np.min(positive))


def slow_mode_eigenpair(K: np.ndarray, tol_zero: float = 1e-12) -> Tuple[complex, np.ndarray]:
    eigvals, eigvecs = np.linalg.eig(K)
    re = eigvals.real
    mask = re < -tol_zero
    if not np.any(mask):
        raise RuntimeError("No strictly stable eigenvalues found.")
    re_neg = re[mask]
    vals_neg = eigvals[mask]
    vecs_neg = eigvecs[:, mask]
    idx = int(np.argmax(re_neg))
    lambda_slow = vals_neg[idx]
    v_slow = vecs_neg[:, idx]
    return lambda_slow, v_slow


def hypocoercive_rate_from_K(K: np.ndarray, tol_zero: float = 1e-12) -> float:
    lambda_slow, _ = slow_mode_eigenpair(K, tol_zero=tol_zero)
    return -float(lambda_slow.real)


def rhs_nonlinear(
    rho: np.ndarray,
    u: np.ndarray,
    params: ModelParams,
    L: np.ndarray,
    D: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Nonlinear RHS:

        ∂t ρ = D_rho L ρ − c D u − α D(ρ u)
        ∂t u = D_u   L u − c D ρ − β D(u² / 2)
    """
    D_rho = params.D_rho
    D_u = params.D_u
    c = params.c
    alpha = params.alpha
    beta = params.beta

    lap_rho = L @ rho
    lap_u = L @ u
    Du = D @ u
    Drho = D @ rho

    rho_u = rho * u
    D_rho_u = D @ rho_u

    u_sq_half = 0.5 * (u * u)
    D_u_sq_half = D @ u_sq_half

    drho_dt = D_rho * lap_rho - c * Du - alpha * D_rho_u
    du_dt = D_u * lap_u - c * Drho - beta * D_u_sq_half

    return drho_dt, du_dt


def rk4_step(
    rho: np.ndarray,
    u: np.ndarray,
    params: ModelParams,
    L: np.ndarray,
    D: np.ndarray,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    One RK4 step for the nonlinear ρ–u system.
    """
    k1_rho, k1_u = rhs_nonlinear(rho, u, params, L, D)
    k2_rho, k2_u = rhs_nonlinear(
        rho + 0.5 * dt * k1_rho,
        u + 0.5 * dt * k1_u,
        params, L, D,
    )
    k3_rho, k3_u = rhs_nonlinear(
        rho + 0.5 * dt * k2_rho,
        u + 0.5 * dt * k2_u,
        params, L, D,
    )
    k4_rho, k4_u = rhs_nonlinear(
        rho + dt * k3_rho,
        u + dt * k3_u,
        params, L, D,
    )

    rho_next = rho + (dt / 6.0) * (k1_rho + 2.0 * k2_rho + 2.0 * k3_rho + k4_rho)
    u_next = u + (dt / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)
    return rho_next, u_next


def fisher_norm(
    rho: np.ndarray,
    u: np.ndarray,
    params: ModelParams,
    L: np.ndarray,
) -> float:
    D_rho = params.D_rho
    D_u = params.D_u

    delta_rho = rho - np.mean(rho)
    delta_u = u - np.mean(u)

    minus_L = -L
    term_rho = delta_rho @ (minus_L @ delta_rho)
    term_u = delta_u @ (minus_L @ delta_u)
    val = D_rho * term_rho + D_u * term_u
    if val < 0.0:
        val = 0.0
    return float(np.sqrt(val))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Nonlinear ρ–u ring: integrate slow hypocoercive mode and estimate "
            "decay exponent of a Fisher-type norm, comparing to λ_hyp from K = G + J."
        )
    )
    parser.add_argument("--N", type=int, default=64)
    parser.add_argument("--D-rho", type=float, default=0.2)
    parser.add_argument("--D-u", type=float, default=0.1)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.003,
        help="Nonlinear coupling α in D(ρ u). Default: 0.003.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.003,
        help="Nonlinear coupling β in D(u²/2). Default: 0.003.",
    )
    parser.add_argument("--rho0", type=float, default=1.0)
    parser.add_argument(
        "--T-final",
        type=float,
        default=800.0,
        help="Final integration time T. Default: 800.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.01,
        help="Time step dt for RK4. Default: 0.01.",
    )
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=50,
        help="Record norm every this many steps. Default: 50.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed (used only if eigenvector real part is tiny). Default: 1234.",
    )
    parser.add_argument(
        "--amp",
        type=float,
        default=5e-4,
        help="Amplitude scaling for slow-mode eigenvector. Default: 5e-4.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="03_rg_rho_u_ring_nonlinear_decay_output.npz",
        help="Output .npz file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out).expanduser().resolve()

    if args.N < 8:
        raise ValueError("N must be at least 8.")

    params = ModelParams(
        N=args.N,
        D_rho=args.D_rho,
        D_u=args.D_u,
        c=args.c,
        alpha=args.alpha,
        beta=args.beta,
        rho0=args.rho0,
        T_final=args.T_final,
        dt=args.dt,
        sample_stride=args.sample_stride,
        seed=args.seed,
        amp=args.amp,
    )

    L, D = build_L_and_D(params.N)

    K_lin = build_K_linear(params, L, D)
    G_lin = decompose_G_from_K(K_lin)
    lambda_F = fisher_gap_from_G(G_lin)
    lambda_hyp = hypocoercive_rate_from_K(K_lin)
    lambda_slow, v_slow = slow_mode_eigenpair(K_lin)

    D_min = min(params.D_rho, params.D_u)
    r_index = lambda_hyp / lambda_F if lambda_F > 0 else np.nan
    r_star_theory = (params.D_rho + params.D_u) / (2.0 * D_min)

    print("Linear spectral data:")
    print(f"  λ_F             = {lambda_F:.8e}")
    print(f"  λ_hyp           = {lambda_hyp:.8e}")
    print(f"  λ_slow (Re,Im)  = ({lambda_slow.real:.8e}, {lambda_slow.imag:.8e})")
    print(f"  r (numeric)     = {r_index:.8f}")
    print(f"  r⋆ (theory)     = {r_star_theory:.8f}")
    print("")

    v_real = v_slow.real
    norm_v = np.linalg.norm(v_real)
    if norm_v < 1e-8:
        v_real = v_slow.imag
        norm_v = np.linalg.norm(v_real)
    if norm_v < 1e-12:
        raise RuntimeError("Slow eigenvector has negligible real and imaginary parts.")

    v_real /= norm_v
    x0 = params.amp * v_real

    N = params.N
    delta_rho0 = x0[:N]
    delta_u0 = x0[N:]

    rho = params.rho0 + delta_rho0.copy()
    u = delta_u0.copy()

    rho -= np.mean(rho) - params.rho0
    u -= np.mean(u)

    dt = params.dt
    n_steps = int(np.round(params.T_final / dt))
    sample_stride = max(1, params.sample_stride)

    n_samples = n_steps // sample_stride + 1
    t_samples = np.zeros(n_samples, dtype=float)
    norm_samples = np.zeros(n_samples, dtype=float)

    t_samples[0] = 0.0
    norm_samples[0] = fisher_norm(rho, u, params, L)

    print(
        f"Integrating nonlinear system from slow eigenmode: N = {params.N}, "
        f"T_final = {params.T_final}, dt = {dt}, steps = {n_steps}"
    )
    print(
        f"  Nonlinear coefficients: alpha = {params.alpha}, beta = {params.beta}, "
        f"slow-mode amp = {params.amp}"
    )
    print("")

    sample_idx = 1
    t = 0.0
    blowup = False
    max_abs_bound = 10.0 * max(abs(params.rho0), params.amp)

    for step in range(1, n_steps + 1):
        rho, u = rk4_step(rho, u, params, L, D, dt)
        t += dt

        if (
            not np.all(np.isfinite(rho))
            or not np.all(np.isfinite(u))
            or np.max(np.abs(rho)) > max_abs_bound
            or np.max(np.abs(u)) > max_abs_bound
        ):
            print(f"  Non-finite or large values detected at step {step}, t = {t:.3f}. Stopping integration early.")
            blowup = True
            break

        if step % sample_stride == 0 and sample_idx < n_samples:
            t_samples[sample_idx] = t
            norm_samples[sample_idx] = fisher_norm(rho, u, params, L)
            sample_idx += 1

        if step % (n_steps // 10 or 1) == 0:
            print(f"  step {step}/{n_steps}, t = {t:.2f}")

    t_samples = t_samples[:sample_idx]
    norm_samples = norm_samples[:sample_idx]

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
                    print(f"Fit window: t ∈ [{t_min_fit:.1f}, {t_max_fit:.1f}] with {t_fit.size} samples.")

    if np.isfinite(lambda_fit):
        print("")
        print("Fitted decay exponent from nonlinear run (slow eigenmode IC):")
        print(f"  λ_fit ≈ {lambda_fit:.8e}")
        print(f"  ratio λ_fit / λ_hyp ≈ {lambda_fit / lambda_hyp:.6f}")
    else:
        print("")
        print("Unable to obtain a robust λ_fit from the nonlinear run (insufficient clean data).")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        N=params.N,
        D_rho=params.D_rho,
        D_u=params.D_u,
        c=params.c,
        alpha=params.alpha,
        beta=params.beta,
        rho0=params.rho0,
        T_final=params.T_final,
        dt=params.dt,
        sample_stride=params.sample_stride,
        seed=params.seed,
        amp=params.amp,
        t=t_samples,
        fisher_norm=norm_samples,
        lambda_F=lambda_F,
        lambda_hyp=lambda_hyp,
        lambda_slow=lambda_slow,
        r_numeric=r_index,
        r_star_theory=r_star_theory,
        lambda_fit=lambda_fit,
        blowup=blowup,
        script="03_rg_rho_u_ring_nonlinear_decay.py",
        description=(
            "Nonlinear ρ–u ring: Fisher-type norm decay versus time starting from "
            "the slow hypocoercive eigenmode. λ_fit from log ||x||_F is compared "
            "to linear λ_hyp and r; integration stops early if non-finite or large "
            "values appear."
        ),
    )
    print(f"\nWrote nonlinear decay data to {out_path}")


if __name__ == "__main__":
    main()
