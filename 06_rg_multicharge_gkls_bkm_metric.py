#!/usr/bin/env python3
"""
06_rg_multicharge_gkls_bkm_metric.py

Multi-charge GKLS with explicit BKM (Bogoliubov–Kubo–Mori) metric on a 3-level system.

We consider a qutrit with three commuting "charges" H, Q1, Q2 defined on the
energy basis |0>, |1>, |2>:

    H  = diag(E0, E1, E2)
    Q1 = diag(q1_0, q1_1, q1_2)
    Q2 = diag(q2_0, q2_1, q2_2)

and a generalised Gibbs stationary state

    ρ_* = Z^{-1} exp(-β H - μ1 Q1 - μ2 Q2),

with Z = Tr(exp(-β H - μ1 Q1 - μ2 Q2)).

Part 1: multi-charge GKLS generator

We build a GKLS generator of the form

    L(ρ) = -i [H, ρ] + ∑_{i≠j} ( L_{i←j} ρ L_{i←j}† - 1/2 {L_{i←j}† L_{i←j}, ρ} ),

where the jump operators are nearest-neighbour and next-nearest-neighbour
transitions

    L_{i←j} = sqrt(Γ_{i←j}) |i><j|,

with rates chosen to enforce detailed balance with respect to ρ_*:

    Γ_{i←j} p_j = Γ_{j←i} p_i,

where p_k are the diagonal entries of ρ_* in the energy basis. We implement this
by setting for each unordered pair {i,j}

    Γ_{i←j} = γ_base * sqrt(p_i / p_j),
    Γ_{j←i} = γ_base * sqrt(p_j / p_i),

so that Γ_{i←j} / Γ_{j←i} = p_i / p_j and population fluxes cancel at ρ_*.
We then build the full superoperator L as a 9×9 matrix in Liouville form and
check that L(ρ_*) ≈ 0 numerically.

Part 2: BKM metric on the three commuting charges

For the generalised Gibbs manifold ρ(β, μ1, μ2) the BKM metric on the parameter
space coincides with the covariance matrix of the commuting charges. More
generally, the BKM metric at ρ on traceless Hermitian tangent directions A, B is

    g_BKM(A,B) = ∑_{i,j} c_BKM(p_i,p_j) Ã_{ij} B̃_{ji},

where ρ = U diag(p) U†, Ã = U† A U, B̃ = U† B U, and

    c_BKM(x,y) =
        (log x - log y) / (x - y),       if x ≠ y,
        1 / x,                           if x = y.

We implement this formula in full generality and then specialise:

    A_a = Q_a - Tr(ρ_* Q_a) I,  a ∈ {H, Q1, Q2},

and compute the 3×3 multi-charge BKM matrix

    G_ab = g_BKM(A_a, A_b).

For commuting charges and diagonal ρ_* this coincides with the usual covariance
matrix, which we also compute directly as a check.

Part 3: BKM metric on a small Hermitian basis including off-diagonal terms

To show we are using the genuine quantum BKM kernel (not just classical Fisher
on the diagonals), we also build a small Hermitian basis

    F0 = H (centred),
    F1 = Q1 (centred),
    F2 = Q2 (centred),
    F3 = X_01 = |0><1| + |1><0|,
    F4 = Y_01 = -i|0><1| + i|1><0|

and compute the 5×5 Gram matrix

    G_αβ = g_BKM(F_α, F_β),

which includes nontrivial off-diagonal contributions involving c_BKM(p_i,p_j).

Usage (no arguments):

    py 06_rg_multicharge_gkls_bkm_metric.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np


@dataclass
class MultiChargeParams:
    beta: float
    mu1: float
    mu2: float
    gamma_base: float
    Omega: float  # Hamiltonian frequency scale for reversible part
    out: str


def pauli_like_qutrit_basis() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simple diagonal "charges" H, Q1, Q2 on a 3-level system.

    We pick a nontrivial pattern so that all three charges are independent:

        H  = diag(0, 1, 2)
        Q1 = diag(1, 0, -1)
        Q2 = diag(0, 1, 0)

    These all commute, but are linearly independent and give a genuine
    3-parameter generalised Gibbs family.
    """
    H = np.diag([0.0, 1.0, 2.0])
    Q1 = np.diag([1.0, 0.0, -1.0])
    Q2 = np.diag([0.0, 1.0, 0.0])
    return H, Q1, Q2


def generalised_gibbs_state(params: MultiChargeParams, H: np.ndarray, Q1: np.ndarray, Q2: np.ndarray) -> np.ndarray:
    """
    Build the generalised Gibbs state

        ρ_* = Z^{-1} exp(-β H - μ1 Q1 - μ2 Q2).

    Since H, Q1, Q2 commute and are all diagonal in the computational basis,
    we can do this entrywise on the diagonal.
    """
    beta = params.beta
    mu1 = params.mu1
    mu2 = params.mu2

    # Effective "potential" on each level k: Φ_k = β E_k + μ1 q1_k + μ2 q2_k.
    diag_H = np.diag(H)
    diag_Q1 = np.diag(Q1)
    diag_Q2 = np.diag(Q2)
    Phi = beta * diag_H + mu1 * diag_Q1 + mu2 * diag_Q2

    # ρ_* diagonals proportional to exp(-Φ_k).
    weights = np.exp(-Phi)
    Z = float(np.sum(weights))
    p = weights / Z

    rho_star = np.diag(p)
    return rho_star


def vec(mat: np.ndarray) -> np.ndarray:
    """
    Column-stacking vectorisation: vec |i><j| maps to e_{i d + j}.
    """
    return mat.reshape(-1, order="F")


def unvec(v: np.ndarray, d: int) -> np.ndarray:
    """
    Inverse of vec for d×d matrices.
    """
    return v.reshape((d, d), order="F")


def superop_from_L(L: np.ndarray, d: int) -> np.ndarray:
    """
    Build the superoperator matrix for a single Lindblad operator L acting on d×d matrices:

        D_L(ρ) = L ρ L† - 1/2 {L† L, ρ}.

    Using vec identities:

        vec(L ρ L†)         = (L ⊗ L*) vec(ρ),
        vec(L† L ρ)         = (I ⊗ (L† L)^T) vec(ρ),
        vec(ρ L† L)         = ((L† L) ⊗ I) vec(ρ).

    Here * is complex conjugation and T is transpose.
    """
    Id = np.eye(d, dtype=complex)
    L_dag = L.conj().T
    L_dagL = L_dag @ L

    term_jump = np.kron(L, L.conj())
    term_left = np.kron(Id, L_dagL.T)
    term_right = np.kron(L_dagL, Id)

    S = term_jump - 0.5 * (term_left + term_right)
    return S


def hamiltonian_superop(H: np.ndarray, d: int) -> np.ndarray:
    """
    Superoperator for the Hamiltonian part:

        L_H(ρ) = -i [H, ρ].

    Using vec identities:

        vec(H ρ) = (I ⊗ H) vec(ρ),
        vec(ρ H) = (H^T ⊗ I) vec(ρ),

    so

        L_H = -i (I ⊗ H - H^T ⊗ I).
    """
    Id = np.eye(d, dtype=complex)
    return -1j * (np.kron(Id, H) - np.kron(H.T, Id))


def build_multicharge_gkls(params: MultiChargeParams, rho_star: np.ndarray, H: np.ndarray) -> np.ndarray:
    """
    Build the full GKLS superoperator L as a 9×9 matrix for d = 3.

    - Hamiltonian part: H (scaled by Omega).
    - Jump operators L_{i←j} for all ordered pairs i≠j, with rates chosen to
      satisfy detailed balance w.r.t. ρ_star.

    Returns:
        L_super (9×9 complex ndarray).
    """
    d = rho_star.shape[0]
    assert d == 3, "This script is written for d = 3."

    # Stationary probabilities in energy basis.
    p = np.real_if_close(np.diag(rho_star))
    if np.any(p <= 0):
        raise RuntimeError("ρ_* has non-positive diagonal entries.")
    p = p.astype(float)

    # Hamiltonian part.
    L_H = hamiltonian_superop(params.Omega * H, d)

    # Jump operators for each unordered pair {i, j}.
    jump_ops: List[np.ndarray] = []
    gamma_base = params.gamma_base

    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            # Γ_{i←j} = γ_base * sqrt(p_i / p_j).
            rate = gamma_base * np.sqrt(p[i] / p[j])
            L_ij = np.zeros((d, d), dtype=complex)
            L_ij[i, j] = np.sqrt(rate)
            jump_ops.append(L_ij)

    # Sum dissipators.
    L_diss = np.zeros_like(L_H)
    for L in jump_ops:
        L_diss += superop_from_L(L, d)

    L_total = L_H + L_diss
    return L_total


def apply_superop(L_super: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """
    Apply a d^2×d^2 superoperator L_super to a d×d matrix ρ and return a d×d matrix.
    """
    d = rho.shape[0]
    v = vec(rho.astype(complex))
    Lv = L_super @ v
    return unvec(Lv, d)


def bkm_kernel(x: float, y: float) -> float:
    """
    Bogoliubov–Kubo–Mori kernel c_BKM(x,y):

        c(x,y) = (log x - log y) / (x - y), for x ≠ y,
               = 1 / x,                      for x = y.

    We assume x, y > 0.
    """
    if x <= 0.0 or y <= 0.0:
        raise ValueError("BKM kernel requires strictly positive eigenvalues.")
    if abs(x - y) < 1e-14:
        return 1.0 / x
    return (np.log(x) - np.log(y)) / (x - y)


def bkm_inner(rho: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    """
    Compute the BKM inner product g_BKM(A,B) at state ρ using the eigenbasis formula:

        g_BKM(A,B) = Σ_{i,j} c_BKM(p_i,p_j) Ã_{ij} B̃_{ji},

    where ρ = U diag(p) U†, and Ã = U† A U, B̃ = U† B U.

    We assume A, B are Hermitian and traceless (or at least orthogonal to I),
    and ρ is strictly positive.
    """
    # Diagonalise ρ.
    p, U = np.linalg.eigh(rho)
    p = np.real_if_close(p)
    if np.any(p <= 0.0):
        raise RuntimeError("ρ has non-positive eigenvalues; BKM metric is ill-defined.")

    # Transform A, B to eigenbasis of ρ.
    A_tilde = U.conj().T @ A @ U
    B_tilde = U.conj().T @ B @ U

    d = rho.shape[0]
    val = 0.0
    for i in range(d):
        for j in range(d):
            c_ij = bkm_kernel(float(p[i]), float(p[j]))
            # Ã_ij B̃_ji; for Hermitian these should combine to a real value overall.
            val += c_ij * (A_tilde[i, j] * B_tilde[j, i])

    # Strip small imaginary rounding errors.
    return float(np.real_if_close(val))


def centre_operator(A: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """
    Centre a Hermitian operator A with respect to ρ:

        A_c = A - Tr(ρ A) I.
    """
    d = A.shape[0]
    trace = float(np.trace(rho @ A).real)
    return A - trace * np.eye(d, dtype=complex)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Multi-charge GKLS on a 3-level system with explicit BKM metric computation "
            "for commuting charges and a small Hermitian basis including off-diagonal terms."
        )
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.3,
        help="Inverse temperature β in ρ_* = exp(-β H - μ1 Q1 - μ2 Q2)/Z. Default: 1.3.",
    )
    parser.add_argument(
        "--mu1",
        type=float,
        default=0.4,
        help="Generalised chemical potential μ1 for Q1. Default: 0.4.",
    )
    parser.add_argument(
        "--mu2",
        type=float,
        default=-0.5,
        help="Generalised chemical potential μ2 for Q2. Default: -0.5.",
    )
    parser.add_argument(
        "--gamma-base",
        type=float,
        default=1.0,
        help="Base rate γ_base for detailed-balance jump operators. Default: 1.0.",
    )
    parser.add_argument(
        "--Omega",
        type=float,
        default=0.7,
        help="Frequency scale Ω for Hamiltonian part H. Default: 0.7.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="06_rg_multicharge_gkls_bkm_metric_output.npz",
        help="Output .npz file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = MultiChargeParams(
        beta=args.beta,
        mu1=args.mu1,
        mu2=args.mu2,
        gamma_base=args.gamma_base,
        Omega=args.Omega,
        out=args.out,
    )
    out_path = Path(params.out).expanduser().resolve()

    # Charges and stationary state.
    H, Q1, Q2 = pauli_like_qutrit_basis()
    rho_star = generalised_gibbs_state(params, H, Q1, Q2)
    p_star = np.real_if_close(np.diag(rho_star)).astype(float)

    print("Charges (diagonal entries):")
    print(f"  H  diag = {np.diag(H)}")
    print(f"  Q1 diag = {np.diag(Q1)}")
    print(f"  Q2 diag = {np.diag(Q2)}")
    print("")
    print("Generalised Gibbs stationary state ρ_* (diagonal entries p_k):")
    print(f"  β  = {params.beta:.4f}, μ1 = {params.mu1:.4f}, μ2 = {params.mu2:.4f}")
    print(f"  p  = {p_star}")
    print("")

    # Build GKLS superoperator and check stationarity.
    L_super = build_multicharge_gkls(params, rho_star, H)
    L_rho_star = apply_superop(L_super, rho_star)
    stationarity_norm = float(np.linalg.norm(L_rho_star))
    print("GKLS stationarity check:")
    print(f"  ||L(ρ_*)||_F = {stationarity_norm:.4e}")
    print("")

    # Multi-charge BKM metric on commuting charges H, Q1, Q2.
    H_c = centre_operator(H, rho_star)
    Q1_c = centre_operator(Q1, rho_star)
    Q2_c = centre_operator(Q2, rho_star)

    A_list = [H_c, Q1_c, Q2_c]
    labels = ["H", "Q1", "Q2"]
    nA = len(A_list)

    G_bkm = np.zeros((nA, nA), dtype=float)
    for a in range(nA):
        for b in range(nA):
            G_bkm[a, b] = bkm_inner(rho_star, A_list[a], A_list[b])

    print("BKM metric on commuting charges (centred): G_BKM[H,Q1,Q2] =")
    for i in range(nA):
        row = "  " + labels[i] + ": "
        row_vals = "  ".join(f"{G_bkm[i, j]: .6f}" for j in range(nA))
        print(row + row_vals)
    print("")

    # Classical covariance matrix as a check (since everything commutes).
    diag_H = np.diag(H).astype(float)
    diag_Q1 = np.diag(Q1).astype(float)
    diag_Q2 = np.diag(Q2).astype(float)

    def centred(v: np.ndarray, p: np.ndarray) -> np.ndarray:
        m = float(np.sum(p * v))
        return v - m

    h_c_diag = centred(diag_H, p_star)
    q1_c_diag = centred(diag_Q1, p_star)
    q2_c_diag = centred(diag_Q2, p_star)

    vecs = [h_c_diag, q1_c_diag, q2_c_diag]
    Cov = np.zeros((nA, nA), dtype=float)
    for a in range(nA):
        for b in range(nA):
            Cov[a, b] = float(np.sum(p_star * vecs[a] * vecs[b]))

    print("Classical covariance matrix on [H,Q1,Q2] (for comparison):")
    for i in range(nA):
        row = "  " + labels[i] + ": "
        row_vals = "  ".join(f"{Cov[i, j]: .6f}" for j in range(nA))
        print(row + row_vals)
    print("")
    print(f"Max |G_BKM - Cov| entry = {np.max(np.abs(G_bkm - Cov)):.3e}")
    print("")

    # Extended BKM Gram matrix including off-diagonal Hermitian operators.
    d = 3
    zero = np.zeros((d, d), dtype=complex)

    # X_01 and Y_01 as Hermitian off-diagonal "charges".
    X01 = zero.copy()
    X01[0, 1] = 1.0
    X01[1, 0] = 1.0

    Y01 = zero.copy()
    Y01[0, 1] = -1j
    Y01[1, 0] = 1j

    F_list = [H_c.astype(complex), Q1_c.astype(complex), Q2_c.astype(complex), X01, Y01]
    F_labels = ["H_c", "Q1_c", "Q2_c", "X01", "Y01"]
    nF = len(F_list)

    G_bkm_full = np.zeros((nF, nF), dtype=float)
    for a in range(nF):
        for b in range(nF):
            G_bkm_full[a, b] = bkm_inner(rho_star, F_list[a], F_list[b])

    print("Extended BKM Gram matrix on [H_c, Q1_c, Q2_c, X01, Y01]:")
    for i in range(nF):
        row = "  " + F_labels[i] + ": "
        row_vals = "  ".join(f"{G_bkm_full[i, j]: .6f}" for j in range(nF))
        print(row + row_vals)
    print("")

    # Save everything to an npz for later inspection / plotting.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        beta=params.beta,
        mu1=params.mu1,
        mu2=params.mu2,
        gamma_base=params.gamma_base,
        Omega=params.Omega,
        H=H,
        Q1=Q1,
        Q2=Q2,
        rho_star=rho_star,
        p_star=p_star,
        L_super=L_super,
        stationarity_norm=stationarity_norm,
        G_bkm_charges=G_bkm,
        Cov_charges=Cov,
        G_bkm_full=G_bkm_full,
        labels_charges=np.array(labels, dtype=object),
        labels_full=np.array(F_labels, dtype=object),
        script="06_rg_multicharge_gkls_bkm_metric.py",
        description=(
            "3-level multi-charge GKLS with explicit BKM metric on commuting charges "
            "and an extended Hermitian basis including off-diagonal operators."
        ),
    )
    print(f"Wrote multi-charge GKLS + BKM data to {out_path}")


if __name__ == "__main__":
    main()
