"""From-scratch VQLS (statevector simulation) on the Carleman history system.

Written by Claude (see README AI-use statement). Juan derives and checks the math.

Ansatz V(theta): L layers of [RY on every qubit, then CNOT chain]; |x(theta)> = V|0>.
Global cost (Bravo-Prieto et al. 2019, normalized form):
    C(theta) = 1 - |<b|B|x>|^2 / (<x|B^T B|x> * <b|b>)
C = 0 iff B|x> is parallel to |b>, i.e. |x> = x/||x||.
B is also expanded in Pauli strings (the LCU a hardware VQLS would use).
"""
import itertools
import sys
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/01-history-state-system")
from carleman_history import history_system  # noqa: E402

P = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
     "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0, -1.0])}


def pauli_decomposition(M, tol=1e-12):
    n = int(np.log2(M.shape[0]))
    terms = {}
    for labels in itertools.product("IXYZ", repeat=n):
        Pm = P[labels[0]]
        for l in labels[1:]:
            Pm = np.kron(Pm, P[l])
        c = np.trace(Pm.conj().T @ M) / M.shape[0]
        if abs(c) > tol:
            terms["".join(labels)] = c.real if abs(c.imag) < tol else c
    return terms


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]])


def apply_1q(psi, U, q, n):
    psi = psi.reshape([2] * n)
    psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [q])), 0, q)
    return psi.reshape(-1)


def apply_cnot(psi, c, t, n):
    psi = psi.reshape([2] * n).copy()
    idx = [slice(None)] * n; idx[c] = 1
    sub = psi[tuple(idx)]
    tt = t if t < c else t - 1
    psi[tuple(idx)] = np.flip(sub, axis=tt)
    return psi.reshape(-1)


def ansatz_state(theta, n, L):
    psi = np.zeros(2 ** n); psi[0] = 1.0
    th = theta.reshape(L + 1, n)
    for l in range(L + 1):
        for q in range(n):
            psi = apply_1q(psi, ry(th[l, q]), q, n)
        if l < L:
            for q in range(n - 1):
                psi = apply_cnot(psi, q, q + 1, n)
    return psi


def cost(theta, B, bhat, n, L):
    x = ansatz_state(theta, n, L)
    Bx = B @ x
    return 1.0 - (bhat @ Bx) ** 2 / (Bx @ Bx)


def run_vqls(B, b, L, seed=0, restarts=5):
    n = int(np.log2(len(b)))
    bhat = b / np.linalg.norm(b)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        th0 = rng.uniform(0, 2 * np.pi, (L + 1) * n)
        r = minimize(cost, th0, args=(B, bhat, n, L), method="BFGS",
                     options={"gtol": 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    x = ansatz_state(best.x, n, L)
    xt = np.linalg.solve(B, b); xt /= np.linalg.norm(xt)
    return best, abs(x @ xt) ** 2


if __name__ == "__main__":
    B, b = history_system(K=2, nu=1.0, a=0.5, u0=0.5, h=0.25, n_steps=1)
    print("Pauli decomposition of the 2-qubit B:")
    for k, v in pauli_decomposition(B).items():
        print(f"  {k}: {v:+.4f}")
    for L in (1, 2):
        r, fid = run_vqls(B, b, L)
        print(f"L={L}: cost={r.fun:.2e}, fidelity with exact x/||x|| = {fid:.8f}")
