"""Carleman history-state linear system for du/dt = -nu*u + a*u^2.

Written by Claude (see README AI-use statement). Juan derives and checks the math.

Carleman: y_k = u^k, k = 1..K, gives dy_k/dt = -k nu y_k + k a y_{k+1};
truncation drops y_{K+1}. Forward Euler on dy/dt = A_K y, stacked over
n_t time blocks (j = 0..n_t-1), gives B x = b with
    B = I  on diagonal blocks,  -(I + h A_K) on sub-diagonal blocks,
    b = (y0, 0, ..., 0),  y0 = (u0, u0^2, ..., u0^K).
Optional idle rows (y^{j+1} = y^j) after the last physical step raise the
weight of the final time in the normalized state.
R = |a u0| / nu is the Carleman convergence parameter.
"""
import numpy as np
from scipy.integrate import solve_ivp


def carleman_matrix(K, nu, a):
    A = np.zeros((K, K))
    for k in range(1, K + 1):
        A[k - 1, k - 1] = -k * nu
        if k < K:
            A[k - 1, k] = k * a
    return A


def history_system(K, nu, a, u0, h, n_steps, n_idle=0):
    """Return B, b for n_steps Euler steps + n_idle idle steps.
    Number of time blocks = n_steps + n_idle + 1."""
    A = carleman_matrix(K, nu, a)
    n_blocks = n_steps + n_idle + 1
    I = np.eye(K)
    step = I + h * A
    B = np.eye(K * n_blocks)
    for j in range(n_blocks - 1):
        blk = step if j < n_steps else I
        B[(j + 1) * K:(j + 2) * K, j * K:(j + 1) * K] = -blk
    b = np.zeros(K * n_blocks)
    b[:K] = u0 ** np.arange(1, K + 1)
    return B, b


def exact_u(nu, a, u0, t):
    sol = solve_ivp(lambda t, u: -nu * u + a * u**2, (0, t[-1]), [u0],
                    t_eval=t, rtol=1e-12, atol=1e-14)
    return sol.y[0]


if __name__ == "__main__":
    # Juan's hand exercise: nu=1, a=0.5, u0=0.5, h=0.25, K=2, 1 step (2 blocks)
    B, b = history_system(K=2, nu=1.0, a=0.5, u0=0.5, h=0.25, n_steps=1)
    x = np.linalg.solve(B, b)
    print("Exercise B =\n", B, "\nb =", b, "\nx =", x)
    print("exact u(0.25) =", exact_u(1.0, 0.5, 0.5, np.array([0, 0.25]))[-1])

    # Check 1: classical solve == time stepping, and vs exact ODE
    nu, h, n_steps, K = 1.0, 0.05, 15, 4
    print("\nCheck vs exact ODE (K=4, h=0.05, 15 steps -> 16 blocks, 6 qubits)")
    for R in (0.3, 0.6, 0.9, 1.2):
        a, u0 = R, 1.0
        B, b = history_system(K, nu, a, u0, h, n_steps)
        x = np.linalg.solve(B, b).reshape(-1, K)
        y = b[:K].copy(); traj = [y.copy()]
        for _ in range(n_steps):
            y = (np.eye(K) + h * carleman_matrix(K, nu, a)) @ y; traj.append(y.copy())
        t = h * np.arange(n_steps + 1)
        ue = exact_u(nu, a, u0, t)
        print(f"R={R}: |solve - loop|={np.abs(x - np.array(traj)).max():.1e}  "
              f"max|u_carl - u_exact|={np.abs(x[:, 0] - ue).max():.2e}  "
              f"cond(B)={np.linalg.cond(B):.2f}")
