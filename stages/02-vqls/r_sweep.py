"""VQLS on the 6-qubit Carleman history system, sweeping R toward 1.

Written by Claude (see README AI-use statement). Juan predicts and checks.

System: du/dt = -nu u + a u^2, nu = 1, u0 = 1, a = R (so R = |a u0|/nu),
K = 4 Carleman levels (2 qubits), 16 time blocks (4 qubits), h = 0.1.
For each R: kappa(B), best VQLS cost and fidelity over restarts for
ansatz depths L, and the variance of dC/dtheta_0 over random theta.
"""
import json
import os
import sys
import numpy as np
from scipy.optimize import minimize

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "01-history-state-system"))
sys.path.insert(0, here)
from carleman_history import history_system  # noqa: E402
from vqls_statevector import ansatz_state, cost  # noqa: E402

K, NB, H, NU, U0 = 4, 16, 0.1, 1.0, 1.0
RS = [float(r) for r in os.environ.get("RS", "0.2,0.4,0.6,0.8,0.9,0.95,1.0").split(",")]
LS = [2, 4, 6]
RESTARTS, NGRAD = 8, 200
n = 6


def grad0(theta, B, bhat, L, eps=1e-5):
    e = np.zeros_like(theta); e[0] = eps
    return (cost(theta + e, B, bhat, n, L) - cost(theta - e, B, bhat, n, L)) / (2 * eps)


results = []
rng = np.random.default_rng(1)
for R in RS:
    B, b = history_system(K, NU, R, U0, H, n_steps=NB - 1)
    bhat = b / np.linalg.norm(b)
    xt = np.linalg.solve(B, b); xt /= np.linalg.norm(xt)
    row = {"R": R, "kappa": float(np.linalg.cond(B))}
    for L in LS:
        best = None
        for _ in range(RESTARTS):
            th0 = rng.uniform(0, 2 * np.pi, (L + 1) * n)
            r = minimize(cost, th0, args=(B, bhat, n, L), method="L-BFGS-B",
                         options={"maxiter": 3000})
            if best is None or r.fun < best.fun:
                best = r
        fid = float(abs(ansatz_state(best.x, n, L) @ xt) ** 2)
        gv = np.var([grad0(rng.uniform(0, 2 * np.pi, (L + 1) * n), B, bhat, L)
                     for _ in range(NGRAD)])
        row[f"L{L}"] = {"cost": float(best.fun), "fidelity": fid, "gradvar": float(gv)}
        print(f"R={R:.2f} L={L} kappa={row['kappa']:.1f} cost={best.fun:.2e} "
              f"fid={fid:.5f} gradvar={gv:.2e}", flush=True)
    results.append(row)

with open(os.path.join(here, os.environ.get("OUT", "r_sweep_results.json")), "w") as f:
    json.dump(results, f, indent=1)
