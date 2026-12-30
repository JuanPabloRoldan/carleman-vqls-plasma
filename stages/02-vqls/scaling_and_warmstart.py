"""Two experiments on the Carleman history system (Claude-written).

(a) Trainability vs size: variance of dC/dtheta_0 at random theta for
    n = 4..10 qubits (K = 4 Carleman levels, 2^(n-2) time blocks), depth L = n,
    at R = 0.2 and R = 1.0. Global cost -> expect exponential decay in n.
(b) Warm start: 6 qubits, L = 4. Sweep R = 0.2 -> 1.0 starting each solve from
    the previous optimum, vs best-of-3 cold starts. Compare cost and function
    evaluations.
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

K, H, NU, U0 = 4, 0.1, 1.0, 1.0
rng = np.random.default_rng(7)
out = {"gradvar": [], "warm": []}


def system(n, R):
    B, b = history_system(K, NU, R, U0, H, n_steps=2 ** (n - 2) - 1)
    return B, b / np.linalg.norm(b)


def grad0(th, B, bh, n, L, eps=1e-5):
    e = np.zeros_like(th); e[0] = eps
    return (cost(th + e, B, bh, n, L) - cost(th - e, B, bh, n, L)) / (2 * eps)


if os.environ.get("PART", "ab") in ("a", "ab"):
    for R in (0.2, 1.0):
        for n in (4, 6, 8, 10):
            B, bh = system(n, R)
            L = n
            g = [grad0(rng.uniform(0, 2 * np.pi, (L + 1) * n), B, bh, n, L) for _ in range(300)]
            v = float(np.var(g))
            out["gradvar"].append({"R": R, "n": n, "L": L, "var": v})
            print(f"(a) R={R} n={n} L={L} Var[dC/dth0]={v:.3e}", flush=True)

if os.environ.get("PART", "ab") in ("b", "ab"):
    n, L = 6, 4
    Rs = [0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0]
    th_prev = None
    for R in Rs:
        B, bh = system(n, R)
        xt = np.linalg.solve(B, bh); xt /= np.linalg.norm(xt)
        cold = []
        for _ in range(3):
            r = minimize(cost, rng.uniform(0, 2 * np.pi, (L + 1) * n), args=(B, bh, n, L),
                         method="L-BFGS-B", options={"maxiter": 3000})
            cold.append(r)
        cbest = min(cold, key=lambda r: r.fun)
        cnfev = int(np.mean([r.nfev for r in cold]))
        start = cbest.x if th_prev is None else th_prev
        w = minimize(cost, start, args=(B, bh, n, L), method="L-BFGS-B", options={"maxiter": 3000})
        th_prev = w.x
        fw = float(abs(ansatz_state(w.x, n, L) @ xt) ** 2)
        fc = float(abs(ansatz_state(cbest.x, n, L) @ xt) ** 2)
        out["warm"].append({"R": R, "cold_cost": float(cbest.fun), "cold_fid": fc, "cold_nfev_mean": cnfev,
                            "warm_cost": float(w.fun), "warm_fid": fw, "warm_nfev": int(w.nfev)})
        print(f"(b) R={R} cold: cost={cbest.fun:.2e} fid={fc:.4f} nfev~{cnfev} | "
              f"warm: cost={w.fun:.2e} fid={fw:.4f} nfev={w.nfev}", flush=True)

with open(os.path.join(here, f"scaling_warm_{os.environ.get('PART','ab')}.json"), "w") as f:
    json.dump(out, f, indent=1)
