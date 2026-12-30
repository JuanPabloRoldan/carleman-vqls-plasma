"""Global vs local VQLS cost: gradient variance vs qubit count (Claude-written).

Local cost (Bravo-Prieto et al. 2019, normalized form): with U|0> = |b>,
  phi = U^dag B|x> / ||B|x>||,  C_L = 1 - (1/n) sum_j Pr_phi(qubit j = 0).
C_L = 0 iff B|x> is parallel to |b>, same as the global cost.
U is the Householder reflection mapping e_0 to b_hat (real, U = U^dag).
"""
import json
import os
import sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "01-history-state-system"))
sys.path.insert(0, here)
from carleman_history import history_system  # noqa: E402
from vqls_statevector import ansatz_state, cost  # noqa: E402

K, H, NU, U0 = 4, 0.1, 1.0, 1.0


def householder(bh):
    v = -bh.copy(); v[0] += 1.0
    nv = v @ v
    return np.eye(len(bh)) if nv < 1e-14 else np.eye(len(bh)) - 2 * np.outer(v, v) / nv


def local_cost(th, B, UB, n, L):
    x = ansatz_state(th, n, L)
    phi = UB @ x
    p = (phi ** 2).reshape([2] * n) / (phi @ phi)
    s = sum(p.sum(axis=tuple(k for k in range(n) if k != j))[0] for j in range(n))
    return 1.0 - s / n


def gvar(f, args, P, rng, N=300, eps=1e-5):
    g = []
    for _ in range(N):
        th = rng.uniform(0, 2 * np.pi, P)
        e = np.zeros(P); e[0] = eps
        g.append((f(th + e, *args) - f(th - e, *args)) / (2 * eps))
    return float(np.var(g))


rng = np.random.default_rng(11)
res = []
for R in (0.2, 1.0):
    for n in (4, 6, 8, 10):
        B, b = history_system(K, NU, R, U0, H, n_steps=2 ** (n - 2) - 1)
        bh = b / np.linalg.norm(b)
        UB = householder(bh) @ B
        L = n; P = (L + 1) * n
        vg = gvar(cost, (B, bh, n, L), P, rng)
        vl = gvar(local_cost, (B, UB, n, L), P, rng)
        res.append({"R": R, "n": n, "L": L, "global": vg, "local": vl})
        print(f"R={R} n={n} L={L} Var global={vg:.3e} local={vl:.3e}", flush=True)
json.dump(res, open(os.path.join(here, "local_vs_global.json"), "w"), indent=1)
