"""Figures for note N2 (Claude-written). Reads the logged results in this folder."""
import json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "..", "figures")

rows = {}
for line in open(os.path.join(here, "r_sweep_run1.log")):
    m = re.match(r"R=([\d.]+) L=(\d) kappa=([\d.]+) cost=(\S+) fid=(\S+)", line)
    if m:
        R, L = float(m[1]), int(m[2])
        rows.setdefault(R, {})[L] = float(m[5]); rows[R]["kappa"] = float(m[3])
for r in json.load(open(os.path.join(here, "r_sweep_tail.json"))):
    rows[r["R"]] = {2: r["L2"]["fidelity"], 4: r["L4"]["fidelity"], 6: r["L6"]["fidelity"], "kappa": r["kappa"]}
Rs = sorted(rows)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for L, mk in ((2, "o"), (4, "s"), (6, "^")):
    ax[0].plot(Rs, [1 - rows[R][L] for R in Rs], mk + "-", ms=4, label=f"L = {L}")
ax[0].set_yscale("log"); ax[0].set_xlabel("R"); ax[0].set_ylabel("infidelity 1 − F")
ax[0].set_ylim(top=0.25); ax[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left"); ax[0].set_title("(a) 6 qubits, best of 8 starts", fontsize=9)

g = json.load(open(os.path.join(here, "local_vs_global.json")))
for R, ls in ((0.2, "-"), (1.0, "--")):
    s = [d for d in g if d["R"] == R]
    ax[1].plot([d["n"] for d in s], [d["global"] for d in s], "o" + ls, color="C0", ms=4, label=f"global, R={R}")
    ax[1].plot([d["n"] for d in s], [d["local"] for d in s], "s" + ls, color="C3", ms=4, label=f"local, R={R}")
ax[1].set_yscale("log"); ax[1].set_xlabel("qubits n (depth L = n)"); ax[1].set_ylabel(r"Var[$\partial C/\partial\theta_0$]")
ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("(b) gradient variance, 300 samples", fontsize=9)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(out, "n2_vqls_results.pdf")); fig.savefig(os.path.join(out, "n2_vqls_results.png"), dpi=200)
print({R: round(rows[R]["kappa"], 1) for R in Rs})
