# carleman-vqls-plasma

**Does a variational quantum linear solver still train in the regime where Carleman linearization is supposed to help?**

Some quantum algorithms for nonlinear physics (for example, weakly nonlinear kinetic plasma dynamics) work by turning a nonlinear ODE into one large *linear* system through **Carleman linearization**, then solving that linear system on a quantum computer. The linearization only converges when dissipation beats nonlinearity, a condition usually written as **R < 1**.

This repository builds that chain end to end at small scale:

1. Carleman linearization of a scalar nonlinear ODE, checking where truncation converges.
2. The Carleman time-stepping written as a single "history-state" linear system.
3. That system solved with the **Variational Quantum Linear Solver** (VQLS, Bravo-Prieto, Cerezo et al.) on 5–6 simulated qubits, while sweeping R toward 1 to see what happens to conditioning and trainability.
4. Stretch: a 1D1V Fourier–Hermite Vlasov solver, as the first step toward the plasma setting.

It is a learning and auditing project, not a claim of new quantum advantage. Prior work exists on Carleman + VQLS (e.g. for Burgers' equation); the aim here is to understand where the costs hide.

## Status

| Stage | Folder | What it shows | Status |
|---|---|---|---|
| Warm-up | [`warmups/qubit-basics`](warmups/qubit-basics) | 1–2 qubit circuits by hand in NumPy, then in Qiskit | Not started |
| 0 | [`stages/00-carleman-scalar`](stages/00-carleman-scalar) | Carleman truncation error vs. level K for several R | Not started |
| 1 | [`stages/01-history-state-system`](stages/01-history-state-system) | History-state linear system; condition number vs. R, K, steps | Not started |
| 2 | [`stages/02-vqls`](stages/02-vqls) | VQLS from scratch; training and gradient variance as R → 1 | Not started |
| 3 (stretch) | [`stages/03-vlasov-hermite`](stages/03-vlasov-hermite) | 1D1V Fourier–Hermite Vlasov, validated on linear Landau damping | Not started |

Dated progress, dead ends and lessons are logged in [`NOTEBOOK.md`](NOTEBOOK.md). Results will be written up in [`docs/`](docs).

## Repository layout

```
warmups/        small exercises (qubit basics)
stages/         one folder per stage, each with its own README, code and plots
figures/        final figures used in the write-up
docs/           report and notes
NOTEBOOK.md     dated research log
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Each stage folder explains how to run its scripts.

## AI use

I use Claude (Anthropic) as a collaborator. Claude explains background material, points me to sources, drafts study notes, set up the repository scaffolding, and writes implementation code. I own the questions, the derivations, the predictions made before each run, the validation checks and the interpretation of results. Every commit that contains Claude-written content carries a `Co-authored-by: Claude` trailer, and each stage README says who wrote what.

## References

- J.-P. Liu et al., "Efficient quantum algorithm for dissipative nonlinear differential equations," *PNAS* 118 (2021).
- C. Bravo-Prieto, R. LaRose, M. Cerezo, Y. Subasi, L. Cincio, P. J. Coles, "Variational Quantum Linear Solver," *Quantum* 7, 1188 (2023), arXiv:1909.05820.
- M. Cerezo et al., "Does provable absence of barren plateaus imply classical simulability?" arXiv:2312.09121.

## License

MIT, see [LICENSE](LICENSE).
