# ctmc-network-reliability

Exact analytical and Monte Carlo verification of steady-state availability for networks under stochastic node failures, modeled as Continuous-Time Markov Chains (CTMC).

This is a research project, not a library. The goal is to make every mathematical step explicit — from generator matrix construction to Gillespie simulation — and to study how network topology shapes long-run reliability.

---

## What it does

Each node in an undirected graph independently alternates between *operational* and *failed* states with exponential failure rate λ and repair rate μ. The full system state space {0,1}^N is enumerated, the infinitesimal generator matrix Q is built from first principles, and the steady-state probability vector π is obtained by solving πQ = 0. System availability is defined as the aggregate probability of states whose active-node subgraph remains connected.

Results are validated against Gillespie-algorithm Monte Carlo simulations with 50 independent replications and 95% confidence intervals.

Three canonical topologies are compared:
- **Path graph** — minimal connectivity, no redundant paths
- **Complete (Mesh) graph** — maximal redundancy
- **Barabási–Albert scale-free graph** — hub-and-spoke structure, models realistic networks

---

## Key results (N=6, λ=0.05, μ=0.10)

| Topology | Analytical A | Monte Carlo Ā | 95% CI |
|----------|-------------|----------------|--------|
| Path | 0.3128 | 0.3093 | [0.3032, 0.3155] |
| Complete (Mesh) | 0.9822 | 0.9816 | [0.9803, 0.9828] |
| Scale-Free (BA) | 0.8230 | 0.8230 | [0.8182, 0.8278] |

All three topologies share identical per-node parameters. The nearly threefold spread in system availability (0.31 → 0.98) demonstrates that topological redundancy dominates individual component reliability.

---

## Project structure

```
ctmc-network-reliability/
├── src/
│   ├── ctmc_model.py       # State space enumeration, generator matrix Q
│   ├── simulation.py       # Gillespie SSA, confidence interval estimation
│   ├── topologies.py       # Graph constructors (path, complete, BA)
│   ├── analysis.py         # Results generation & sensitivity sweep (parameters here)
│   └── main.py             # Entry point
├── results/                # Generated figures and tables
├── report/
│   └── paper.tex           # LaTeX source for the research report
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/BaidarSamir/ctmc-network-reliability.git
cd ctmc-network-reliability
pip install -r requirements.txt
```

**Requirements:** Python 3.9+, NumPy, SciPy, NetworkX, Matplotlib.

---

## Usage

Run all experiments and generate all figures:

```bash
python src/main.py
```

Figures are saved to `results/`. The script runs in under a minute for N=6.

To experiment with different parameters, edit the constants at the top of `src/analysis.py`:

```python
N_NODES       = 6      # Number of nodes
FAIL_RATE     = 0.05   # λ: failure rate per node
RECOVER_RATE  = 0.10   # μ: repair rate per node
NUM_RUNS      = 50     # Number of independent replications
SIM_TIME      = 5000   # Simulation horizon per run
```

---

## Mathematical model

The system state is a binary vector s ∈ {0,1}^N. Two states are connected in Q if and only if they differ in exactly one component (Hamming distance 1), with rate λ for a failure transition (1→0) and rate μ for a recovery transition (0→1). The diagonal enforces row-sum zero. The steady-state π is obtained by replacing one column of Q^T with the normalization constraint and solving the resulting linear system.

The sanity check: with λ=0.05 and μ=0.10, the per-node steady-state availability is p = μ/(λ+μ) = 2/3, and the all-up state probability should be p^6 ≈ 0.0878. The model reproduces this exactly under any topology.

Full derivation, proofs, and discussion in [`report/paper.tex`](report/paper.tex).

---

## Scalability note

Exact CTMC analysis requires enumerating 2^N states. For N=6 this is 64 states — solved in milliseconds. At N=20 the state space exceeds 10^6, making exact methods impractical. Monte Carlo simulation scales linearly in N and remains feasible for large networks at the cost of statistical precision.

---

## References

- Trivedi, K.S. *Probability and Statistics with Reliability, Queuing, and Computer Science Applications*, 2nd ed. Wiley, 2002.
- Gillespie, D.T. "Exact stochastic simulation of coupled chemical reactions." *J. Physical Chemistry*, 81(25), 1977.
- Barabási, A.-L. and Albert, R. "Emergence of scaling in random networks." *Science*, 286(5439), 1999.
- Norris, J.R. *Markov Chains*. Cambridge University Press, 1998.
- Albert, R., Jeong, H., and Barabási, A.-L. "Error and attack tolerance of complex networks." *Nature*, 406, 2000.
