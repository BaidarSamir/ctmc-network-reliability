# CTMC Network Reliability Analysis

**A comparative study of network topology reliability using Continuous-Time Markov Chains (CTMC) and Monte Carlo simulations.**

---

## Abstract

This project investigates the steady-state availability of networks under stochastic node failures. By modeling the system as a Continuous-Time Markov Chain (CTMC), we derive exact analytical solutions for system availability and validate them against Monte Carlo simulations using the Gillespie algorithm. 

The study compares three canonical network topologies—Path, Complete (Mesh), and Scale-Free (Barabási–Albert)—demonstrating how topological redundancy influences long-run reliability.

---

## Methodology

### 1. Mathematical Model
Consider a network $G(V, E)$ with $N$ nodes.
*   **Failure Process**: Each node $i$ fails independently with rate $\lambda$ (exponential inter-arrival times).
*   **Repair Process**: A failed node is repaired with rate $\mu$ (exponential repair times).
*   **System State**: The state is a vector $x \in \{0, 1\}^N$, where 1 represents operational and 0 represents failed. This generates a state space of size $2^N$.
*   **Generator Matrix**: The infinitesimal generator matrix $Q$ is constructed from first principles based on state transitions.

The steady-state probability vector $\pi$ is found by solving the linear system:
$$ \pi Q = 0, \quad \sum \pi_i = 1 $$

### 2. Availability Metric
The system is defined as **operational** if the subgraph induced by the active nodes remains connected.
$$ A = \sum_{x \in S_{\text{connected}}} \pi(x) $$

### 3. Simulation Approach
To validate the analytical results, we employ **Monte Carlo simulations** using the **Gillespie Algorithm** (Stochastic Simulation Algorithm).
*   Time-to-next-event is sampled from an exponential distribution.
*   50 independent replications are performed to estimate mean availability and 95% confidence intervals.

### 4. Topologies Evaluated
We analyze three distinct graph structures ($N=6$):
*   **Path Graph**: Minimal redundancy; any node failure partitions the network.
*   **Complete Graph**: Maximal redundancy; robust against multiple failures.
*   **Scale-Free (BA)**: Preferential attachment model; characteristic of real-world networks (e.g., Internet, social graphs).

![Network Topologies](results/topology_diagrams.png)
*Figure 1: Visual representation of the three network topologies analyzed.*

---

## Results

Experiments were conducted with $N=6$, failure rate $\lambda=0.05$, and repair rate $\mu=0.10$.

### Analytical vs. Monte Carlo Verification
The simulation results show excellent agreement with the exact CTMC solutions, verifying the correctness of the generator matrix construction.

![Availability Comparison](results/availability_comparison.png)
*Figure 2: Comparison of Analytical (Exact) and Monte Carlo (Simulated) steady-state availability.*

| Topology | Analytical $A$ | Monte Carlo $\bar{A}$ | 95% CI |
| :--- | :---: | :---: | :---: |
| **Path** | 0.3128 | 0.3093 | [0.3032, 0.3155] |
| **Complete (Mesh)** | 0.9822 | 0.9816 | [0.9803, 0.9828] |
| **Scale-Free (BA)** | 0.8230 | 0.8230 | [0.8182, 0.8278] |

**Key Finding**: Despite identical component reliability, the Complete graph achieves $\sim 98\%$ availability compared to only $\sim 31\%$ for the Path graph, quantifying the massive impact of redundancy.

### Convergence Analysis
The running availability $\hat{A}(t)$ from the Monte Carlo simulation converges to the analytical steady-state value as expected.

![Convergence Plot](results/convergence_plot.png)
*Figure 3: Time-domain convergence of the Monte Carlo simulation.*

### Sensitivity Analysis
We explore how system availability degrades as the failure-to-repair ratio $\rho = \lambda/\mu$ increases.

![Sensitivity Analysis](results/sensitivity_analysis.png)
*Figure 4: Impact of increasing component failure rates on system availability.*

---

## Usage

### Requirements
Ensure you have Python 3 installed. Install the dependencies:
```bash
pip install -r requirements.txt
```

### Running the Experiment
To reproduce the analysis and generate all figures:
```bash
python src/main.py
```
This will:
1.  Solve the CTMC matrices for all topologies.
2.  Run Monte Carlo simulations.
3.  Generate and save plots to the `results/` directory.

---

## Project Structure

```
ctmc-network-reliability/
├── src/
│   ├── ctmc_model.py       # State space enumeration & Generator matrix Q construction
│   ├── simulation.py       # Gillespie SSA implementation & Monte Carlo logic
│   ├── topologies.py       # Graph constructors (NetworkX wrappers)
│   ├── analysis.py         # Orchestration, plotting, and sensitivity analysis
│   └── main.py             # Entry point
├── results/                # Output figures (PNGs) and tables
├── report/
│   └── paper.tex           # LaTeX source for the formal report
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

Full derivation, proofs, and discussion in [`report/Rapport.pdf`](report/Rapport.pdf).

---


## Visualizations

### Availability Comparison
![Availability Comparison](results/availability_comparison.png)

### Convergence Plot
![Convergence Plot](results/convergence_plot.png)

### Sensitivity Analysis
![Sensitivity Analysis](results/sensitivity_analysis.png)

### Topology Diagrams
![Topology Diagrams](results/topology_diagrams.png)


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


