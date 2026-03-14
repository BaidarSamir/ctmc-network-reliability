"""
CTMC Model for Network Reliability Analysis

Constructs the full state space and infinitesimal generator matrix Q
for a network whose nodes fail/recover independently as Poisson processes.
Solves the global balance equations π Q = 0 for steady-state probabilities.
"""

import numpy as np
import scipy.linalg as la
import networkx as nx
from itertools import product


class NetworkReliabilityCTMC:
    """
    Continuous-Time Markov Chain model for network reliability.

    Each node i ∈ {0, …, N-1} is independently subject to:
        - failure:  operational → failed   at rate λ  (fail_rate)
        - repair:   failed → operational   at rate μ  (recover_rate)

    The system state s = (s_0, …, s_{N-1}) ∈ {0,1}^N encodes the binary
    status of every node (1 = up, 0 = down).  The state space has 2^N states.

    The network is *functional* in state s iff the subgraph induced by the
    operational nodes is connected and contains at least two nodes.
    """

    def __init__(self, graph: nx.Graph, fail_rate: float, recover_rate: float):
        """
        Parameters
        ----------
        graph : nx.Graph
            Network topology (undirected, connected).
        fail_rate : float
            Per-node failure rate λ (events / unit time).
        recover_rate : float
            Per-node repair rate μ (events / unit time).
        """
        self.graph = graph
        self.nodes = sorted(graph.nodes())
        self.num_nodes = len(self.nodes)
        self.fail_rate = fail_rate          # λ
        self.recover_rate = recover_rate    # μ

        # Enumerate every possible binary state vector
        self.states = list(product([0, 1], repeat=self.num_nodes))
        self.num_states = len(self.states)  # = 2^N
        self.state_to_idx = {s: i for i, s in enumerate(self.states)}

        # Pre-compute the functional (available) flag for each state
        self._functional = [self._check_functional(s) for s in self.states]

        # Build the generator matrix
        self.Q = self._build_generator_matrix()

    # ------------------------------------------------------------------
    # Functionality criterion
    # ------------------------------------------------------------------
    def _check_functional(self, state: tuple) -> bool:
        """
        Return True iff the network is *available* in the given state.

        Availability criterion: the subgraph induced by the set of
        operational nodes {i : s_i = 1} is connected and has ≥ 2 nodes.
        (A single surviving node cannot sustain network service.)
        """
        active = [self.nodes[i] for i, v in enumerate(state) if v == 1]
        if len(active) < 2:
            return False
        return nx.is_connected(self.graph.subgraph(active))

    def is_functional(self, state_idx: int) -> bool:
        """Check functionality by state index (fast lookup)."""
        return self._functional[state_idx]

    # ------------------------------------------------------------------
    # Generator matrix construction
    # ------------------------------------------------------------------
    def _build_generator_matrix(self) -> np.ndarray:
        """
        Construct the infinitesimal generator matrix Q ∈ ℝ^{2^N × 2^N}.

        Off-diagonal entry Q[i,j] is non-zero only when states i and j
        differ in exactly one node position (Hamming distance 1):
            • If node k flips 1→0 (failure):  Q[i,j] = λ
            • If node k flips 0→1 (repair):   Q[i,j] = μ

        Diagonal entries enforce row-sum conservation:
            Q[i,i] = −Σ_{j≠i} Q[i,j]

        This ensures Q is a valid rate matrix (rows sum to zero).
        """
        Q = np.zeros((self.num_states, self.num_states))

        for i, state in enumerate(self.states):
            for k in range(self.num_nodes):
                next_state = list(state)
                if state[k] == 1:
                    # node k fails: 1 → 0
                    next_state[k] = 0
                    j = self.state_to_idx[tuple(next_state)]
                    Q[i, j] = self.fail_rate
                else:
                    # node k recovers: 0 → 1
                    next_state[k] = 1
                    j = self.state_to_idx[tuple(next_state)]
                    Q[i, j] = self.recover_rate

            # Diagonal: negative sum of the row (probability conservation)
            Q[i, i] = -np.sum(Q[i, :])

        return Q

    # ------------------------------------------------------------------
    # Steady-state solver
    # ------------------------------------------------------------------
    def solve_steady_state(self) -> tuple:
        """
        Solve for the unique steady-state distribution π satisfying:

            π Q = 0,   Σ_i π_i = 1.

        Method
        ------
        Q is singular by construction (rows sum to zero), so we replace
        one equation with the normalisation constraint.  Concretely, we
        set the first column of Q^T to all-ones and solve:

            Q^T · π^T = e_1

        where e_1 = (1, 0, …, 0)^T.

        Returns
        -------
        pi : ndarray, shape (2^N,)
            Steady-state probability vector.
        availability : float
            Steady-state availability = Σ_{s ∈ F} π_s.
        """
        # Work with Q^T for the left-eigenvector formulation
        A = self.Q.T.copy()

        # Replace first row with normalisation constraint
        A[0, :] = 1.0

        # Right-hand side: first entry = 1 (normalisation), rest = 0
        b = np.zeros(self.num_states)
        b[0] = 1.0

        # Solve the linear system A · π = b
        pi = la.solve(A, b)

        # Steady-state availability: sum of π over functional states
        availability = sum(pi[i] for i in range(self.num_states)
                          if self._functional[i])

        return pi, availability

    # ------------------------------------------------------------------
    # Accessors for analysis
    # ------------------------------------------------------------------
    def get_state_labels(self) -> list:
        """Return human-readable labels for every state."""
        return [''.join(str(b) for b in s) for s in self.states]

    def get_functional_states(self) -> list:
        """Return indices of functional (available) states."""
        return [i for i in range(self.num_states) if self._functional[i]]

    def print_generator_matrix(self):
        """Pretty-print the generator matrix Q (for small N only)."""
        labels = self.get_state_labels()
        header = '        ' + '  '.join(f'{l:>8s}' for l in labels)
        print(header)
        for i, row in enumerate(self.Q):
            vals = '  '.join(f'{v:8.4f}' for v in row)
            print(f'{labels[i]:>8s}  {vals}')
