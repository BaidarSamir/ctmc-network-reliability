"""
Monte Carlo Simulation for CTMC Network Reliability

Implements the Gillespie Stochastic Simulation Algorithm (SSA) to
sample continuous-time trajectories of the Markov chain and estimate
steady-state availability via time-averaging.
"""

import numpy as np
from src.ctmc_model import NetworkReliabilityCTMC


def gillespie_single_run(model: NetworkReliabilityCTMC,
                         max_time: float = 5000.0,
                         record_interval: float = 10.0,
                         seed: int = None) -> dict:
    """
    Simulate one trajectory of the CTMC using the Gillespie algorithm.

    Algorithm (for each step)
    -------------------------
    1. Given current state index i, read the off-diagonal rates from
       row Q[i,:].  The total exit rate is Λ_i = −Q[i,i] = Σ_{j≠i} Q[i,j].

    2. Draw the sojourn time Δt ~ Exp(Λ_i).

    3. Select the next state j with probability Q[i,j] / Λ_i.

    4. Accumulate functional time if the current state is available.

    5. Advance the clock: t ← t + Δt.

    Parameters
    ----------
    model : NetworkReliabilityCTMC
        The CTMC model (provides Q matrix and functionality flags).
    max_time : float
        Total simulation horizon T.
    record_interval : float
        Interval at which to record running availability snapshots.
    seed : int, optional
        RNG seed for reproducibility.

    Returns
    -------
    dict with keys:
        'times'         : list of snapshot times
        'availability'  : list of running availability at each snapshot
        'final_avail'   : final availability estimate A_sim(T)
    """
    rng = np.random.default_rng(seed)

    # Start from the all-operational state (1,1,...,1)
    all_up = tuple([1] * model.num_nodes)
    current_idx = model.state_to_idx[all_up]

    t = 0.0
    time_functional = 0.0

    # Snapshot recording
    next_record = record_interval
    snap_times = [0.0]
    snap_avail = [1.0]

    while t < max_time:
        # --- Step 1: read off-diagonal rates from row Q[current_idx] ---
        rates = model.Q[current_idx].copy()
        rates[current_idx] = 0.0  # mask the diagonal

        total_rate = rates.sum()
        if total_rate <= 0:
            # Absorbing state (shouldn't happen with repair, but be safe)
            break

        # --- Step 2: draw sojourn time from Exp(total_rate) ---
        dt = rng.exponential(1.0 / total_rate)

        # --- Step 4: accumulate functional time for this sojourn ---
        if model.is_functional(current_idx):
            time_functional += min(dt, max_time - t)

        t += dt

        # --- Record snapshots at regular intervals ---
        while next_record <= t and next_record <= max_time:
            snap_times.append(next_record)
            snap_avail.append(time_functional / next_record
                              if next_record > 0 else 1.0)
            next_record += record_interval

        if t >= max_time:
            break

        # --- Step 3: choose next state proportional to rates ---
        probs = rates / total_rate
        next_idx = rng.choice(model.num_states, p=probs)
        current_idx = next_idx

    final_avail = time_functional / max_time
    return {
        'times': snap_times,
        'availability': snap_avail,
        'final_avail': final_avail
    }


def monte_carlo_availability(model: NetworkReliabilityCTMC,
                             num_runs: int = 50,
                             max_time: float = 5000.0,
                             record_interval: float = 10.0,
                             base_seed: int = 42) -> dict:
    """
    Run multiple independent Gillespie replications and aggregate results.

    Returns mean availability, 95 % confidence interval, and the
    time-series of running availability (averaged over replications).

    Parameters
    ----------
    model : NetworkReliabilityCTMC
    num_runs : int
        Number of independent replications.
    max_time : float
        Simulation horizon per run.
    record_interval : float
        Snapshot interval for convergence tracking.
    base_seed : int
        Base seed (each run uses base_seed + run_index).

    Returns
    -------
    dict with keys:
        'mean_avail'    : float, mean of final availabilities
        'ci_low'        : float, lower 95 % CI bound
        'ci_high'       : float, upper 95 % CI bound
        'std'           : float, standard deviation
        'all_finals'    : ndarray of final availabilities per run
        'avg_times'     : time grid for averaged convergence curve
        'avg_avail'     : mean running availability at each grid point
    """
    finals = []
    # Use the snapshot times from the first run as the reference grid
    all_avail_curves = []

    for r in range(num_runs):
        result = gillespie_single_run(model, max_time=max_time,
                                      record_interval=record_interval,
                                      seed=base_seed + r)
        finals.append(result['final_avail'])
        all_avail_curves.append(np.array(result['availability']))

    finals = np.array(finals)
    mean_avail = finals.mean()
    std_avail = finals.std(ddof=1)
    ci_half = 1.96 * std_avail / np.sqrt(num_runs)

    # Average the convergence curves (align on the shortest)
    min_len = min(len(c) for c in all_avail_curves)
    aligned = np.array([c[:min_len] for c in all_avail_curves])
    avg_avail = aligned.mean(axis=0)
    avg_times = np.arange(min_len) * record_interval

    return {
        'mean_avail': mean_avail,
        'ci_low': mean_avail - ci_half,
        'ci_high': mean_avail + ci_half,
        'std': std_avail,
        'all_finals': finals,
        'avg_times': avg_times,
        'avg_avail': avg_avail
    }
