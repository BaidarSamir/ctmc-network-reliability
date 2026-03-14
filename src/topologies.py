"""
Network Topology Definitions

Provides factory functions for the three baseline topologies used in
the reliability study, plus a drawing utility for the report figures.
"""

import networkx as nx
import matplotlib.pyplot as plt


def build_topologies(n: int = 6, ba_m: int = 2, seed: int = 42) -> dict:
    """
    Create the three canonical topologies for comparison.

    Parameters
    ----------
    n : int
        Number of nodes (shared across all topologies).
    ba_m : int
        Number of edges to attach from a new node in the Barabási–Albert
        model (controls density).
    seed : int
        Seed for the BA random graph (reproducibility).

    Returns
    -------
    dict mapping topology name → nx.Graph.
    """
    topologies = {
        'Path': nx.path_graph(n),
        'Complete (Mesh)': nx.complete_graph(n),
        'Scale-Free (BA)': nx.barabasi_albert_graph(n, ba_m, seed=seed),
    }
    return topologies


def draw_topologies(topologies: dict, savepath: str = None):
    """
    Draw all topologies side-by-side for the report figure.

    Parameters
    ----------
    topologies : dict
        Mapping name → nx.Graph.
    savepath : str, optional
        If provided, save the figure to this path.
    """
    n_top = len(topologies)
    fig, axes = plt.subplots(1, n_top, figsize=(5 * n_top, 4.5))
    if n_top == 1:
        axes = [axes]

    palette = ['#2196F3', '#4CAF50', '#FF9800']

    for ax, (name, g), color in zip(axes, topologies.items(), palette):
        pos = nx.spring_layout(g, seed=0)
        nx.draw_networkx_nodes(g, pos, ax=ax, node_color=color,
                               node_size=500, edgecolors='#333', linewidths=1.5)
        nx.draw_networkx_edges(g, pos, ax=ax, width=2.0, alpha=0.7,
                               edge_color='#555')
        nx.draw_networkx_labels(g, pos, ax=ax, font_size=11,
                                font_weight='bold', font_color='white')
        ax.set_title(name, fontsize=13, fontweight='bold', pad=10)
        ax.axis('off')

        # Annotate with graph properties
        info = f"|V|={g.number_of_nodes()}, |E|={g.number_of_edges()}"
        ax.text(0.5, -0.08, info, transform=ax.transAxes,
                ha='center', fontsize=10, color='#666')

    fig.suptitle('Network Topologies Under Study', fontsize=15,
                 fontweight='bold', y=1.02)
    plt.tight_layout()

    if savepath:
        fig.savefig(savepath, dpi=200, bbox_inches='tight')
        print(f"[✓] Topology diagram saved → {savepath}")

    plt.close(fig)
