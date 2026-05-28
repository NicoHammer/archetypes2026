import marimo

__generated_with = "0.23.3"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.data import DataLoader as StdDataLoader
    from torch_geometric.loader import DataLoader as PyGDataLoader
    from torch_geometric.nn import (
        GATConv,
        GINConv,
        GraphConv,
        SAGEConv,
        global_add_pool,
    )

    repo_root = Path(__file__).resolve().parents[1]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    import copy
    import hashlib
    import json
    import math
    import os
    import warnings
    from enum import Enum

    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np

    from config import config
    from data_generation.label import Label
    from models.cnn import CNN
    from models.gcn import GCN
    from models.mlp import MLP
    from models.rnn import RNN
    from models.transformer import Transformer
    from translation.to_cnn import translate_cnn_dataset
    from translation.to_gcn import translate_gcn_dataset
    from translation.to_mlp_example import translate_mlp_example_dataset
    from translation.to_rnn import translate_rnn_dataset
    from translation.to_transformer import translate_transformer_dataset

    return (
        CNN,
        Enum,
        F,
        GATConv,
        GCN,
        GINConv,
        GraphConv,
        Label,
        MLP,
        PyGDataLoader,
        RNN,
        SAGEConv,
        StdDataLoader,
        Transformer,
        config,
        copy,
        global_add_pool,
        hashlib,
        json,
        math,
        mo,
        nn,
        np,
        nx,
        os,
        pd,
        plt,
        torch,
        translate_cnn_dataset,
        translate_gcn_dataset,
        translate_mlp_example_dataset,
        translate_rnn_dataset,
        translate_transformer_dataset,
        warnings,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 0. GCN Translation Layer: Visualization
    """)
    return


@app.cell
def _(np, nx, plt):
    def visualize_data_archetypes(d=16):
        N = int(np.sqrt(d))
        np.random.seed(42)

        figsize = (12, 4)
        cmap = "coolwarm"

        # ==========================================
        # 1. DEFAULT (Single Node, N Features)
        # ==========================================
        fig1, (ax1_native, ax1_graph) = plt.subplots(1, 2, figsize=figsize)
        fig1.suptitle("Default / MLP Archetype", fontsize=18, fontweight="bold", y=1.05)

        features_default = np.random.rand(d)

        # native: vector (square cells)
        ax1_native.imshow(features_default.reshape(1, -1), cmap=cmap)
        ax1_native.set_yticks([])
        ax1_native.set_xticks(range(0, d, 2))
        for i, val in enumerate(features_default):
            ax1_native.text(
                i,
                0,
                f"{val:.1f}",
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )

        # graph: 1 node, N features
        G_default = nx.empty_graph(1)
        pos_def = {0: (0, 0)}

        nx.draw(
            G_default,
            pos_def,
            ax=ax1_graph,
            node_color="lightblue",
            node_size=1500,
            node_shape="o",
            edgecolors="black",
        )

        formatted_vals = [f"{val:.1f}" for val in features_default]
        chunk_size = 4
        chunks = [
            ", ".join(formatted_vals[i : i + chunk_size])
            for i in range(0, len(formatted_vals), chunk_size)
        ]
        vector_label = "[" + ",\n  ".join(chunks) + "]"

        ax1_graph.annotate(
            vector_label,
            xy=(0, 0),
            xycoords="data",
            xytext=(130, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9,
            fontfamily="monospace",
            arrowprops=dict(
                arrowstyle="->",
                lw=2,
                color="black",
                shrinkB=22,
            ),
        )

        ax1_graph.set_aspect("equal")

        ax1_graph.set_xlim(-0.3, 1.5)
        ax1_graph.set_ylim(-0.2, 0.2)

        ax1_native.set_title(
            f"Native Format (Vector, len={d})",
            ha="center",
            va="center",
            fontsize=12,
            pad=15,
        )
        ax1_graph.set_title(
            f"Graph Format (1 Node, {d} Features)",
            ha="center",
            va="center",
            fontsize=12,
            pad=15,
        )

        # ==========================================
        # 2. RELATIONAL (GCN)
        # ==========================================
        fig2, (ax2_native, ax2_graph) = plt.subplots(1, 2, figsize=figsize)
        fig2.suptitle(
            "Relational / GCN Archetype", fontsize=18, fontweight="bold", y=1.08
        )

        features_relational = np.random.rand(N)
        G_rel = nx.cycle_graph(N)
        for u, v in G_rel.edges():
            G_rel[u][v]["weight"] = np.random.rand()

        pos_rel = nx.spring_layout(G_rel, seed=42)
        labels_rel = {i: f"{features_relational[i]:.1f}" for i in range(N)}
        edge_labels = {(u, v): f"{G_rel[u][v]['weight']:.1f}" for u, v in G_rel.edges()}

        # native format
        ax2_native.set_title(f"Native Format (Unified Matrix, N={N})", pad=15)
        nx.draw(
            G_rel,
            pos_rel,
            ax=ax2_native,
            node_color=features_relational,
            cmap=cmap,
            node_size=800,
            edgecolors="black",
        )
        nx.draw_networkx_labels(
            G_rel, pos_rel, labels=labels_rel, ax=ax2_native, font_size=10
        )
        nx.draw_networkx_edge_labels(
            G_rel, pos_rel, edge_labels=edge_labels, ax=ax2_native, font_size=8
        )
        ax2_native.margins(0.2)

        # graph format
        ax2_graph.set_title("Graph Format (Explicit Topology)", pad=15)
        nx.draw(
            G_rel,
            pos_rel,
            ax=ax2_graph,
            node_color=features_relational,
            cmap=cmap,
            node_size=800,
            edgecolors="black",
        )
        nx.draw_networkx_labels(
            G_rel, pos_rel, labels=labels_rel, ax=ax2_graph, font_size=10
        )
        nx.draw_networkx_edge_labels(
            G_rel, pos_rel, edge_labels=edge_labels, ax=ax2_graph, font_size=8
        )
        ax2_graph.margins(0.2)

        # ==========================================
        # 3. SEQUENTIAL (RNN)
        # ==========================================
        fig3, (ax3_native, ax3_graph) = plt.subplots(1, 2, figsize=figsize)
        fig3.suptitle(
            "Sequential / RNN Archetype", fontsize=18, fontweight="bold", y=1.08
        )

        features_seq = np.random.rand(d)

        # native: time series (square cells)
        ax3_native.set_title(f"Native Format (Time Series, len={d})", pad=15)
        ax3_native.imshow(features_seq.reshape(1, -1), cmap="Greens")
        ax3_native.set_yticks([])
        ax3_native.set_xticks([])
        for i, val in enumerate(features_seq):
            ax3_native.text(
                i,
                0,
                f"{val:.1f}",
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )

        # graph: path graph (snake layout)
        ax3_graph.set_title("Graph Format (Path Graph)", pad=15)
        G_seq = nx.path_graph(d)

        # creates a 4x4 snake pattern
        pos_seq = {}
        for i in range(d):
            row = i // 4
            col = i % 4
            if row % 2 == 1:
                col = 3 - col  # reverse direction for odd rows
            pos_seq[i] = (col, -row)

        nx.draw(
            G_seq,
            pos_seq,
            ax=ax3_graph,
            node_color=features_seq,
            cmap="Greens",
            node_size=300,
            edgecolors="black",
            width=2.0,
        )
        labels_seq = {i: f"{features_seq[i]:.1f}" for i in range(d)}
        nx.draw_networkx_labels(
            G_seq, pos_seq, labels=labels_seq, ax=ax3_graph, font_size=7
        )
        ax3_graph.margins(0.15)

        # ==========================================
        # 4. SPATIAL (CNN)
        # ==========================================
        fig4, (ax4_native, ax4_graph) = plt.subplots(1, 2, figsize=(12, 5))
        fig4.suptitle("Spatial / CNN Archetype", fontsize=18, fontweight="bold", y=1.05)

        features_spatial = np.random.rand(N, N)

        # native: 2D image/grid
        ax4_native.set_title(f"Native Format (2D Grid, {N}x{N})", pad=15)
        ax4_native.set_xticks([])
        ax4_native.set_yticks([])
        ax4_native.imshow(features_spatial, cmap="Blues")
        for (i, j), val in np.ndenumerate(features_spatial):
            ax4_native.text(
                j,
                i,
                f"{val:.1f}",
                ha="center",
                va="center",
                color="black",
                fontsize=10,
            )

        # graph: 2D grid graph
        ax4_graph.set_title("Graph Format (Grid Graph)", pad=15)
        G_spatial = nx.grid_2d_graph(N, N)
        pos_spatial = {(x, y): (y, -x) for x, y in G_spatial.nodes()}
        flat_features_spatial = features_spatial.flatten()
        nx.draw(
            G_spatial,
            pos_spatial,
            ax=ax4_graph,
            node_color=flat_features_spatial,
            cmap="Blues",
            node_size=600,
            edgecolors="black",
        )
        labels_spatial = {
            (x, y): f"{features_spatial[x, y]:.1f}" for x, y in G_spatial.nodes()
        }
        nx.draw_networkx_labels(
            G_spatial,
            pos_spatial,
            labels=labels_spatial,
            ax=ax4_graph,
            font_size=8,
        )
        ax4_graph.margins(0.15)

        # ==========================================
        # 5. TRANSFORMER (Complete Graph)
        # ==========================================
        fig5, (ax5_native, ax5_graph) = plt.subplots(1, 2, figsize=(12, 5))
        fig5.suptitle("Transformer Archetype", fontsize=18, fontweight="bold", y=1.05)

        features_trans = np.random.rand(N, N)

        # native: stacked tokens
        ax5_native.set_title(f"Native Format ({N} Tokens of length {N})", pad=15)
        ax5_native.set_xticks([])
        ax5_native.set_yticks([])
        ax5_native.imshow(features_trans, cmap="Oranges")
        for _i in range(N):
            ax5_native.text(
                -0.8, i, f"Token {i}", ha="right", va="center", fontweight="bold"
            )
            for _j in range(N):
                ax5_native.text(
                    j,
                    i,
                    f"{features_trans[i, j]:.1f}",
                    ha="center",
                    va="center",
                    color="black",
                )

        # graph: complete graph
        ax5_graph.set_title("Graph Format (Complete Graph)", pad=15)
        G_trans = nx.complete_graph(N)
        pos_trans = nx.circular_layout(G_trans)

        nx.draw(
            G_trans,
            pos_trans,
            ax=ax5_graph,
            node_color="navajowhite",
            node_size=800,
            edgecolors="black",
        )

        # format labels as column vectors and push them outward radially
        for i, (x, y) in pos_trans.items():
            col_vec_str = "\n".join([f" {val:.1f} " for val in features_trans[i]])

            offset_multiplier_x = 1.4
            offset_x = x * offset_multiplier_x
            offset_multiplier_y = 1.7
            offset_y = y * offset_multiplier_y

            ax5_graph.text(
                offset_x,
                offset_y,
                col_vec_str,
                ha="center",
                va="center",
                fontsize=9,
                bbox=dict(
                    facecolor="white",
                    alpha=0.8,
                    edgecolor="gray",
                    boxstyle="round,pad=0.3",
                ),
            )

        ax5_graph.margins(0.5)

        plt.tight_layout()
        return [fig1, fig2, fig3, fig4, fig5]

    filenames = [
        "default_translation.png",
        "relational_translation.png",
        "sequential_translation.png",
        "spatial_translation.png",
        "transformer_translation.png",
    ]

    figs = visualize_data_archetypes(d=16)

    for fig, filename in zip(figs, filenames):
        fig.savefig(filename, format="pdf", bbox_inches="tight")

    figs
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Procedural Dataset Generation (Generalized Topological Variants)

    The rules below have been generalized to support any valid dimension $N$.
    They are designed to test the limits of Graph Convolutional architectures and the 1-Weisfeiler-Lehman test.
    """)
    return


@app.cell
def _(Enum, Label, math, mo, np, nx, torch, warnings):
    class TopologyRule(Enum):
        # isomorphic graphs
        V1_ISOMORPHIC_FEATURE_CLUSTERS = (
            "Parity: Clustered Features vs Alternating Features"
        )
        V2_ISOMORPHIC_EDGE_FLOW = (
            "Flow: Positive Pre-Activation vs Negative Pre-Activation"
        )
        V3_ISOMORPHIC_CONTIGUOUS_VS_FRAGMENTED = (
            "Snake: Contiguous Feature Path vs Fragmented Features"
        )
        V4_ISOMORPHIC_LOCAL_VS_GLOBAL = (
            "Chords: 1-Hop Feature Proximity vs N/2-Hop  Distance"
        )
        V5_ISOMORPHIC_NEIGHBORHOOD_DENSITY = (
            "Neighborhood: Target flanked by High vs Target flanked by Low"
        )
        # topological classification
        V6_DIFF_TOPOLOGY_ASSORTATIVITY = (
            "Assortativity: Path vs Cycle + Edge (Identical Degrees)"
        )
        V7_DIFF_TOPOLOGY_BIPARTITE = (
            "Chromatic: Circular Ladder vs Möbius Ladder (3-Regular)"
        )
        # random topologies
        V8_DYN_HOMOPHILY = (
            "Dynamic: Spectral Clustered Features vs Spectral Alternating Features"
        )
        V9_DYN_EDGE_FLOW = "Dynamic: Directed Flow High-to-Low vs Low-to-High"
        V10_DYN_TREE_PATH_VS_SCATTERED = (
            "Dynamic: 3-Node Connected Path vs 3 Scattered Nodes"
        )
        V11_DYN_PROXIMITY_VS_DISTANCE = (
            "Dynamic: 1-Hop Connected Pair vs Maximally Distant Pair"
        )
        V12_DYN_NEIGHBORHOOD_DENSITY = (
            "Dynamic: Hub flanked by High vs Hub flanked by Low"
        )
        V13_MLP_WIN_CANCELLATION_DENSITY = (
            "MLP Win: Dense Bipartite vs Sparse Cycle (Zero-Sum Features)"
        )
        V14_MLP_WIN_CANCELLATION_SCALE = (
            "MLP Win: High vs Low Weights (Zero-Sum Features)"
        )
        V15_MLP_WIN_ISOMORPHIC_INDEX = (
            "MLP Win: Fixed Sensor Grid (Isomorphic Topology)"
        )

    class ArchetypeVerifier:
        @staticmethod
        def verify_mlp_blindness(
            G1: nx.Graph,
            G0: nx.Graph,
            matrix1: torch.Tensor,
            matrix0: torch.Tensor,
            rule: TopologyRule,
        ):
            if not nx.is_isomorphic(G1, G0):
                if rule not in [
                    TopologyRule.V6_DIFF_TOPOLOGY_ASSORTATIVITY,
                    TopologyRule.V7_DIFF_TOPOLOGY_BIPARTITE,
                    TopologyRule.V13_MLP_WIN_CANCELLATION_DENSITY,
                    TopologyRule.V15_MLP_WIN_ISOMORPHIC_INDEX,
                ]:
                    warnings.warn(
                        f"MLP is not blind! Graphs are not isomorphic for rule {rule.name}.",
                        UserWarning,
                    )

            sorted_m1, _ = torch.sort(matrix1.flatten())
            sorted_m0, _ = torch.sort(matrix0.flatten())

            if not torch.allclose(sorted_m1, sorted_m0, atol=1e-5):
                if rule not in [
                    TopologyRule.V13_MLP_WIN_CANCELLATION_DENSITY,
                    TopologyRule.V14_MLP_WIN_CANCELLATION_SCALE,
                    TopologyRule.V15_MLP_WIN_ISOMORPHIC_INDEX,
                ]:
                    warnings.warn(
                        "MLP is not blind! Multisets of the flattened arrays differ."
                    )

        @staticmethod
        def verify_gcn_solvable(
            matrix1: torch.Tensor,
            matrix0: torch.Tensor,
            N: int,
            rule: TopologyRule,
        ):
            if rule in [
                TopologyRule.V12_DYN_NEIGHBORHOOD_DENSITY,
                TopologyRule.V13_MLP_WIN_CANCELLATION_DENSITY,
                TopologyRule.V14_MLP_WIN_CANCELLATION_SCALE,
                TopologyRule.V15_MLP_WIN_ISOMORPHIC_INDEX,
            ]:
                return

            def simulate_1hop_gcn_relu(mat):
                mat_2d = mat.view(N, N)
                features = torch.diag(mat_2d).view(N, 1)
                A = mat_2d - torch.diag(features.flatten())
                A_hat = A + torch.eye(N)
                D_hat = torch.diag(1.0 / A_hat.sum(dim=1))

                H = torch.mm(torch.mm(D_hat, A_hat), features)

                H_centered = H - H.mean()

                H_relu = torch.nn.functional.relu(H_centered)
                sorted_H, _ = torch.sort(H_relu.flatten())
                return sorted_H

            h1 = simulate_1hop_gcn_relu(matrix1)
            h0 = simulate_1hop_gcn_relu(matrix0)
            if torch.allclose(h1, h0, atol=1e-5):
                warnings.warn(
                    "GCN Warning! 1-hop aggregations (post-ReLU) are identical."
                )

    class CustomGCNDataset(torch.utils.data.Dataset):
        def __init__(
            self,
            rule: TopologyRule,
            size: int = 1024,
            d: int = 64,
            noise_std: float = 0.15,
            edge_dropout_prob: float | None = None,
            edge_rewire_prob: float | None = None,
            seed: int = 42,
            verify_generation: bool = True,
        ):
            self.rule = rule
            self.size = size
            self.d = d
            self.noise_std = noise_std
            self.edge_dropout_prob = edge_dropout_prob
            self.edge_rewire_prob = edge_rewire_prob
            self.seed = seed
            self.verify_generation = verify_generation

            self.N = int(math.sqrt(self.d))
            if self.N * self.N != self.d:
                raise ValueError(
                    f"Vector dimension d={self.d} must be a perfect square."
                )
            if self.N < 8 or self.N % 4 != 0:
                raise ValueError(
                    "N must be a multiple of 4 (>= 8) for these archetypes."
                )

            if self.verify_generation:
                self._run_theoretical_checks()

        def _run_theoretical_checks(self):
            mat0, _, _ = self.__getitem__(0)
            mat1, _, _ = self.__getitem__(1)

            def extract_graph(mat_flat):
                mat_2d = mat_flat.view(self.N, self.N)
                A = mat_2d - torch.diag(torch.diag(mat_2d))
                G = nx.from_numpy_array(A.numpy())
                return G

            G0 = extract_graph(mat0)
            G1 = extract_graph(mat1)

            ArchetypeVerifier.verify_mlp_blindness(G1, G0, mat1, mat0, self.rule)
            ArchetypeVerifier.verify_gcn_solvable(mat1, mat0, self.N, self.rule)

        def __len__(self) -> int:
            return self.size

        def __getitem__(self, idx: int):
            pair_seed = self.seed + (idx // 2)
            feature_generator = torch.Generator().manual_seed(pair_seed)
            shuffle_generator = torch.Generator().manual_seed(self.seed + idx)

            y = idx % 2

            if self.rule in [
                TopologyRule.V8_DYN_HOMOPHILY,
                TopologyRule.V9_DYN_EDGE_FLOW,
                TopologyRule.V11_DYN_PROXIMITY_VS_DISTANCE,
            ]:
                nx_seed = int(
                    torch.randint(
                        0,
                        100000,
                        (1,),
                        generator=torch.Generator().manual_seed(pair_seed),
                    ).item()
                )
                while True:
                    G = nx.connected_watts_strogatz_graph(
                        self.N, k=4, p=0.2, seed=nx_seed
                    )
            elif self.rule == TopologyRule.V10_DYN_TREE_PATH_VS_SCATTERED:
                nx_seed = int(
                    torch.randint(
                        0,
                        100000,
                        (1,),
                        generator=torch.Generator().manual_seed(pair_seed),
                    ).item()
                )

                G = nx.random_labeled_tree(self.N, seed=nx_seed)
            else:
                G = nx.cycle_graph(self.N)

            nx.set_edge_attributes(G, 1.0, "weight")

            if self.rule == TopologyRule.V1_ISOMORPHIC_FEATURE_CLUSTERS:
                base_features = torch.ones(self.N)
                base_features[self.N // 2 :] = -1.0
                base_features += (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )

                if y == 0:
                    alt_features = torch.zeros(self.N)
                    alt_features[0::2] = base_features[: self.N // 2]
                    alt_features[1::2] = base_features[self.N // 2 :]
                    base_features = alt_features

            elif self.rule == TopologyRule.V2_ISOMORPHIC_EDGE_FLOW:
                base_features = (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )

                G = nx.DiGraph(nx.cycle_graph(self.N))
                edges = list(G.edges())

                for u in range(self.N):
                    neighbors = list(G.successors(u))
                    v1, v2 = neighbors[0], neighbors[1]

                    if (base_features[v1] > base_features[v2] and y == 1) or (
                        base_features[v1] < base_features[v2] and y == 0
                    ):
                        G[u][v1]["weight"] = 0.8
                        G[u][v2]["weight"] = 0.2
                    else:
                        G[u][v1]["weight"] = 0.2
                        G[u][v2]["weight"] = 0.8

            elif self.rule == TopologyRule.V3_ISOMORPHIC_CONTIGUOUS_VS_FRAGMENTED:
                base_features = torch.zeros(self.N)
                base_features[0:4] = 2.0
                base_features += (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )

                shuffled_features = torch.zeros(self.N)
                if y == 1:
                    shuffled_features[0:4] = base_features[0:4]
                    shuffled_features[4:] = base_features[4:]
                else:
                    shuffled_features[0:2] = base_features[0:2]
                    shuffled_features[self.N // 2 : (self.N // 2) + 2] = base_features[
                        2:4
                    ]
                    neg_indices = [
                        i
                        for i in range(self.N)
                        if i not in [0, 1, self.N // 2, (self.N // 2) + 1]
                    ]
                    shuffled_features[neg_indices] = base_features[4:]
                base_features = shuffled_features

            elif self.rule == TopologyRule.V4_ISOMORPHIC_LOCAL_VS_GLOBAL:
                base_features = torch.zeros(self.N)
                base_features[0:2] = 2.0
                base_features += (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )

                shuffled_features = torch.zeros(self.N)
                if y == 1:
                    shuffled_features[0:2] = base_features[0:2]
                    shuffled_features[2:] = base_features[2:]
                else:
                    shuffled_features[0] = base_features[0]
                    shuffled_features[self.N // 2] = base_features[1]
                    neg_indices = [
                        i for i in range(self.N) if i not in [0, self.N // 2]
                    ]
                    shuffled_features[neg_indices] = base_features[2:]
                base_features = shuffled_features

            elif self.rule == TopologyRule.V5_ISOMORPHIC_NEIGHBORHOOD_DENSITY:
                base_features = torch.zeros(self.N)
                base_features[0] = 3.0
                base_features[1:3] = 1.0
                base_features[3:5] = -1.0
                base_features += (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )

                shuffled_features = torch.zeros(self.N)
                shuffled_features[0] = base_features[0]

                if y == 1:
                    shuffled_features[1] = base_features[1]
                    shuffled_features[self.N - 1] = base_features[2]
                    shuffled_features[2] = base_features[3]
                    shuffled_features[self.N - 2] = base_features[4]
                else:
                    shuffled_features[1] = base_features[3]
                    shuffled_features[self.N - 1] = base_features[4]
                    shuffled_features[2] = base_features[1]
                    shuffled_features[self.N - 2] = base_features[2]

                zero_indices = [
                    i
                    for i in range(self.N)
                    if i not in [0, 1, 2, self.N - 2, self.N - 1]
                ]
                shuffled_features[zero_indices] = base_features[5:]
                base_features = shuffled_features

            elif self.rule == TopologyRule.V6_DIFF_TOPOLOGY_ASSORTATIVITY:
                base_features = torch.full((self.N,), 2.0)
                base_features[0:2] = 1.0
                base_features += (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )

                shuffled_features = torch.zeros(self.N)

                if y == 1:
                    G = nx.path_graph(self.N)
                else:
                    G = nx.disjoint_union(nx.cycle_graph(self.N - 2), nx.path_graph(2))

                nx.set_edge_attributes(G, 1.0, "weight")

                deg_1_idx = 0
                deg_2_idx = 2
                for n, d in G.degree():
                    if d == 1:
                        shuffled_features[n] = base_features[deg_1_idx]
                        deg_1_idx += 1
                    elif d == 2:
                        shuffled_features[n] = base_features[deg_2_idx]
                        deg_2_idx += 1

                base_features = shuffled_features
            elif self.rule == TopologyRule.V7_DIFF_TOPOLOGY_BIPARTITE:
                base_features = torch.ones(self.N)
                base_features[self.N // 2 :] = -1.0
                base_features += (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )

                shuffled_features = torch.zeros(self.N)
                if y == 1:
                    G = nx.circular_ladder_graph(self.N // 2)
                    bipartite_color = nx.bipartite.color(G)

                    pos_idx, neg_idx = 0, self.N // 2
                    for _i in range(self.N):
                        if bipartite_color[_i] == 1:
                            shuffled_features[_i] = base_features[pos_idx]
                            pos_idx += 1
                        else:
                            shuffled_features[_i] = base_features[neg_idx]
                            neg_idx += 1
                else:
                    G = nx.cycle_graph(self.N)
                    G.add_edges_from([(i, i + self.N // 2) for i in range(self.N // 2)])

                    shuffled_features[0::2] = base_features[: self.N // 2]
                    shuffled_features[1::2] = base_features[self.N // 2 :]

                nx.set_edge_attributes(G, 1.0, "weight")
                base_features = shuffled_features

            elif self.rule == TopologyRule.V8_DYN_HOMOPHILY:
                base_features = torch.ones(self.N)
                base_features[self.N // 2 :] = -1.0
                base_features += (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )
                shuffled_features = torch.zeros(self.N)

                L = nx.normalized_laplacian_matrix(G).todense()
                evals, evecs = np.linalg.eigh(L)

                if y == 1:
                    # Fiedler vector (2nd smallest eigenvalue): maps to structural communities (Hhmophily)
                    fiedler_vec = np.asarray(evecs[:, 1]).flatten()
                    sorted_nodes = np.argsort(fiedler_vec)
                else:
                    # highest frequency eigenvector: maps to maximum structural alternation (heterophily)
                    high_freq_vec = np.asarray(evecs[:, -1]).flatten()
                    sorted_nodes = np.argsort(high_freq_vec)

                for _i, n in enumerate(sorted_nodes):
                    shuffled_features[n] = base_features[_i]
                base_features = shuffled_features

            elif self.rule == TopologyRule.V9_DYN_EDGE_FLOW:
                base_features = (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )
                G = nx.DiGraph(G)

                for u in G.nodes():
                    neighbors = list(G.successors(u))
                    if not neighbors:
                        continue

                    if y == 1:
                        # flow to low: target the neighbor with the minimum feature
                        target_v = min(neighbors, key=lambda v: base_features[v])
                    else:
                        # flow to high: target the neighbor with the maximum feature
                        target_v = max(neighbors, key=lambda v: base_features[v])

                    if len(neighbors) == 1:
                        G[u][neighbors[0]]["weight"] = 1.0
                    else:
                        for v in neighbors:
                            if v == target_v:
                                G[u][v]["weight"] = 0.8
                            else:
                                G[u][v]["weight"] = 0.2 / (len(neighbors) - 1)

            elif self.rule == TopologyRule.V10_DYN_TREE_PATH_VS_SCATTERED:
                base_features = torch.zeros(self.N)
                base_features[0:3] = 2.0
                base_features += (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )
                shuffled_features = torch.zeros(self.N)

                nodes = list(G.nodes())
                if y == 1:
                    # Class 1: Connected Path of 3 nodes
                    # find a node with degree >= 2 in the tree to be the middle of the path
                    valid_middles = [n for n, d in G.degree() if d >= 2]
                    middle = valid_middles[
                        int(
                            torch.randint(
                                0,
                                len(valid_middles),
                                (1,),
                                generator=feature_generator,
                            ).item()
                        )
                    ]
                    neighbors = list(G.neighbors(middle))
                    selected = [neighbors[0], middle, neighbors[1]]
                else:
                    # Class 0: 3 Scattered (Mutually Disconnected) Nodes
                    while True:
                        perm = torch.randperm(
                            self.N, generator=feature_generator
                        ).tolist()
                        selected = [nodes[i] for i in perm[:3]]
                        if (
                            not G.has_edge(selected[0], selected[1])
                            and not G.has_edge(selected[1], selected[2])
                            and not G.has_edge(selected[0], selected[2])
                        ):
                            break

                unselected = [n for n in nodes if n not in selected]
                for _i, n in enumerate(selected):
                    shuffled_features[n] = base_features[_i]
                for _i, n in enumerate(unselected):
                    shuffled_features[n] = base_features[_i + 3]
                base_features = shuffled_features

            elif self.rule == TopologyRule.V11_DYN_PROXIMITY_VS_DISTANCE:
                base_features = torch.zeros(self.N)
                base_features[0:2] = 2.0
                base_features += (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )
                shuffled_features = torch.zeros(self.N)

                if y == 1:
                    edges = list(G.edges())
                    u, v = edges[
                        int(
                            torch.randint(
                                0, len(edges), (1,), generator=feature_generator
                            ).item()
                        )
                    ]
                else:
                    paths = dict(nx.all_pairs_shortest_path_length(G))
                    max_dist = -1
                    u, v = 0, 1
                    for n1, dist_dict in paths.items():
                        for n2, d in dist_dict.items():
                            if d > max_dist:
                                max_dist = d
                                u, v = n1, n2

                unselected = [n for n in G.nodes() if n not in [u, v]]
                shuffled_features[u] = base_features[0]
                shuffled_features[v] = base_features[1]
                for i, n in enumerate(unselected):
                    shuffled_features[n] = base_features[i + 2]
                base_features = shuffled_features

            elif self.rule == TopologyRule.V12_DYN_NEIGHBORHOOD_DENSITY:
                base_features = (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )

                nx_seed = int(
                    torch.randint(0, 100000, (1,), generator=feature_generator).item()
                )

                while True:
                    G = nx.erdos_renyi_graph(self.N, p=0.67, seed=nx_seed)

                    valid_targets = [n for n, d in G.degree() if 2 <= d <= self.N // 2]

                    target = None
                    n_signal = []
                    nn_signal = []

                    for t in valid_targets:
                        neighbors = list(G.neighbors(t))
                        non_neighbors = [
                            n for n in G.nodes() if n not in neighbors and n != t
                        ]

                        deg_n_counts = {}
                        for n in neighbors:
                            d = G.degree(n)
                            deg_n_counts[d] = deg_n_counts.get(d, 0) + 1

                        deg_nn_map = {}
                        for nn in non_neighbors:
                            d = G.degree(nn)
                            deg_nn_map.setdefault(d, []).append(nn)

                        can_match = True
                        temp_nn_signal = []
                        for d, count in deg_n_counts.items():
                            if d not in deg_nn_map or len(deg_nn_map[d]) < count:
                                can_match = False
                                break
                            temp_nn_signal.extend(deg_nn_map[d][:count])

                        if can_match:
                            temp_unselected = [
                                n
                                for n in G.nodes()
                                if n not in [t] + neighbors + temp_nn_signal
                            ]

                            # lookahead Check: ensure no unselected node mimics a hub
                            has_spurious_hub = False
                            for u in temp_unselected:
                                u_neighbors = list(G.neighbors(u))
                                if not u_neighbors:
                                    continue

                                is_exclusively_n_signal = all(
                                    nbr in neighbors for nbr in u_neighbors
                                )
                                is_exclusively_nn_signal = all(
                                    nbr in temp_nn_signal for nbr in u_neighbors
                                )

                                if is_exclusively_n_signal or is_exclusively_nn_signal:
                                    has_spurious_hub = True
                                    break

                            if not has_spurious_hub:
                                target = t
                                n_signal = neighbors
                                nn_signal = temp_nn_signal
                                break

                    if target is not None:
                        break

                    nx_seed += 1

                nx.set_edge_attributes(G, 1.0, "weight")

                unselected = [
                    n for n in G.nodes() if n not in [target] + n_signal + nn_signal
                ]

                HIGH_VAL = 5.0
                LOW_VAL = -5.0
                num_sig = len(n_signal)

                noise_target = base_features[0]
                noise_high = base_features[1 : 1 + num_sig]
                noise_low = base_features[1 + num_sig : 1 + 2 * num_sig]
                noise_unselected = base_features[1 + 2 * num_sig :]

                high_vals = HIGH_VAL + noise_high
                low_vals = LOW_VAL + noise_low

                shuffled_features = torch.zeros(self.N)
                shuffled_features[target] = noise_target

                for i, n in enumerate(unselected):
                    shuffled_features[n] = noise_unselected[i]

                # distribute the exact same high_vals and low_vals based on class
                if y == 1:
                    for i, n in enumerate(n_signal):
                        shuffled_features[n] = high_vals[i]
                    for i, n in enumerate(nn_signal):
                        shuffled_features[n] = low_vals[i]
                else:
                    for i, n in enumerate(n_signal):
                        shuffled_features[n] = low_vals[i]
                    for i, n in enumerate(nn_signal):
                        shuffled_features[n] = high_vals[i]

                # shift the entire identical multiset up by 5.0
                base_features = shuffled_features + 5.0

            elif self.rule == TopologyRule.V13_MLP_WIN_CANCELLATION_DENSITY:
                base_features = torch.ones(self.N)
                if y == 1:
                    G = nx.complete_bipartite_graph(self.N // 2, self.N // 2)
                    nx.set_edge_attributes(G, 1.0, "weight")
                    base_features[0 : self.N // 4] = -1.0
                    base_features[self.N // 2 : self.N // 2 + self.N // 4] = -1.0
                else:
                    G = nx.cycle_graph(self.N)
                    nx.set_edge_attributes(G, 1.0, "weight")
                    for _i in range(self.N):
                        if _i % 4 in [2, 3]:
                            base_features[_i] = -1.0

            elif self.rule == TopologyRule.V14_MLP_WIN_CANCELLATION_SCALE:
                G = nx.cycle_graph(self.N)
                w = 5.0 if y == 1 else 1.0
                nx.set_edge_attributes(G, w, "weight")

                base_features = torch.ones(self.N)
                for _i in range(self.N):
                    if _i % 4 in [2, 3]:
                        base_features[_i] = -1.0

            elif self.rule == TopologyRule.V15_MLP_WIN_ISOMORPHIC_INDEX:
                G = nx.cycle_graph(self.N)
                nx.set_edge_attributes(G, 1.0, "weight")
                base_features = torch.ones(self.N)

                if y == 1:
                    G.add_edge(0, 2, weight=1.0)
                else:
                    mid = self.N // 2
                    G.add_edge(mid, (mid + 2) % self.N, weight=1.0)

            if self.edge_rewire_prob > 0.0 or self.edge_dropout_prob > 0.0:
                topo_generator = torch.Generator().manual_seed(pair_seed + 999)

                # 1. Edge Rewiring
                if self.edge_rewire_prob > 0.0:
                    edges = list(G.edges())
                    nodes = list(G.nodes())
                    for u, v in edges:
                        if (
                            torch.rand(1, generator=topo_generator).item()
                            < self.edge_rewire_prob
                        ):
                            G.remove_edge(u, v)
                            while True:
                                new_u = nodes[
                                    torch.randint(
                                        0, len(nodes), (1,), generator=topo_generator
                                    ).item()
                                ]
                                new_v = nodes[
                                    torch.randint(
                                        0, len(nodes), (1,), generator=topo_generator
                                    ).item()
                                ]
                                if new_u != new_v and not G.has_edge(new_u, new_v):
                                    G.add_edge(new_u, new_v, weight=1.0)
                                    break

                # 2. Edge Dropout
                if self.edge_dropout_prob > 0.0:
                    edges = list(G.edges())
                    for u, v in edges:
                        if (
                            torch.rand(1, generator=topo_generator).item()
                            < self.edge_dropout_prob
                        ):
                            G.remove_edge(u, v)

            if self.rule != TopologyRule.V15_MLP_WIN_ISOMORPHIC_INDEX:
                mapping = dict(
                    zip(
                        G.nodes(),
                        torch.randperm(self.N, generator=shuffle_generator).tolist(),
                    )
                )
                G = nx.relabel_nodes(G, mapping)
            else:
                mapping = {n: n for n in G.nodes()}

            matrix = torch.zeros((self.N, self.N))

            for u, v, data in G.edges(data=True):
                matrix[u, v] = data["weight"]
                if not G.is_directed():
                    matrix[v, u] = data["weight"]

            shuffled_features = torch.zeros(self.N)
            for old_idx, new_idx in mapping.items():
                shuffled_features[new_idx] = base_features[old_idx]

            matrix += torch.diag(shuffled_features)

            return matrix.flatten(), y, Label.RELATIONAL

    def generate_gcn_dataset(
        rule: TopologyRule,
        num_samples: int,
        save_path: str,
        noise_std: float,
        edge_dropout_prob: float = 0.0,
        edge_rewire_prob: float = 0.0,
        d: int = 64,
        seed: int = 42,
    ):
        dataset = CustomGCNDataset(
            rule=rule,
            size=num_samples,
            d=d,
            noise_std=noise_std,
            edge_dropout_prob=edge_dropout_prob,
            edge_rewire_prob=edge_rewire_prob,
            seed=seed,
        )
        samples = [dataset[i] for i in range(num_samples)]
        torch.save(samples, save_path)
        return samples

    ui_rule = mo.ui.dropdown(
        options={r.value: r for r in TopologyRule},
        value=TopologyRule.V12_DYN_NEIGHBORHOOD_DENSITY.value,
        label="Select Interactive Topological Variant:",
    )

    ui_rule
    return TopologyRule, generate_gcn_dataset, ui_rule


@app.cell
def _(mo):
    mo.md("""
    ### 2. Global Experiment Controls
    """)
    return


@app.cell
def _(config, mo):
    ui_samples = mo.ui.slider(
        start=128,
        stop=4096,
        step=128,
        value=1024,
        label="Joint Train + Val Dataset Size (num_samples)",
    )
    ui_noise = mo.ui.slider(
        start=0.0, stop=2.0, step=0.05, value=0.15, label="Feature Noise (Std)"
    )
    ui_edge_dropout = mo.ui.slider(
        start=0.0, stop=0.2, step=0.01, value=0.0, label="Edge Dropout Prob"
    )
    ui_edge_rewire = mo.ui.slider(
        start=0.0, stop=0.2, step=0.01, value=0.0, label="Edge Rewiring Prob"
    )

    ui_min_epochs = mo.ui.slider(
        start=10, stop=200, step=10, value=50, label="Min Epochs"
    )
    ui_max_epochs = mo.ui.slider(
        start=50, stop=500, step=50, value=500, label="Max Epochs"
    )
    ui_patience = mo.ui.slider(
        start=5, stop=50, step=5, value=20, label="Early Stopping Patience"
    )

    ui_models = mo.ui.multiselect(
        options=["GCN", "AltGCN", "MLP", "Transformer", "RNN", "CNN"],
        value=["GCN", "MLP"],
        label="Models to Evaluate",
    )

    ui_config_gcn = mo.ui.multiselect(
        options=[str(k) for k in config.gcn.sweep.keys()],
        value=[str(list(config.gcn.sweep.keys())[-1])],
        label="GCN/AltGCN Configs",
    )
    ui_config_mlp = mo.ui.multiselect(
        options=[str(k) for k in config.mlp.sweep.keys()],
        value=[str(list(config.mlp.sweep.keys())[-1])],
        label="MLP Configs",
    )
    ui_config_transformer = mo.ui.multiselect(
        options=[str(k) for k in config.transformer.sweep.keys()],
        value=[str(list(config.transformer.sweep.keys())[-1])],
        label="Transformer Configs",
    )
    ui_config_rnn = mo.ui.multiselect(
        options=[str(k) for k in config.rnn.sweep.keys()],
        value=[str(list(config.rnn.sweep.keys())[-1])],
        label="RNN Configs",
    )
    ui_config_cnn = mo.ui.multiselect(
        options=[str(k) for k in config.cnn.sweep.keys()],
        value=[str(list(config.cnn.sweep.keys())[-1])],
        label="CNN Configs",
    )
    ui_alt_conv = mo.ui.dropdown(
        options=["GINConv", "SAGEConv", "GATConv", "GraphConv"],
        value="GraphConv",
        label="Alternative Conv Method",
    )

    ui_lr = mo.ui.dropdown(
        options={
            "1e-2": 0.01,
            "5e-3": 0.005,
            "1e-3": 0.001,
            "5e-4": 0.0005,
            "1e-4": 0.0001,
        },
        value="5e-3",
        label="Learning Rate",
    )
    ui_wd = mo.ui.dropdown(
        options={
            "1e-2": 0.01,
            "1e-3": 0.001,
            "1e-4": 0.0001,
            "1e-5": 0.00001,
            "0.0": 0.0,
        },
        value="1e-2",
        label="Weight Decay",
    )
    ui_dropout = mo.ui.slider(
        start=0.0, stop=0.8, step=0.1, value=0.1, label="Dropout Rate"
    )
    ui_batch_size = mo.ui.dropdown(
        options={"16": 16, "32": 32, "64": 64, "128": 128},
        value="32",
        label="Batch Size",
    )

    ui_seeds = mo.ui.slider(
        start=1, stop=10, step=1, value=3, label="Number of Seeds (Averaging)"
    )
    ui_force_retrain = mo.ui.checkbox(label="Force Retrain (Ignore Cache)")

    ui_d = mo.ui.dropdown(
        options={
            "64 (8 Nodes)": 64,
            "144 (12 Nodes)": 144,
            "256 (16 Nodes)": 256,
        },
        value="64 (8 Nodes)",
        label="Vector Dimension (d)",
    )

    ui_train_split = mo.ui.slider(
        start=0.1, stop=0.9, step=0.05, value=0.5, label="Train Split Fraction"
    )
    ui_val_split = mo.ui.slider(
        start=0.1, stop=0.9, step=0.05, value=0.5, label="Val Split Fraction"
    )
    ui_test_size = mo.ui.slider(
        start=128, stop=4096, step=128, value=1024, label="Fixed Test Dataset Size"
    )

    controls = mo.vstack(
        [
            ui_d,
            ui_samples,
            ui_noise,
            mo.hstack([ui_edge_dropout, ui_edge_rewire]),
            mo.hstack([ui_train_split, ui_val_split]),
            ui_test_size,
            mo.hstack([ui_min_epochs, ui_max_epochs, ui_patience]),
            ui_models,
            mo.hstack([ui_config_gcn, ui_config_mlp, ui_config_transformer]),
            mo.hstack([ui_config_rnn, ui_config_cnn]),
            ui_alt_conv,
            ui_lr,
            ui_wd,
            ui_dropout,
            ui_batch_size,
            ui_seeds,
            ui_force_retrain,
        ]
    )
    controls
    return (
        ui_alt_conv,
        ui_batch_size,
        ui_config_cnn,
        ui_config_gcn,
        ui_config_mlp,
        ui_config_rnn,
        ui_config_transformer,
        ui_d,
        ui_dropout,
        ui_edge_dropout,
        ui_edge_rewire,
        ui_force_retrain,
        ui_lr,
        ui_max_epochs,
        ui_min_epochs,
        ui_models,
        ui_noise,
        ui_patience,
        ui_samples,
        ui_seeds,
        ui_test_size,
        ui_train_split,
        ui_val_split,
        ui_wd,
    )


@app.cell
def _(
    config,
    generate_gcn_dataset,
    translate_cnn_dataset,
    translate_gcn_dataset,
    translate_mlp_example_dataset,
    translate_rnn_dataset,
    translate_transformer_dataset,
    ui_d,
    ui_edge_dropout,
    ui_edge_rewire,
    ui_noise,
    ui_rule,
    ui_samples,
    ui_test_size,
):
    _raw = generate_gcn_dataset(
        rule=ui_rule.value,
        num_samples=ui_samples.value + ui_test_size.value,
        save_path="data/_tmp_notebook_raw.pt",
        noise_std=ui_noise.value,
        edge_dropout_prob=ui_edge_dropout.value,
        edge_rewire_prob=ui_edge_rewire.value,
        d=ui_d.value,
        seed=42,
    )

    config.data.input_dim = ui_d.value

    base_pyg_data = translate_gcn_dataset(
        "data/_tmp_notebook_raw.pt", "data/_tmp_notebook_gcn.pt"
    )
    base_mlp_data = translate_mlp_example_dataset(
        "data/_tmp_notebook_raw.pt", "data/_tmp_notebook_mlp.pt"
    )
    base_cnn_data = translate_cnn_dataset(
        "data/_tmp_notebook_raw.pt", "data/_tmp_notebook_cnn.pt"
    )
    base_rnn_data = translate_rnn_dataset(
        "data/_tmp_notebook_raw.pt", "data/_tmp_notebook_rnn.pt"
    )
    base_transformer_data = translate_transformer_dataset(
        "data/_tmp_notebook_raw.pt", "data/_tmp_notebook_transformer.pt"
    )
    return (
        base_cnn_data,
        base_mlp_data,
        base_pyg_data,
        base_rnn_data,
        base_transformer_data,
    )


@app.cell
def _(mo):
    mo.md("""
    ### 3. Topological Rule Verification (Interactive)
    """)
    return


@app.cell
def _(mo):
    ui_num_instances = mo.ui.slider(
        start=1, stop=5, step=1, value=3, label="Instances per Class"
    )
    ui_node_size = mo.ui.slider(
        start=500, stop=4000, step=100, value=1500, label="Node Size"
    )
    ui_edge_width = mo.ui.slider(
        start=1.0, stop=10.0, step=0.5, value=2.0, label="Edge Thickness"
    )
    ui_spring_k = mo.ui.slider(
        start=0.1, stop=5.0, step=0.1, value=1.5, label="Node Spacing (Spring 'k')"
    )

    ui_layout = mo.ui.dropdown(
        options=[
            "smart_components",
            "kamada_kawai",
            "planar",
            "spring",
            "circular",
            "shell",
        ],
        value="smart_components",
        label="Layout Algorithm",
    )
    ui_node_color = mo.ui.dropdown(
        options=["lightblue", "lightgreen", "salmon", "plum", "gold"],
        value="lightblue",
        label="Node Color",
    )
    ui_edge_color = mo.ui.dropdown(
        options=["gray", "black", "red", "blue", "teal"],
        value="gray",
        label="Edge Color",
    )

    ui_show_labels = mo.ui.multiselect(
        options=["Node IDs", "Node Values", "Edge Weights"],
        value=["Node IDs", "Node Values", "Edge Weights"],
        label="Visible Labels",
    )

    viz_controls = mo.vstack(
        [
            mo.hstack(
                [
                    ui_num_instances,
                    ui_layout,
                    ui_node_color,
                    ui_edge_color,
                    ui_show_labels,
                ],
                justify="space-around",
            ),
            mo.hstack(
                [ui_node_size, ui_edge_width, ui_spring_k], justify="space-around"
            ),
        ]
    )
    viz_controls
    return (
        ui_edge_color,
        ui_edge_width,
        ui_layout,
        ui_node_color,
        ui_node_size,
        ui_num_instances,
        ui_show_labels,
        ui_spring_k,
    )


@app.cell
def _(
    TopologyRule,
    base_pyg_data,
    math,
    mo,
    np,
    nx,
    plt,
    ui_edge_color,
    ui_edge_width,
    ui_layout,
    ui_node_color,
    ui_node_size,
    ui_num_instances,
    ui_rule,
    ui_show_labels,
    ui_spring_k,
):
    _num_instances = ui_num_instances.value

    _pos_graphs = [g for g in base_pyg_data if g.y.item() == 1.0][: _num_instances - 1]
    _neg_graphs = [g for g in base_pyg_data if g.y.item() == 0.0][: _num_instances - 1]

    _plot_items = []
    for _i, _g in enumerate(_pos_graphs):
        _title = (
            "Positive Class"
            if _num_instances == 1
            else f"Positive Class (Instance {_i + 1})"
        )
        _plot_items.append((_g, _title))

    for _i, _g in enumerate(_neg_graphs):
        _title = (
            "Negative Class"
            if _num_instances == 1
            else f"Negative Class (Instance {_i + 1})"
        )
        _plot_items.append((_g, _title))

    _figs = []

    for _data, _title in _plot_items:
        _fig, (_ax_mat, _ax) = plt.subplots(1, 2, figsize=(14, 6))

        _edges = _data.edge_index.t().tolist()
        _has_weights = hasattr(_data, "edge_weight") and _data.edge_weight is not None
        _weights = _data.edge_weight.tolist() if _has_weights else [1.0] * len(_edges)

        _edge_dict = {(u, v): w for (u, v), w in zip(_edges, _weights)}
        _nodes = list(range(_data.num_nodes))

        N = _data.num_nodes
        _matrix = np.zeros((N, N))
        for (u, v), w in _edge_dict.items():
            _matrix[u, v] = w

        _features = _data.x.flatten().tolist()
        for _i in range(N):
            _matrix[_i, _i] = _features[_i]

        _im = _ax_mat.imshow(_matrix, cmap="coolwarm")
        _ax_mat.set_title(f"{_title}\n(Unified Matrix view for MLP)")
        _ax_mat.set_xticks(range(N))
        _ax_mat.set_yticks(range(N))

        for _i in range(N):
            for _j in range(N):
                val = _matrix[_i, _j]
                color = "white" if abs(val) > (_matrix.max() * 0.5) else "black"
                _ax_mat.text(
                    _j,
                    _i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8,
                )

        _fig.colorbar(_im, ax=_ax_mat, fraction=0.046, pad=0.04)

        _G_layout = nx.Graph()
        _G_layout.add_nodes_from(_nodes)

        _undirected_edges = []
        _directed_edges = []
        _processed = set()

        for (u, v), w in _edge_dict.items():
            _G_layout.add_edge(u, v, weight=w)

            if (u, v) in _processed:
                continue

            if (v, u) in _edge_dict:
                if math.isclose(w, _edge_dict[(v, u)], rel_tol=1e-2, abs_tol=1e-2):
                    _undirected_edges.append((u, v))
                    _processed.add((u, v))
                    _processed.add((v, u))
                else:
                    _directed_edges.append((u, v))
            else:
                _directed_edges.append((u, v))

        _node_labels = {}
        for _i in _nodes:
            parts = []
            if "Node IDs" in ui_show_labels.value:
                parts.append(str(_i))
            if "Node Values" in ui_show_labels.value:
                parts.append(f"({_features[_i]:.2f})")
            _node_labels[_i] = "\n".join(parts)

        try:
            if ui_layout.value == "smart_components":
                _pos = {}
                _comps = sorted(
                    nx.connected_components(_G_layout), key=len, reverse=True
                )
                _offset_x = 0
                for _comp in _comps:
                    _sub_G = _G_layout.subgraph(_comp)
                    _sub_pos = nx.kamada_kawai_layout(_sub_G)
                    _xs = [p[0] for p in _sub_pos.values()]
                    _width = max(_xs) - min(_xs) if _xs else 1
                    if _width == 0:
                        _width = 1
                    for _n, (_x, _y) in _sub_pos.items():
                        _pos[_n] = np.array([_x + _offset_x, _y])
                    _offset_x += _width + 1.0

            elif ui_layout.value == "kamada_kawai":
                _pos = nx.kamada_kawai_layout(_G_layout)
            elif ui_layout.value == "planar":
                try:
                    _pos = nx.planar_layout(_G_layout)
                except nx.NetworkXException:
                    _pos = nx.spring_layout(_G_layout, seed=42)
            elif ui_layout.value == "circular":
                _pos = nx.circular_layout(_G_layout)
            elif ui_layout.value == "shell":
                _pos = nx.shell_layout(_G_layout)
            else:
                _k_val = (
                    ui_spring_k.value / (_data.num_nodes**0.5)
                    if _data.num_nodes > 0
                    else None
                )
                _pos = nx.spring_layout(_G_layout, seed=42, k=_k_val)
        except Exception:
            _k_val = (
                ui_spring_k.value / (_data.num_nodes**0.5)
                if _data.num_nodes > 0
                else None
            )
            _pos = nx.spring_layout(_G_layout, seed=42, k=_k_val)

        # DYNAMIC HUB COLOR IDENTIFICATION LOOP

        _is_v12 = ui_rule.value == TopologyRule.V12_DYN_NEIGHBORHOOD_DENSITY

        _node_colors = []
        for _i in _nodes:
            _val = _features[_i]
            _nbrs = list(_G_layout.neighbors(_i))

            # 1. condition: node feature is close to the mid value (5.0)
            _is_mid_value = abs(_val - 5.0) < 2.5

            _is_hub = False
            if _is_mid_value and len(_nbrs) > 0:
                # 2. condition: neighbors are exclusively close to 10.0 or close to 0.0
                _all_high = all(abs(_features[_v] - 10.0) < 2.0 for _v in _nbrs)
                _all_low = all(abs(_features[_v] - 0.0) < 2.0 for _v in _nbrs)
                if _all_high or _all_low:
                    _is_hub = True

            if _is_v12 and _is_hub:
                # highlight with a prominent color contrasting your dropdown selections
                _node_colors.append(
                    "gold" if ui_node_color.value != "gold" else "darkorange"
                )
            else:
                if _is_v12:
                    if abs(_val - 10.0) < 2.5:
                        _node_colors.append("royalblue")
                    elif abs(_val - 5.0) < 2.5:
                        _node_colors.append("gray")
                    else:
                        _node_colors.append("orangered")
                else:
                    _node_colors.append(ui_node_color.value)

        nx.draw_networkx_nodes(
            _G_layout,
            _pos,
            ax=_ax,
            node_color=_node_colors,
            node_size=ui_node_size.value,
        )
        nx.draw_networkx_labels(
            _G_layout,
            _pos,
            labels=_node_labels,
            ax=_ax,
            font_size=9,
            font_weight="bold",
        )

        if _undirected_edges:
            _G_un = nx.Graph()
            _G_un.add_nodes_from(_nodes)
            _G_un.add_edges_from(_undirected_edges)
            nx.draw_networkx_edges(
                _G_un,
                _pos,
                ax=_ax,
                edge_color=ui_edge_color.value,
                width=ui_edge_width.value,
            )

        if _directed_edges:
            _G_dir = nx.DiGraph()
            _G_dir.add_nodes_from(_nodes)
            _G_dir.add_edges_from(_directed_edges)
            nx.draw_networkx_edges(
                _G_dir,
                _pos,
                ax=_ax,
                edge_color=ui_edge_color.value,
                width=ui_edge_width.value,
                arrows=True,
                arrowstyle="-|>",
                arrowsize=15,
                node_size=ui_node_size.value,
                connectionstyle="arc3,rad=0.1",
            )

        if "Edge Weights" in ui_show_labels.value:
            _edge_labels_dict = {}
            for u, v in _undirected_edges:
                _edge_labels_dict[(u, v)] = f"{_edge_dict[(u, v)]:.1f}"
            for u, v in _directed_edges:
                _edge_labels_dict[(u, v)] = f"{_edge_dict[(u, v)]:.1f}"

            nx.draw_networkx_edge_labels(
                _G_layout,
                _pos,
                edge_labels=_edge_labels_dict,
                font_color="darkred",
                font_size=8,
                label_pos=0.5,
                ax=_ax,
            )

        _ax.set_title(f"{_title}\n(Graph Topology)")
        _ax.axis("off")
        _fig.tight_layout()
        _figs.append(_fig)

    display_graphs = mo.hstack(_figs, justify="space-around", wrap=True)
    display_graphs
    return


@app.cell
def _(
    CNN,
    F,
    GATConv,
    GCN,
    GINConv,
    GraphConv,
    MLP,
    PyGDataLoader,
    RNN,
    SAGEConv,
    StdDataLoader,
    Transformer,
    config,
    copy,
    global_add_pool,
    hashlib,
    json,
    mo,
    nn,
    os,
    torch,
    ui_force_retrain,
):
    class AltGCN(nn.Module):
        def __init__(self, node_dim, hidden_dims, conv_type="GINConv", dropout=0.0):
            super().__init__()
            self.layers = nn.ModuleList()
            self.norms = nn.ModuleList()
            self.conv_type = conv_type

            def make_mlp(in_d, out_d):
                return nn.Sequential(
                    nn.Linear(in_d, out_d),
                    nn.BatchNorm1d(out_d),
                    nn.ReLU(),
                    nn.Linear(out_d, out_d),
                    nn.BatchNorm1d(out_d),
                    nn.ReLU(),
                )

            def get_conv(in_dim, out_dim):
                if conv_type == "GINConv":
                    return GINConv(make_mlp(in_dim, out_dim), train_eps=True)
                elif conv_type == "SAGEConv":
                    return SAGEConv(in_dim, out_dim)
                elif conv_type == "GATConv":
                    return GATConv(in_dim, out_dim)
                elif conv_type == "GraphConv":
                    return GraphConv(in_dim, out_dim)
                raise ValueError(f"Unknown conv type: {conv_type}")

            self.layers.append(get_conv(node_dim, hidden_dims[0]))
            self.norms.append(nn.LayerNorm(hidden_dims[0]))

            for i in range(1, len(hidden_dims)):
                self.layers.append(get_conv(hidden_dims[i - 1], hidden_dims[i]))
                self.norms.append(nn.LayerNorm(hidden_dims[i]))

            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(hidden_dims[-1], 1)

        def forward(self, x, edge_index, edge_weight, batch):
            for layer, norm in zip(self.layers, self.norms):
                # route edge weights appropriately based on conv type
                if self.conv_type in ["GCNConv", "GraphConv"]:
                    x = layer(x, edge_index, edge_weight=edge_weight)
                elif self.conv_type == "GATConv":
                    x = layer(x, edge_index, edge_attr=edge_weight)
                else:
                    x = layer(
                        x, edge_index
                    )  # SAGE and GIN ignore edge weights natively

                x = norm(x)
                if self.conv_type != "GINConv":
                    x = F.relu(x)
                x = self.dropout(x)

            x = global_add_pool(x, batch)
            return self.classifier(x)

    def train_and_evaluate(
        dataset,
        _target_params,
        max_epochs,
        min_epochs,
        patience,
        lr,
        wd,
        train_split=0.50,
        val_split=0.50,
        test_size=1024,
        num_samples=1024,
        seed=42,
        model_type="gcn",
        alt_conv="GINConv",
        d=64,
        dropout=0.0,
        batch_size=32,
    ):
        dataset_len = len(dataset)
        total_expected = num_samples + test_size
        if dataset_len < total_expected:
            raise ValueError(
                f"Dataset length {dataset_len} is less than num_samples + test_size = {total_expected}."
            )

        # Slice dataset sequentially
        test_data = dataset[:test_size]
        train_val_data = dataset[test_size : test_size + num_samples]

        if model_type in ["gcn", "alt"]:
            data_checksum = float(test_data[0].x.sum() + test_data[0].edge_index.sum())
        else:
            data_checksum = float(test_data[0][0].sum())

        cache_dict = {
            "model_type": model_type,
            "target_params": _target_params,
            "max_epochs": max_epochs,
            "min_epochs": min_epochs,
            "patience": patience,
            "lr": lr,
            "wd": wd,
            "train_split": train_split,
            "val_split": val_split,
            "test_size": test_size,
            "num_samples": num_samples,
            "seed": seed,
            "alt_conv": alt_conv if model_type == "alt" else None,
            "d": d,
            "dropout": dropout,
            "batch_size": batch_size,
            "data_checksum": data_checksum,
        }

        cache_key = hashlib.sha256(
            json.dumps(cache_dict, sort_keys=True).encode()
        ).hexdigest()
        cache_dir = "data/.results_cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"nb_{cache_key}.pt")

        if not ui_force_retrain.value and os.path.exists(cache_path):
            return torch.load(cache_path, weights_only=False)

        total_split = train_split + val_split
        train_ratio = train_split / total_split

        train_size = max(1, int(num_samples * train_ratio))
        val_size = num_samples - train_size

        if val_size < 1:
            train_size = max(1, train_size - 1)
            val_size = 1

        generator = torch.Generator().manual_seed(seed)
        train_data, val_data = torch.utils.data.random_split(
            train_val_data, [train_size, val_size], generator=generator
        )

        torch.manual_seed(seed)

        if model_type in ["gcn", "alt"]:
            train_loader = PyGDataLoader(
                train_data, batch_size=batch_size, shuffle=True
            )
            val_loader = PyGDataLoader(val_data, batch_size=batch_size, shuffle=False)
            test_loader = PyGDataLoader(test_data, batch_size=batch_size, shuffle=False)
        else:
            train_loader = StdDataLoader(
                train_data, batch_size=batch_size, shuffle=True
            )
            val_loader = StdDataLoader(val_data, batch_size=batch_size, shuffle=False)
            test_loader = StdDataLoader(test_data, batch_size=batch_size, shuffle=False)

        if model_type == "gcn":
            hyperparams = config.gcn.sweep[_target_params]
            model = GCN(
                node_dim=1,
                hidden_dims=hyperparams.hidden_dims,
                learning_rate=lr,
                weight_decay=wd,
                dropout=dropout,
            )
        elif model_type == "alt":
            hyperparams = config.gcn.sweep[_target_params]
            model = AltGCN(
                node_dim=1,
                hidden_dims=hyperparams.hidden_dims,
                conv_type=alt_conv,
                dropout=dropout,
            )
        elif model_type == "mlp":
            hyperparams = config.mlp.sweep[_target_params]
            model = MLP(
                input_dim=d,
                hidden_dims=hyperparams.hidden_dims,
                learning_rate=lr,
                weight_decay=wd,
                dropout=dropout,
            )
        elif model_type == "cnn":
            hyperparams = config.cnn.sweep[_target_params]
            model = CNN(
                in_channels=1,
                hidden_dims=hyperparams.hidden_dims,
                learning_rate=lr,
                weight_decay=wd,
                dropout=dropout,
            )
        elif model_type == "rnn":
            hyperparams = config.rnn.sweep[_target_params]
            model = RNN(
                input_dim=d,
                hidden_dim=hyperparams.hidden_dim,
                num_layers=hyperparams.num_layers,
                learning_rate=lr,
                weight_decay=wd,
                dropout=dropout,
                archetype="relational",
            )
        elif model_type == "transformer":
            hyperparams = config.transformer.sweep[_target_params]
            model = Transformer(
                input_dim=d,
                n_tokens=config.transformer.n_tokens,
                d_model=hyperparams.d_model,
                n_heads=hyperparams.n_heads,
                n_layers=hyperparams.n_layers,
                dim_feedforward=hyperparams.dim_feedforward,
                learning_rate=lr,
                weight_decay=wd,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        history = {"loss": [], "val_loss": [], "val_acc": []}
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        best_val_loss = float("inf")
        best_model_state = None
        patience_counter = 0

        with mo.status.progress_bar(
            total=max_epochs,
            title=f"Training {model_type.upper()} ({num_params:,} params)",
            subtitle="Initializing...",
        ) as bar:
            for epoch in range(max_epochs):
                model.train()
                epoch_loss = 0

                for batch in train_loader:
                    optimizer.zero_grad()
                    if model_type == "gcn":
                        edge_weight = getattr(batch, "edge_weight", None)
                        logits = model(
                            batch.x, batch.edge_index, edge_weight, batch.batch
                        )
                        y_true = batch.y.float().view(-1, 1)
                    elif model_type == "alt":
                        edge_weight = getattr(batch, "edge_weight", None)
                        logits = model(
                            batch.x, batch.edge_index, edge_weight, batch.batch
                        )
                        y_true = batch.y.float().view(-1, 1)
                    else:
                        x_batch, y_batch = batch
                        logits = model(x_batch)
                        y_true = y_batch.float().view(-1, 1)

                    loss = F.binary_cross_entropy_with_logits(logits, y_true)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()

                history["loss"].append(epoch_loss / len(train_loader))

                model.eval()
                val_loss = 0
                all_preds, all_labels = [], []
                with torch.no_grad():
                    for batch in val_loader:
                        if model_type == "gcn":
                            edge_weight = getattr(batch, "edge_weight", None)
                            logits = model(
                                batch.x, batch.edge_index, edge_weight, batch.batch
                            )
                        elif model_type == "alt":
                            edge_weight = getattr(batch, "edge_weight", None)
                            logits = model(
                                batch.x, batch.edge_index, edge_weight, batch.batch
                            )
                        else:
                            logits = model(batch[0])

                        y_true = (
                            (batch.y if model_type in ["gcn", "alt"] else batch[1])
                            .float()
                            .view(-1, 1)
                        )

                        batch_val_loss = F.binary_cross_entropy_with_logits(
                            logits, y_true
                        )
                        val_loss += batch_val_loss.item()

                        preds = (torch.sigmoid(logits) > 0.5).float()
                        all_preds.append(preds)
                        all_labels.append(y_true)

                avg_val_loss = val_loss / len(val_loader)
                history["val_loss"].append(avg_val_loss)

                _all_preds_cat = torch.cat(all_preds).cpu().numpy()
                _all_labels_cat = torch.cat(all_labels).cpu().numpy()
                _acc = (_all_preds_cat == _all_labels_cat).mean()
                history["val_acc"].append(_acc)

                bar.update(
                    increment=1,
                    subtitle=f"Epoch {epoch + 1}/{max_epochs} | Val Loss: {avg_val_loss:.4f} | Val Acc: {_acc:.4f}",
                )

                min_delta = 1e-4

                if avg_val_loss < (best_val_loss - min_delta):
                    best_val_loss = avg_val_loss
                    best_model_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= patience and (epoch + 1) >= min_epochs:
                    bar.update(
                        subtitle=f"Early stopping triggered at epoch {epoch + 1}! Best Val Loss: {best_val_loss:.4f}"
                    )
                    break

        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        model.eval()
        test_preds, test_labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                if model_type == "gcn":
                    edge_weight = getattr(batch, "edge_weight", None)
                    logits = model(batch.x, batch.edge_index, edge_weight, batch.batch)
                elif model_type == "alt":
                    edge_weight = getattr(batch, "edge_weight", None)
                    logits = model(batch.x, batch.edge_index, edge_weight, batch.batch)
                else:
                    logits = model(batch[0])

                y_true = (
                    (batch.y if model_type in ["gcn", "alt"] else batch[1])
                    .float()
                    .view(-1, 1)
                )
                preds = (torch.sigmoid(logits) > 0.5).float()
                test_preds.append(preds)
                test_labels.append(y_true)

        _test_preds_cat = torch.cat(test_preds).cpu().numpy()
        _test_labels_cat = torch.cat(test_labels).cpu().numpy()
        test_acc = float((_test_preds_cat == _test_labels_cat).mean())

        results = (history, num_params, test_acc)
        torch.save(results, cache_path)
        return results

    return (train_and_evaluate,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.5 Topological Diagnostics & Profiling
    Mathematical verification of the GCN's relational inductive biases.
    * **Dirichlet Energy:** Measures feature smoothness. Lower values indicate homophily (GCNs act as low-pass filters).
    * **Degree Assortativity:** Measures if nodes connect to similar-degree nodes (1 = Assortative, -1 = Disassortative).
    """)
    return


@app.cell
def _(base_pyg_data, mo, np, nx, pd, torch, ui_noise, ui_rule):
    def compute_diagnostics(pyg_dataset):
        metrics_pos = {"energy": [], "assort": [], "density": []}
        metrics_neg = {"energy": [], "assort": [], "density": []}

        for data in pyg_dataset:
            y = int(data.y.item())

            edges = data.edge_index.t().tolist()
            G = nx.Graph()
            G.add_nodes_from(range(data.num_nodes))
            G.add_edges_from(edges)

            # 1. Degree Assortativity
            try:
                assort = nx.degree_assortativity_coefficient(G)
                if np.isnan(assort):
                    assort = 0.0  # neutral if perfectly regular
            except Exception:
                assort = 0.0

            # 2. Dirichlet Energy (Continuous Homophily)
            # E = sum_{(u,v)} (x_u - x_v)^2 / |E|
            features = data.x.flatten()
            if G.number_of_edges() > 0:
                energy = (
                    sum((features[u] - features[v]) ** 2 for u, v in G.edges())
                    / G.number_of_edges()
                )
            else:
                energy = torch.tensor(0.0)

            # 3. Graph Density
            density = nx.density(G)

            target = metrics_pos if y == 1 else metrics_neg
            target["energy"].append(energy.item())
            target["assort"].append(assort)
            target["density"].append(density)

        def agg(m_dict):
            return {
                "Dirichlet Energy (Mean)": np.mean(m_dict["energy"]),
                "Dirichlet Energy (Std)": np.std(m_dict["energy"]),
                "Assortativity (Mean)": np.mean(m_dict["assort"]),
                "Density (Mean)": np.mean(m_dict["density"]),
            }

        df = pd.DataFrame(
            [agg(metrics_pos), agg(metrics_neg)],
            index=["Positive Class (y=1)", "Negative Class (y=0)"],
        )
        return df

    diagnostic_df = compute_diagnostics(base_pyg_data)

    mo.vstack(
        [
            mo.md(
                f"**Current Rule:** `{ui_rule.value}` | **Noise:** `{ui_noise.value}`"
            ),
            mo.ui.table(diagnostic_df, selection=None),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4. Single-Run Baseline Evaluation
    """)
    return


@app.cell
def _(
    base_cnn_data,
    base_mlp_data,
    base_pyg_data,
    base_rnn_data,
    base_transformer_data,
    train_and_evaluate,
    ui_alt_conv,
    ui_batch_size,
    ui_config_cnn,
    ui_config_gcn,
    ui_config_mlp,
    ui_config_rnn,
    ui_config_transformer,
    ui_d,
    ui_dropout,
    ui_lr,
    ui_max_epochs,
    ui_min_epochs,
    ui_models,
    ui_patience,
    ui_samples,
    ui_test_size,
    ui_train_split,
    ui_val_split,
    ui_wd,
):
    baseline_results = []

    def _get_configs_and_data(_model_name):
        if _model_name == "GCN":
            return ui_config_gcn.value, base_pyg_data, "gcn"
        if _model_name == "AltGCN":
            return ui_config_gcn.value, base_pyg_data, "alt"
        if _model_name == "MLP":
            return ui_config_mlp.value, base_mlp_data, "mlp"
        if _model_name == "Transformer":
            return ui_config_transformer.value, base_transformer_data, "transformer"
        if _model_name == "RNN":
            return ui_config_rnn.value, base_rnn_data, "rnn"
        if _model_name == "CNN":
            return ui_config_cnn.value, base_cnn_data, "cnn"
        return [], None, None

    for _model_name in ui_models.value:
        _configs, _data, _m_type = _get_configs_and_data(_model_name)
        for _target_params in _configs:
            _target_params = int(_target_params)
            history, params, test_loss = train_and_evaluate(
                dataset=_data,
                _target_params=_target_params,
                max_epochs=ui_max_epochs.value,
                min_epochs=ui_min_epochs.value,
                patience=ui_patience.value,
                lr=ui_lr.value,
                wd=ui_wd.value,
                train_split=ui_train_split.value,
                val_split=ui_val_split.value,
                test_size=ui_test_size.value,
                num_samples=ui_samples.value,
                model_type=_m_type,
                alt_conv=ui_alt_conv.value,
                d=ui_d.value,
                seed=42,
                dropout=ui_dropout.value,
                batch_size=ui_batch_size.value,
            )
            baseline_results.append(
                {
                    "_model_name": _model_name,
                    "_target_params": _target_params,
                    "history": history,
                    "params": params,
                    "test_loss": test_loss,
                }
            )
    return (baseline_results,)


@app.cell
def _(baseline_results, plt, ui_alt_conv):
    num_plots = len(baseline_results)
    if num_plots == 0:
        _fig, _ax = plt.subplots()
    else:
        cols = min(3, num_plots)
        rows = (num_plots + cols - 1) // cols
        _fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))

        if num_plots == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        _colors = {
            "GCN": "purple",
            "AltGCN": "teal",
            "MLP": "gray",
            "Transformer": "blue",
            "RNN": "orange",
            "CNN": "red",
        }

        for idx, _res in enumerate(baseline_results):
            _ax = axes[idx]
            _hist = _res["history"]
            _params = _res["params"]
            _model_name = _res["_model_name"]
            _title = ui_alt_conv.value if _model_name == "AltGCN" else _model_name
            _color = _colors.get(_model_name, "black")

            _actual_epochs = len(_hist["loss"])
            _epochs_range = range(1, _actual_epochs + 1)

            _ax.plot(
                _epochs_range,
                _hist["loss"],
                marker="o",
                label="Train Loss",
                color=_color,
                alpha=0.4,
            )
            _ax.plot(
                _epochs_range,
                _hist["val_loss"],
                marker="x",
                linestyle="--",
                label="Val Loss",
                color=_color,
                alpha=0.9,
            )

            _ax.set_xlabel("Epochs")
            _ax.set_ylabel("BCE Loss", color=_color)

            _ax_twin = _ax.twinx()
            _ax_twin.plot(
                _epochs_range,
                _hist["val_acc"],
                marker="s",
                label="Val Acc",
                color="green",
            )
            _ax_twin.set_ylabel("Validation Accuracy")
            _ax_twin.set_ylim(0, 1.05)

            _ax.set_title(
                f"{_title} ({_params:,} Params)\nTarget: {_res['_target_params']} | Stopped at {_actual_epochs} Ep"
            )

        for idx in range(num_plots, len(axes)):
            axes[idx].axis("off")

        plt.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ### 5. Data Efficiency (Sample Size Sweep)
    """)
    return


@app.cell
def _(
    generate_gcn_dataset,
    mo,
    np,
    train_and_evaluate,
    translate_cnn_dataset,
    translate_gcn_dataset,
    translate_mlp_example_dataset,
    translate_rnn_dataset,
    translate_transformer_dataset,
    ui_alt_conv,
    ui_batch_size,
    ui_config_cnn,
    ui_config_gcn,
    ui_config_mlp,
    ui_config_rnn,
    ui_config_transformer,
    ui_d,
    ui_dropout,
    ui_edge_dropout,
    ui_edge_rewire,
    ui_lr,
    ui_max_epochs,
    ui_min_epochs,
    ui_models,
    ui_noise,
    ui_patience,
    ui_rule,
    ui_seeds,
    ui_test_size,
    ui_train_split,
    ui_val_split,
    ui_wd,
):
    size_sweep_vals = [32, 64, 128, 256, 512, 1024, 2048, 4096]
    max_sweep_samples = max(size_sweep_vals)

    def _get_configs(_model_name):
        if _model_name == "GCN":
            return ui_config_gcn.value, "gcn"
        if _model_name == "AltGCN":
            return ui_config_gcn.value, "alt"
        if _model_name == "MLP":
            return ui_config_mlp.value, "mlp"
        if _model_name == "Transformer":
            return ui_config_transformer.value, "transformer"
        if _model_name == "RNN":
            return ui_config_rnn.value, "rnn"
        if _model_name == "CNN":
            return ui_config_cnn.value, "cnn"
        return [], None

    _total_models = (
        len(size_sweep_vals)
        * ui_seeds.value
        * sum(len(_get_configs(m)[0]) for m in ui_models.value)
    )
    _models_done = 0

    de_results = {}

    with mo.status.progress_bar(
        total=_total_models, title="Data Efficiency Sweep", subtitle="0 models trained"
    ) as _main_bar:
        for _model_name in ui_models.value:
            de_results[_model_name] = {"mean_acc": [], "std_acc": []}
            _configs, _m_type = _get_configs(_model_name)
            _target_params = int(_configs[-1]) if _configs else 0

            for _s in size_sweep_vals:
                _seed_accs = []
                for _seed_idx in range(ui_seeds.value):
                    _curr_seed = 42 + _seed_idx
                    generate_gcn_dataset(
                        rule=ui_rule.value,
                        num_samples=max_sweep_samples + ui_test_size.value,
                        save_path=f"data/_tmp_s_{_curr_seed}.pt",
                        noise_std=ui_noise.value,
                        edge_dropout_prob=ui_edge_dropout.value,
                        edge_rewire_prob=ui_edge_rewire.value,
                        d=ui_d.value,
                        seed=_curr_seed,
                    )

                    if _m_type in ["gcn", "alt"]:
                        _data = translate_gcn_dataset(
                            f"data/_tmp_s_{_curr_seed}.pt",
                            f"data/_t_pyg_{_curr_seed}.pt",
                        )
                    elif _m_type == "mlp":
                        _data = translate_mlp_example_dataset(
                            f"data/_tmp_s_{_curr_seed}.pt",
                            f"data/_t_mlp_{_curr_seed}.pt",
                        )
                    elif _m_type == "cnn":
                        _data = translate_cnn_dataset(
                            f"data/_tmp_s_{_curr_seed}.pt",
                            f"data/_t_cnn_{_curr_seed}.pt",
                        )
                    elif _m_type == "rnn":
                        _data = translate_rnn_dataset(
                            f"data/_tmp_s_{_curr_seed}.pt",
                            f"data/_t_rnn_{_curr_seed}.pt",
                        )
                    elif _m_type == "transformer":
                        _data = translate_transformer_dataset(
                            f"data/_tmp_s_{_curr_seed}.pt",
                            f"data/_t_transformer_{_curr_seed}.pt",
                        )

                    _, _, _test_acc = train_and_evaluate(
                        dataset=_data,
                        _target_params=_target_params,
                        max_epochs=ui_max_epochs.value,
                        min_epochs=ui_min_epochs.value,
                        patience=ui_patience.value,
                        lr=ui_lr.value,
                        wd=ui_wd.value,
                        train_split=ui_train_split.value,
                        val_split=ui_val_split.value,
                        test_size=ui_test_size.value,
                        num_samples=_s,
                        model_type=_m_type,
                        alt_conv=ui_alt_conv.value,
                        d=ui_d.value,
                        seed=42,
                        dropout=ui_dropout.value,
                        batch_size=ui_batch_size.value,
                    )
                    _seed_accs.append(_test_acc)
                    _models_done += 1
                    _main_bar.update(
                        increment=1,
                        subtitle=f"{_models_done}/{_total_models} models trained",
                    )
                de_results[_model_name]["mean_acc"].append(np.mean(_seed_accs))
                de_results[_model_name]["std_acc"].append(np.std(_seed_accs))
    return de_results, size_sweep_vals


@app.cell
def _(de_results, np, plt, size_sweep_vals, ui_alt_conv):
    _fig, _ax1 = plt.subplots(figsize=(10, 6))

    _colors = {
        "GCN": "purple",
        "AltGCN": "teal",
        "MLP": "gray",
        "Transformer": "blue",
        "RNN": "orange",
        "CNN": "red",
    }

    for _model_name, _res in de_results.items():
        _x = np.array(size_sweep_vals)
        _mean = np.array(_res["mean_acc"])
        _std = np.array(_res["std_acc"])
        _title = ui_alt_conv.value if _model_name == "AltGCN" else _model_name
        _color = _colors.get(_model_name, "black")

        _ax1.plot(_x, _mean, marker="o", color=_color, label=_title)
        _ax1.fill_between(
            _x,
            np.clip(_mean - _std, 0.0, 1.0),
            np.clip(_mean + _std, 0.0, 1.0),
            color=_color,
            alpha=0.2,
        )

    _ax1.set_title("Data Efficiency: Accuracy")
    _ax1.set_xlabel("Sample Size")
    _ax1.set_ylabel("Test Accuracy")
    _ax1.set_ylim(0, 1.05)
    _ax1.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random")
    _ax1.legend()
    _ax1.grid(True, alpha=0.3)

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ### 6. Expressivity (Parameter Sweep)
    """)
    return


@app.cell
def _(
    base_cnn_data,
    base_mlp_data,
    base_pyg_data,
    base_rnn_data,
    base_transformer_data,
    mo,
    np,
    train_and_evaluate,
    ui_alt_conv,
    ui_batch_size,
    ui_config_cnn,
    ui_config_gcn,
    ui_config_mlp,
    ui_config_rnn,
    ui_config_transformer,
    ui_d,
    ui_dropout,
    ui_lr,
    ui_max_epochs,
    ui_min_epochs,
    ui_models,
    ui_patience,
    ui_samples,
    ui_seeds,
    ui_test_size,
    ui_train_split,
    ui_val_split,
    ui_wd,
):
    expressivity_results = {}

    def _get_configs_and_data(_model_name):
        if _model_name == "GCN":
            return ui_config_gcn.value, base_pyg_data, "gcn"
        if _model_name == "AltGCN":
            return ui_config_gcn.value, base_pyg_data, "alt"
        if _model_name == "MLP":
            return ui_config_mlp.value, base_mlp_data, "mlp"
        if _model_name == "Transformer":
            return ui_config_transformer.value, base_transformer_data, "transformer"
        if _model_name == "RNN":
            return ui_config_rnn.value, base_rnn_data, "rnn"
        if _model_name == "CNN":
            return ui_config_cnn.value, base_cnn_data, "cnn"
        return [], None, None

    _total_models = (
        sum(len(_get_configs_and_data(m)[0]) for m in ui_models.value) * ui_seeds.value
    )
    _models_done = 0

    with mo.status.progress_bar(
        total=_total_models, title="Expressivity Sweep", subtitle="0 models trained"
    ) as _main_bar:
        for _model_name in ui_models.value:
            _configs, _data, _m_type = _get_configs_and_data(_model_name)
            expressivity_results[_model_name] = {
                "_configs": [],
                "mean_acc": [],
                "std_acc": [],
            }

            for _target_params in _configs:
                _target_params = int(_target_params)
                _seed_accs = []
                for seed_idx in range(ui_seeds.value):
                    _, _, test_acc = train_and_evaluate(
                        dataset=_data,
                        _target_params=_target_params,
                        max_epochs=ui_max_epochs.value,
                        min_epochs=ui_min_epochs.value,
                        patience=ui_patience.value,
                        lr=ui_lr.value,
                        wd=ui_wd.value,
                        train_split=ui_train_split.value,
                        val_split=ui_val_split.value,
                        test_size=ui_test_size.value,
                        num_samples=ui_samples.value,
                        model_type=_m_type,
                        alt_conv=ui_alt_conv.value,
                        d=ui_d.value,
                        seed=42 + seed_idx,
                        dropout=ui_dropout.value,
                        batch_size=ui_batch_size.value,
                    )
                    _seed_accs.append(test_acc)
                    _models_done += 1
                    _main_bar.update(
                        increment=1,
                        subtitle=f"{_models_done}/{_total_models} models trained",
                    )

                expressivity_results[_model_name]["_configs"].append(_params)
                expressivity_results[_model_name]["mean_acc"].append(
                    np.mean(_seed_accs)
                )
                expressivity_results[_model_name]["std_acc"].append(np.std(_seed_accs))
    return (expressivity_results,)


@app.cell
def _(expressivity_results, np, plt, ui_alt_conv):
    _fig, _ax = plt.subplots(figsize=(10, 6))

    _colors = {
        "GCN": "purple",
        "AltGCN": "teal",
        "MLP": "gray",
        "Transformer": "blue",
        "RNN": "orange",
        "CNN": "red",
    }

    for _model_name, _res in expressivity_results.items():
        _x = np.array(_res["_configs"])
        _mean = np.array(_res["mean_acc"])
        _std = np.array(_res["std_acc"])
        _title = ui_alt_conv.value if _model_name == "AltGCN" else _model_name
        _color = _colors.get(_model_name, "black")

        _sort_idx = np.argsort(_x)
        _x = _x[_sort_idx]
        _mean = _mean[_sort_idx]
        _std = _std[_sort_idx]

        _ax.plot(_x, _mean, marker="o", color=_color, label=_title)
        _ax.fill_between(
            _x,
            np.clip(_mean - _std, 0.0, 1.0),
            np.clip(_mean + _std, 0.0, 1.0),
            color=_color,
            alpha=0.2,
        )

    _ax.set_title("Expressivity Sweep: Accuracy vs. Target Params")
    _ax.set_xlabel("Target Parameters")
    _ax.set_ylabel("Test Accuracy")
    _ax.set_ylim(0, 1.05)
    _ax.set_xscale("log")
    _ax.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random Baseline")

    _ax.legend()
    _ax.grid(True, alpha=0.3)

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ### 7. Robustness (Feature Noise Sweep)
    """)
    return


@app.cell
def _(
    generate_gcn_dataset,
    mo,
    np,
    train_and_evaluate,
    translate_cnn_dataset,
    translate_gcn_dataset,
    translate_mlp_example_dataset,
    translate_rnn_dataset,
    translate_transformer_dataset,
    ui_alt_conv,
    ui_batch_size,
    ui_config_cnn,
    ui_config_gcn,
    ui_config_mlp,
    ui_config_rnn,
    ui_config_transformer,
    ui_d,
    ui_dropout,
    ui_edge_dropout,
    ui_edge_rewire,
    ui_lr,
    ui_max_epochs,
    ui_min_epochs,
    ui_models,
    ui_patience,
    ui_rule,
    ui_samples,
    ui_seeds,
    ui_test_size,
    ui_train_split,
    ui_val_split,
    ui_wd,
):
    noise_sweep_vals = [0.0, 0.2, 0.5, 1.0, 2.0]

    def _get_configs(_model_name):
        if _model_name == "GCN":
            return ui_config_gcn.value, "gcn"
        if _model_name == "AltGCN":
            return ui_config_gcn.value, "alt"
        if _model_name == "MLP":
            return ui_config_mlp.value, "mlp"
        if _model_name == "Transformer":
            return ui_config_transformer.value, "transformer"
        if _model_name == "RNN":
            return ui_config_rnn.value, "rnn"
        if _model_name == "CNN":
            return ui_config_cnn.value, "cnn"
        return [], None

    _total_models = (
        len(noise_sweep_vals)
        * ui_seeds.value
        * sum(len(_get_configs(m)[0]) for m in ui_models.value)
    )
    _models_done = 0

    noise_results = {}

    with mo.status.progress_bar(
        total=_total_models, title="Robustness Sweep", subtitle="0 models trained"
    ) as _main_bar:
        for _model_name in ui_models.value:
            noise_results[_model_name] = {"mean_acc": [], "std_acc": []}
            _configs, _m_type = _get_configs(_model_name)
            _target_params = int(_configs[-1]) if _configs else 0

            for _n_val in noise_sweep_vals:
                _seed_accs = []
                for _seed_idx in range(ui_seeds.value):
                    _curr_seed = 42 + _seed_idx
                    generate_gcn_dataset(
                        rule=ui_rule.value,
                        num_samples=ui_samples.value + ui_test_size.value,
                        save_path=f"data/_tmp_n_{_curr_seed}.pt",
                        noise_std=_n_val,
                        edge_dropout_prob=ui_edge_dropout.value,
                        edge_rewire_prob=ui_edge_rewire.value,
                        d=ui_d.value,
                        seed=_curr_seed,
                    )

                    if _m_type in ["gcn", "alt"]:
                        _data = translate_gcn_dataset(
                            f"data/_tmp_n_{_curr_seed}.pt",
                            f"data/_t_pyg_n_{_curr_seed}.pt",
                        )
                    elif _m_type == "mlp":
                        _data = translate_mlp_example_dataset(
                            f"data/_tmp_n_{_curr_seed}.pt",
                            f"data/_t_mlp_n_{_curr_seed}.pt",
                        )
                    elif _m_type == "cnn":
                        _data = translate_cnn_dataset(
                            f"data/_tmp_n_{_curr_seed}.pt",
                            f"data/_t_cnn_n_{_curr_seed}.pt",
                        )
                    elif _m_type == "rnn":
                        _data = translate_rnn_dataset(
                            f"data/_tmp_n_{_curr_seed}.pt",
                            f"data/_t_rnn_n_{_curr_seed}.pt",
                        )
                    elif _m_type == "transformer":
                        _data = translate_transformer_dataset(
                            f"data/_tmp_n_{_curr_seed}.pt",
                            f"data/_t_transformer_n_{_curr_seed}.pt",
                        )

                    _, _, _test_acc = train_and_evaluate(
                        dataset=_data,
                        _target_params=_target_params,
                        max_epochs=ui_max_epochs.value,
                        min_epochs=ui_min_epochs.value,
                        patience=ui_patience.value,
                        lr=ui_lr.value,
                        wd=ui_wd.value,
                        train_split=ui_train_split.value,
                        val_split=ui_val_split.value,
                        test_size=ui_test_size.value,
                        num_samples=ui_samples.value,
                        model_type=_m_type,
                        alt_conv=ui_alt_conv.value,
                        d=ui_d.value,
                        seed=_curr_seed,
                        dropout=ui_dropout.value,
                        batch_size=ui_batch_size.value,
                    )
                    _seed_accs.append(_test_acc)
                    _models_done += 1
                    _main_bar.update(
                        increment=1,
                        subtitle=f"{_models_done}/{_total_models} models trained",
                    )
                noise_results[_model_name]["mean_acc"].append(np.mean(_seed_accs))
                noise_results[_model_name]["std_acc"].append(np.std(_seed_accs))
    return noise_results, noise_sweep_vals


@app.cell
def _(noise_results, noise_sweep_vals, np, plt, ui_alt_conv):
    _fig, _ax1 = plt.subplots(figsize=(8, 4))

    _colors = {
        "GCN": "purple",
        "AltGCN": "teal",
        "MLP": "gray",
        "Transformer": "blue",
        "RNN": "orange",
        "CNN": "red",
    }

    for _model_name, _res in noise_results.items():
        _x = np.array(noise_sweep_vals)
        _mean = np.array(_res["mean_acc"])
        _std = np.array(_res["std_acc"])
        _title = ui_alt_conv.value if _model_name == "AltGCN" else _model_name
        _color = _colors.get(_model_name, "black")

        _ax1.plot(_x, _mean, marker="o", color=_color, label=_title)
        _ax1.fill_between(
            _x,
            np.clip(_mean - _std, 0.0, 1.0),
            np.clip(_mean + _std, 0.0, 1.0),
            color=_color,
            alpha=0.2,
        )

    _ax1.set_title("Robustness: Accuracy")
    _ax1.set_xlabel("Noise Std")
    _ax1.set_ylabel("Test Accuracy")
    _ax1.set_ylim(0.0, 1.05)
    _ax1.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random")
    _ax1.legend()
    _ax1.grid(True, alpha=0.3)

    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 7.5 Topological Robustness Sweep

    A sweep over edge dropout and edge rewiring probabilities to demonstrate the threshold at which the GCN's structural assumptions fail.
    """)
    return


@app.cell
def _(
    generate_gcn_dataset,
    mo,
    np,
    train_and_evaluate,
    translate_cnn_dataset,
    translate_gcn_dataset,
    translate_mlp_example_dataset,
    translate_rnn_dataset,
    translate_transformer_dataset,
    ui_alt_conv,
    ui_batch_size,
    ui_config_cnn,
    ui_config_gcn,
    ui_config_mlp,
    ui_config_rnn,
    ui_config_transformer,
    ui_d,
    ui_dropout,
    ui_lr,
    ui_max_epochs,
    ui_min_epochs,
    ui_models,
    ui_noise,
    ui_patience,
    ui_rule,
    ui_samples,
    ui_seeds,
    ui_test_size,
    ui_train_split,
    ui_val_split,
    ui_wd,
):
    topo_sweep_vals = [0.0, 0.01, 0.02, 0.05, 0.1]

    def _get_configs(_model_name):
        if _model_name == "GCN":
            return ui_config_gcn.value, "gcn"
        if _model_name == "AltGCN":
            return ui_config_gcn.value, "alt"
        if _model_name == "MLP":
            return ui_config_mlp.value, "mlp"
        if _model_name == "Transformer":
            return ui_config_transformer.value, "transformer"
        if _model_name == "RNN":
            return ui_config_rnn.value, "rnn"
        if _model_name == "CNN":
            return ui_config_cnn.value, "cnn"
        return [], None

    _total_models = (
        len(topo_sweep_vals)
        * 2
        * ui_seeds.value
        * sum(len(_get_configs(m)[0]) for m in ui_models.value)
    )

    drop_results = {}
    rewire_results = {}

    with mo.status.progress_bar(
        total=_total_models, title="Topological Sweep", subtitle="0 models trained"
    ) as _main_bar:
        # 1. Dropout Sweep
        for _model_name in ui_models.value:
            drop_results[_model_name] = {"mean_acc": [], "std_acc": []}
            rewire_results[_model_name] = {"mean_acc": [], "std_acc": []}
            _configs, _m_type = _get_configs(_model_name)
            _target_params = int(_configs[-1]) if _configs else 0

            for _t_val in topo_sweep_vals:
                _seed_accs = []
                for _seed_idx in range(ui_seeds.value):
                    _curr_seed = 42 + _seed_idx
                    generate_gcn_dataset(
                        rule=ui_rule.value,
                        num_samples=ui_samples.value + ui_test_size.value,
                        save_path="data/_tmp_topo_d.pt",
                        noise_std=ui_noise.value,
                        edge_dropout_prob=_t_val,
                        edge_rewire_prob=0.0,
                        d=ui_d.value,
                        seed=_curr_seed,
                    )

                    if _m_type in ["gcn", "alt"]:
                        _data = translate_gcn_dataset(
                            "data/_tmp_topo_d.pt", "data/_t_topo_d.pt"
                        )
                    elif _m_type == "mlp":
                        _data = translate_mlp_example_dataset(
                            "data/_tmp_topo_d.pt", "data/_t_topo_mlp_d.pt"
                        )
                    elif _m_type == "cnn":
                        _data = translate_cnn_dataset(
                            "data/_tmp_topo_d.pt", "data/_t_topo_cnn_d.pt"
                        )
                    elif _m_type == "rnn":
                        _data = translate_rnn_dataset(
                            "data/_tmp_topo_d.pt", "data/_t_topo_rnn_d.pt"
                        )
                    elif _m_type == "transformer":
                        _data = translate_transformer_dataset(
                            "data/_tmp_topo_d.pt", "data/_t_topo_transformer_d.pt"
                        )

                    _, _, _test_acc = train_and_evaluate(
                        dataset=_data,
                        _target_params=_target_params,
                        max_epochs=ui_max_epochs.value,
                        min_epochs=ui_min_epochs.value,
                        patience=ui_patience.value,
                        lr=ui_lr.value,
                        wd=ui_wd.value,
                        train_split=ui_train_split.value,
                        val_split=ui_val_split.value,
                        test_size=ui_test_size.value,
                        num_samples=ui_samples.value,
                        model_type=_m_type,
                        alt_conv=ui_alt_conv.value,
                        d=ui_d.value,
                        seed=_curr_seed,
                        dropout=ui_dropout.value,
                        batch_size=ui_batch_size.value,
                    )
                    _seed_accs.append(_test_acc)
                    _main_bar.update(1)
                drop_results[_model_name]["mean_acc"].append(np.mean(_seed_accs))
                drop_results[_model_name]["std_acc"].append(np.std(_seed_accs))

        # 2. Rewire Sweep
        for _model_name in ui_models.value:
            _configs, _m_type = _get_configs(_model_name)
            _target_params = int(_configs[-1]) if _configs else 0

            for _t_val in topo_sweep_vals:
                _seed_accs = []
                for _seed_idx in range(ui_seeds.value):
                    _curr_seed = 42 + _seed_idx
                    generate_gcn_dataset(
                        rule=ui_rule.value,
                        num_samples=ui_samples.value + ui_test_size.value,
                        save_path="data/_tmp_topo_r.pt",
                        noise_std=ui_noise.value,
                        edge_dropout_prob=0.0,
                        edge_rewire_prob=_t_val,
                        d=ui_d.value,
                        seed=_curr_seed,
                    )

                    if _m_type in ["gcn", "alt"]:
                        _data = translate_gcn_dataset(
                            "data/_tmp_topo_r.pt", "data/_t_topo_r.pt"
                        )
                    elif _m_type == "mlp":
                        _data = translate_mlp_example_dataset(
                            "data/_tmp_topo_r.pt", "data/_t_topo_mlp_r.pt"
                        )
                    elif _m_type == "cnn":
                        _data = translate_cnn_dataset(
                            "data/_tmp_topo_r.pt", "data/_t_topo_cnn_r.pt"
                        )
                    elif _m_type == "rnn":
                        _data = translate_rnn_dataset(
                            "data/_tmp_topo_r.pt", "data/_t_topo_rnn_r.pt"
                        )
                    elif _m_type == "transformer":
                        _data = translate_transformer_dataset(
                            "data/_tmp_topo_r.pt", "data/_t_topo_transformer_r.pt"
                        )

                    _, _, _test_acc = train_and_evaluate(
                        dataset=_data,
                        _target_params=_target_params,
                        max_epochs=ui_max_epochs.value,
                        min_epochs=ui_min_epochs.value,
                        patience=ui_patience.value,
                        lr=ui_lr.value,
                        wd=ui_wd.value,
                        train_split=ui_train_split.value,
                        val_split=ui_val_split.value,
                        test_size=ui_test_size.value,
                        num_samples=ui_samples.value,
                        model_type=_m_type,
                        alt_conv=ui_alt_conv.value,
                        d=ui_d.value,
                        seed=_curr_seed,
                        dropout=ui_dropout.value,
                        batch_size=ui_batch_size.value,
                    )
                    _seed_accs.append(_test_acc)
                    _main_bar.update(1)
                rewire_results[_model_name]["mean_acc"].append(np.mean(_seed_accs))
                rewire_results[_model_name]["std_acc"].append(np.std(_seed_accs))
    return drop_results, rewire_results, topo_sweep_vals


@app.cell
def _(drop_results, np, plt, rewire_results, topo_sweep_vals, ui_alt_conv):
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(14, 5))
    _x = np.array(topo_sweep_vals)

    _colors = {
        "GCN": "purple",
        "AltGCN": "teal",
        "MLP": "gray",
        "Transformer": "blue",
        "RNN": "orange",
        "CNN": "red",
    }

    for _model_name, _res in drop_results.items():
        _mean = np.array(_res["mean_acc"])
        _std = np.array(_res["std_acc"])
        _title = ui_alt_conv.value if _model_name == "AltGCN" else _model_name
        _color = _colors.get(_model_name, "black")
        _ax1.plot(_x, _mean, marker="o", color=_color, label=_title)
        _ax1.fill_between(
            _x,
            np.clip(_mean - _std, 0.0, 1.0),
            np.clip(_mean + _std, 0.0, 1.0),
            color=_color,
            alpha=0.2,
        )

    _ax1.set_title("Robustness: Edge Dropout")
    _ax1.set_xlabel("Dropout Prob")
    _ax1.set_ylabel("Test Accuracy")
    _ax1.set_ylim(0.0, 1.05)
    _ax1.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random")
    _ax1.legend()
    _ax1.grid(True, alpha=0.3)

    for _model_name, _res in rewire_results.items():
        _mean = np.array(_res["mean_acc"])
        _std = np.array(_res["std_acc"])
        _title = ui_alt_conv.value if _model_name == "AltGCN" else _model_name
        _color = _colors.get(_model_name, "black")
        _ax2.plot(_x, _mean, marker="o", color=_color, label=_title)
        _ax2.fill_between(
            _x,
            np.clip(_mean - _std, 0.0, 1.0),
            np.clip(_mean + _std, 0.0, 1.0),
            color=_color,
            alpha=0.2,
        )

    _ax2.set_title("Robustness: Edge Rewiring")
    _ax2.set_xlabel("Rewiring Prob")
    _ax2.set_ylim(0.0, 1.05)
    _ax2.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random")
    _ax2.legend()
    _ax2.grid(True, alpha=0.3)

    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 8. Optimization Basins: Learning Rate vs. Weight Decay

    A 2D sweep to visualize the optimization landscape and prove that architectural failures are due to inductive biases, not merely untuned hyperparameters.
    """)
    return


@app.cell
def _(
    generate_gcn_dataset,
    mo,
    np,
    train_and_evaluate,
    translate_gcn_dataset,
    translate_mlp_example_dataset,
    ui_alt_conv,
    ui_batch_size,
    ui_config_gcn,
    ui_config_mlp,
    ui_d,
    ui_dropout,
    ui_edge_dropout,
    ui_edge_rewire,
    ui_max_epochs,
    ui_min_epochs,
    ui_noise,
    ui_patience,
    ui_rule,
    ui_samples,
    ui_test_size,
    ui_train_split,
    ui_val_split,
):
    sweep_lrs = [0.01, 0.005, 0.001, 0.0005]
    sweep_wds = [0.01, 0.001, 0.0001, 0.00001]

    lr_labels = [
        "1e-2",
        "5e-3",
        "1e-3",
        "5e-4",
    ]
    wd_labels = ["1e-2", "1e-3", "1e-4", "1e-5"]

    hm_gcn_opt = np.zeros((len(sweep_wds), len(sweep_lrs)))
    hm_alt_opt = np.zeros((len(sweep_wds), len(sweep_lrs)))
    hm_mlp_opt = np.zeros((len(sweep_wds), len(sweep_lrs)))

    _total_models = len(sweep_wds) * len(sweep_lrs) * 3
    _models_done = 0

    with mo.status.progress_bar(
        total=_total_models,
        title="Optimization Basin Sweep",
        subtitle="0 models trained",
    ) as _main_bar:
        generate_gcn_dataset(
            rule=ui_rule.value,
            num_samples=ui_samples.value + ui_test_size.value,
            save_path="data/_tmp_opt.pt",
            noise_std=ui_noise.value,
            edge_dropout_prob=ui_edge_dropout.value,
            edge_rewire_prob=ui_edge_rewire.value,
            d=ui_d.value,
            seed=42,
        )
        _pyg_data = translate_gcn_dataset("data/_tmp_opt.pt", "data/_opt_pyg.pt")
        _mlp_data = translate_mlp_example_dataset(
            "data/_tmp_opt.pt", "data/_opt_mlp.pt"
        )

        _target_params_gcn = int(ui_config_gcn.value[-1]) if ui_config_gcn.value else 0
        _target_params_mlp = int(ui_config_mlp.value[-1]) if ui_config_mlp.value else 0

        for _i, _wd in enumerate(sweep_wds):
            for _j, _lr in enumerate(sweep_lrs):
                _hgcn, _params_gcn, _test_gcn = train_and_evaluate(
                    _pyg_data,
                    _target_params=_target_params_gcn,
                    max_epochs=ui_max_epochs.value,
                    min_epochs=ui_min_epochs.value,
                    patience=ui_patience.value,
                    lr=_lr,
                    wd=_wd,
                    train_split=ui_train_split.value,
                    val_split=ui_val_split.value,
                    test_size=ui_test_size.value,
                    num_samples=ui_samples.value,
                    model_type="gcn",
                    seed=42,
                    dropout=ui_dropout.value,
                    batch_size=ui_batch_size.value,
                )
                _models_done += 1
                _main_bar.update(
                    increment=1,
                    subtitle=f"{_models_done}/{_total_models} models trained",
                )

                _halt, _params_alt, _test_alt = train_and_evaluate(
                    _pyg_data,
                    _target_params=_target_params_gcn,
                    max_epochs=ui_max_epochs.value,
                    min_epochs=ui_min_epochs.value,
                    patience=ui_patience.value,
                    lr=_lr,
                    wd=_wd,
                    train_split=ui_train_split.value,
                    val_split=ui_val_split.value,
                    test_size=ui_test_size.value,
                    num_samples=ui_samples.value,
                    model_type="alt",
                    alt_conv=ui_alt_conv.value,
                    seed=42,
                    dropout=ui_dropout.value,
                    batch_size=ui_batch_size.value,
                )
                _models_done += 1
                _main_bar.update(
                    increment=1,
                    subtitle=f"{_models_done}/{_total_models} models trained",
                )

                _hmlp, _params_mlp, _test_mlp = train_and_evaluate(
                    _mlp_data,
                    _target_params=_target_params_mlp,
                    max_epochs=ui_max_epochs.value,
                    min_epochs=ui_min_epochs.value,
                    patience=ui_patience.value,
                    lr=_lr,
                    wd=_wd,
                    train_split=ui_train_split.value,
                    val_split=ui_val_split.value,
                    test_size=ui_test_size.value,
                    num_samples=ui_samples.value,
                    model_type="mlp",
                    d=ui_d.value,
                    seed=42,
                    dropout=ui_dropout.value,
                    batch_size=ui_batch_size.value,
                )
                _models_done += 1
                _main_bar.update(
                    increment=1,
                    subtitle=f"{_models_done}/{_total_models} models trained",
                )

                hm_gcn_opt[_i, _j] = _test_gcn
                hm_alt_opt[_i, _j] = _test_alt
                hm_mlp_opt[_i, _j] = _test_mlp
    return (
        hm_alt_opt,
        hm_gcn_opt,
        hm_mlp_opt,
        lr_labels,
        sweep_lrs,
        sweep_wds,
        wd_labels,
    )


@app.cell
def _(
    hm_alt_opt,
    hm_gcn_opt,
    hm_mlp_opt,
    lr_labels,
    np,
    plt,
    sweep_lrs,
    sweep_wds,
    ui_alt_conv,
    wd_labels,
):
    _fig, _axes = plt.subplots(1, 3, figsize=(18, 5))

    _titles = ["GCN", ui_alt_conv.value, "MLP"]
    _matrices = [hm_gcn_opt, hm_alt_opt, hm_mlp_opt]
    _cmaps = ["Purples", "GnBu", "Greys"]

    for _ax, _matrix, _title, _cmap in zip(_axes, _matrices, _titles, _cmaps):
        _im = _ax.imshow(_matrix, cmap=_cmap, origin="lower", vmin=0.4, vmax=1.0)

        _ax.set_xticks(np.arange(len(sweep_lrs)))
        _ax.set_yticks(np.arange(len(sweep_wds)))
        _ax.set_xticklabels(lr_labels)
        _ax.set_yticklabels(wd_labels)

        _ax.set_xlabel("Learning Rate")
        _ax.set_ylabel("Weight Decay")
        _ax.set_title(f"{_title} Optimization Basin")

        for _i in range(len(sweep_wds)):
            for _j in range(len(sweep_lrs)):
                _text_color = "white" if _matrix[_i, _j] > 0.75 else "black"
                _ax.text(
                    _j,
                    _i,
                    f"{_matrix[_i, _j]:.2f}",
                    ha="center",
                    va="center",
                    color=_text_color,
                    fontweight="bold",
                    fontsize=10,
                )

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ### 9. Multi-Rule Custom Sweep Matrix
    """)
    return


@app.cell
def _(TopologyRule, mo):
    ui_sweep_rules = mo.ui.multiselect(
        options={r.value: r for r in TopologyRule},
        value=[],
        label="Select Rules to include in the Sweep Matrix:",
    )
    ui_sweep_rules
    return (ui_sweep_rules,)


@app.cell
def _(
    generate_gcn_dataset,
    mo,
    np,
    train_and_evaluate,
    translate_cnn_dataset,
    translate_gcn_dataset,
    translate_mlp_example_dataset,
    translate_rnn_dataset,
    translate_transformer_dataset,
    ui_alt_conv,
    ui_batch_size,
    ui_config_cnn,
    ui_config_gcn,
    ui_config_mlp,
    ui_config_rnn,
    ui_config_transformer,
    ui_d,
    ui_dropout,
    ui_edge_dropout,
    ui_edge_rewire,
    ui_lr,
    ui_max_epochs,
    ui_min_epochs,
    ui_models,
    ui_noise,
    ui_patience,
    ui_samples,
    ui_seeds,
    ui_sweep_rules,
    ui_test_size,
    ui_train_split,
    ui_val_split,
    ui_wd,
):
    def _get_configs(_model_name):
        if _model_name == "GCN":
            return ui_config_gcn.value, "gcn"
        if _model_name == "AltGCN":
            return ui_config_gcn.value, "alt"
        if _model_name == "MLP":
            return ui_config_mlp.value, "mlp"
        if _model_name == "Transformer":
            return ui_config_transformer.value, "transformer"
        if _model_name == "RNN":
            return ui_config_rnn.value, "rnn"
        if _model_name == "CNN":
            return ui_config_cnn.value, "cnn"
        return [], None

    _total_models = (
        len(ui_sweep_rules.value)
        * ui_seeds.value
        * sum(len(_get_configs(m)[0]) for m in ui_models.value)
        if ui_sweep_rules.value
        else 0
    )
    _models_done = 0

    rule_results = {}

    with mo.status.progress_bar(
        total=_total_models, title="Topology Rules Sweep", subtitle="0 models trained"
    ) as _main_bar:
        if ui_sweep_rules.value:
            for _model_name in ui_models.value:
                rule_results[_model_name] = {"mean_acc": {}, "std_acc": {}}
                _configs, _m_type = _get_configs(_model_name)
                _target_params = int(_configs[-1]) if _configs else 0

                for _rule in ui_sweep_rules.value:
                    _seed_accs = []
                    for _seed_idx in range(ui_seeds.value):
                        _curr_seed = 42 + _seed_idx
                        generate_gcn_dataset(
                            rule=_rule,
                            num_samples=ui_samples.value + ui_test_size.value,
                            save_path="data/_tmp_v_raw.pt",
                            noise_std=ui_noise.value,
                            edge_dropout_prob=ui_edge_dropout.value,
                            edge_rewire_prob=ui_edge_rewire.value,
                            d=ui_d.value,
                            seed=_curr_seed,
                        )

                        if _m_type in ["gcn", "alt"]:
                            _data = translate_gcn_dataset(
                                "data/_tmp_v_raw.pt", "data/_tmp_v.pt"
                            )
                        elif _m_type == "mlp":
                            _data = translate_mlp_example_dataset(
                                "data/_tmp_v_raw.pt", "data/_tmp_v_mlp.pt"
                            )
                        elif _m_type == "cnn":
                            _data = translate_cnn_dataset(
                                "data/_tmp_v_raw.pt", "data/_tmp_v_cnn.pt"
                            )
                        elif _m_type == "rnn":
                            _data = translate_rnn_dataset(
                                "data/_tmp_v_raw.pt", "data/_tmp_v_rnn.pt"
                            )
                        elif _m_type == "transformer":
                            _data = translate_transformer_dataset(
                                "data/_tmp_v_raw.pt", "data/_tmp_v_transformer.pt"
                            )

                        _, _, _test_acc = train_and_evaluate(
                            dataset=_data,
                            _target_params=_target_params,
                            max_epochs=ui_max_epochs.value,
                            min_epochs=ui_min_epochs.value,
                            patience=ui_patience.value,
                            lr=ui_lr.value,
                            wd=ui_wd.value,
                            train_split=ui_train_split.value,
                            val_split=ui_val_split.value,
                            test_size=ui_test_size.value,
                            num_samples=ui_samples.value,
                            model_type=_m_type,
                            alt_conv=ui_alt_conv.value,
                            d=ui_d.value,
                            seed=_curr_seed,
                            dropout=ui_dropout.value,
                            batch_size=ui_batch_size.value,
                        )
                        _seed_accs.append(_test_acc)
                        _models_done += 1
                        _main_bar.update(
                            increment=1,
                            subtitle=f"{_models_done}/{_total_models} models trained",
                        )

                    _r_name = _rule.name.split("_")[0]
                    rule_results[_model_name]["mean_acc"][_r_name] = np.mean(_seed_accs)
                    rule_results[_model_name]["std_acc"][_r_name] = np.std(_seed_accs)
    return (rule_results,)


@app.cell
def _(
    i,
    mo,
    np,
    plt,
    rule_results,
    ui_alt_conv,
    ui_noise,
    ui_samples,
    ui_sweep_rules,
):
    _fig_out = None
    if ui_sweep_rules.value and rule_results:
        _fig, _ax1 = plt.subplots(1, 1, figsize=(14, 5))

        _colors = {
            "GCN": "purple",
            "AltGCN": "teal",
            "MLP": "gray",
            "Transformer": "blue",
            "RNN": "orange",
            "CNN": "red",
        }

        # Use the rules keys from the first model evaluated
        first_model = list(rule_results.keys())[0]
        _names = list(rule_results[first_model]["mean_acc"].keys())
        _x = np.arange(len(_names))

        # Calculate width dynamically based on number of models
        num_models = len(rule_results)
        _w = 0.8 / num_models
        offsets = np.linspace(
            -(_w * (num_models - 1)) / 2, (_w * (num_models - 1)) / 2, num_models
        )

        _all_bars = []
        _all_stds = []
        _all_colors = []

        for _i, (_model_name, _res) in enumerate(rule_results.items()):
            _mean = list(_res["mean_acc"].values())
            _std = list(_res["std_acc"].values())
            _title = ui_alt_conv.value if _model_name == "AltGCN" else _model_name
            _color = _colors.get(_model_name, "black")

            _bars = _ax1.bar(
                _x + offsets[i],
                _mean,
                _w,
                yerr=_std,
                capsize=4,
                label=_title,
                color=_color,
                alpha=0.8,
            )
            _all_bars.append(_bars)
            _all_stds.append(_std)
            _all_colors.append(_color)

        _ax1.set_title(
            f"Architecture Expressivity (Samples: {ui_samples.value}, Noise: {ui_noise.value})"
        )
        _ax1.set_ylabel("Test Accuracy")
        _ax1.set_xticks(_x)
        _ax1.set_xticklabels(_names)
        _ax1.set_ylim(0.4, 1.05)
        _ax1.axhline(0.5, color="r", linestyle="--", alpha=0.8, label="Random Guess")

        for _bars, _stds, _color in zip(_all_bars, _all_stds, _all_colors):
            for _b, _err in zip(_bars, _stds):
                _ax1.text(
                    _b.get_x() + _b.get_width() / 2,
                    _b.get_height() + _err + 0.01,
                    f"{_b.get_height():.2f}",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                    fontsize=8,
                    color=_color,
                )
        _ax1.legend(loc="upper right")

        _fig.tight_layout()
        _fig_out = _fig

    _fig_out if _fig_out is not None else mo.md(
        "*Enable 'Sweep Rules' to see the comparison plot.*"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 10. Scalability (Vector Dimension Sweep)
    """)
    return


@app.cell
def _(
    generate_gcn_dataset,
    mo,
    np,
    train_and_evaluate,
    translate_cnn_dataset,
    translate_gcn_dataset,
    translate_mlp_example_dataset,
    translate_rnn_dataset,
    translate_transformer_dataset,
    ui_alt_conv,
    ui_batch_size,
    ui_config_cnn,
    ui_config_gcn,
    ui_config_mlp,
    ui_config_rnn,
    ui_config_transformer,
    ui_dropout,
    ui_edge_dropout,
    ui_edge_rewire,
    ui_lr,
    ui_max_epochs,
    ui_min_epochs,
    ui_models,
    ui_noise,
    ui_patience,
    ui_rule,
    ui_samples,
    ui_seeds,
    ui_test_size,
    ui_train_split,
    ui_val_split,
    ui_wd,
):
    dim_sweep_vals = [64, 144, 256]

    def _get_configs(_model_name):
        if _model_name == "GCN":
            return ui_config_gcn.value, "gcn"
        if _model_name == "AltGCN":
            return ui_config_gcn.value, "alt"
        if _model_name == "MLP":
            return ui_config_mlp.value, "mlp"
        if _model_name == "Transformer":
            return ui_config_transformer.value, "transformer"
        if _model_name == "RNN":
            return ui_config_rnn.value, "rnn"
        if _model_name == "CNN":
            return ui_config_cnn.value, "cnn"
        return [], None

    _total_models = (
        len(dim_sweep_vals)
        * ui_seeds.value
        * sum(len(_get_configs(m)[0]) for m in ui_models.value)
    )
    _models_done = 0

    dim_results = {}

    with mo.status.progress_bar(
        total=_total_models, title="Dimension Sweep", subtitle="0 models trained"
    ) as _main_bar:
        for _model_name in ui_models.value:
            dim_results[_model_name] = {"mean_acc": [], "std_acc": []}
            _configs, _m_type = _get_configs(_model_name)
            _target_params = int(_configs[-1]) if _configs else 0

            for _d_val in dim_sweep_vals:
                _seed_accs = []
                for _seed_idx in range(ui_seeds.value):
                    _curr_seed = 42 + _seed_idx
                    generate_gcn_dataset(
                        rule=ui_rule.value,
                        num_samples=ui_samples.value + ui_test_size.value,
                        save_path="data/_tmp_d.pt",
                        noise_std=ui_noise.value,
                        edge_dropout_prob=ui_edge_dropout.value,
                        edge_rewire_prob=ui_edge_rewire.value,
                        d=_d_val,
                        seed=_curr_seed,
                    )

                    if _m_type in ["gcn", "alt"]:
                        _data = translate_gcn_dataset(
                            "data/_tmp_d.pt", "data/_t_pyg_d.pt"
                        )
                    elif _m_type == "mlp":
                        _data = translate_mlp_example_dataset(
                            "data/_tmp_d.pt", "data/_t_mlp_d.pt"
                        )
                    elif _m_type == "cnn":
                        _data = translate_cnn_dataset(
                            "data/_tmp_d.pt", "data/_t_cnn_d.pt"
                        )
                    elif _m_type == "rnn":
                        _data = translate_rnn_dataset(
                            "data/_tmp_d.pt", "data/_t_rnn_d.pt"
                        )
                    elif _m_type == "transformer":
                        _data = translate_transformer_dataset(
                            "data/_tmp_d.pt", "data/_t_transformer_d.pt"
                        )

                    _, _, _test_acc = train_and_evaluate(
                        dataset=_data,
                        _target_params=_target_params,
                        max_epochs=ui_max_epochs.value,
                        min_epochs=ui_min_epochs.value,
                        patience=ui_patience.value,
                        lr=ui_lr.value,
                        wd=ui_wd.value,
                        train_split=ui_train_split.value,
                        val_split=ui_val_split.value,
                        test_size=ui_test_size.value,
                        num_samples=ui_samples.value,
                        model_type=_m_type,
                        alt_conv=ui_alt_conv.value,
                        d=_d_val,
                        seed=_curr_seed,
                        dropout=ui_dropout.value,
                        batch_size=ui_batch_size.value,
                    )
                    _seed_accs.append(_test_acc)
                    _models_done += 1
                    _main_bar.update(
                        increment=1,
                        subtitle=f"{_models_done}/{_total_models} models trained",
                    )
                dim_results[_model_name]["mean_acc"].append(np.mean(_seed_accs))
                dim_results[_model_name]["std_acc"].append(np.std(_seed_accs))
    return dim_results, dim_sweep_vals


@app.cell
def _(dim_results, dim_sweep_vals, np, plt, ui_alt_conv):
    _fig, _ax1 = plt.subplots(1, 1, figsize=(8, 4))
    _x = np.array(dim_sweep_vals)

    _colors = {
        "GCN": "purple",
        "AltGCN": "teal",
        "MLP": "gray",
        "Transformer": "blue",
        "RNN": "orange",
        "CNN": "red",
    }

    for _model_name, _res in dim_results.items():
        _mean = np.array(_res["mean_acc"])
        _std = np.array(_res["std_acc"])
        _title = ui_alt_conv.value if _model_name == "AltGCN" else _model_name
        _color = _colors.get(_model_name, "black")

        _ax1.plot(_x, _mean, marker="o", color=_color, label=_title)
        _ax1.fill_between(
            _x,
            np.clip(_mean - _std, 0.0, 1.0),
            np.clip(_mean + _std, 0.0, 1.0),
            color=_color,
            alpha=0.2,
        )

    _ax1.set_title("Scalability: Accuracy vs. Vector Dimension")
    _ax1.set_xlabel("Vector Dimension (d)")
    _ax1.set_ylabel("Test Accuracy")
    _ax1.set_ylim(0.0, 1.05)
    _ax1.set_xticks(dim_sweep_vals)
    _ax1.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random")
    _ax1.legend()
    _ax1.grid(True, alpha=0.3)

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(
    de_results,
    dim_results,
    dim_sweep_vals,
    noise_results,
    noise_sweep_vals,
    np,
    plt,
    size_sweep_vals,
    ui_alt_conv,
):
    with plt.rc_context(
        {
            "font.size": 18,
            "axes.titlesize": 20,
            "axes.labelsize": 20,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
            "lines.markersize": 14,
            "lines.linewidth": 3.5,
        }
    ):
        _colors = {
            "GCN": "purple",
            "AltGCN": "teal",
            "MLP": "gray",
            "Transformer": "blue",
            "RNN": "orange",
            "CNN": "red",
        }

        # ==========================================
        # DATA EFFICIENCY PLOT
        # ==========================================
        _fig1, _ax1 = plt.subplots(1, 1, figsize=(12, 4.5))
        _x_size = np.array(size_sweep_vals)

        for _model_name, _res in de_results.items():
            _mean = np.array(_res["mean_acc"])
            _std = np.array(_res["std_acc"])
            _title = ui_alt_conv.value if _model_name == "AltGCN" else _model_name
            _color = _colors.get(_model_name, "black")
            _ax1.plot(_x_size, _mean, marker="o", color=_color, label=_title)
            _ax1.fill_between(
                _x_size,
                np.clip(_mean - _std, 0.0, 1.0),
                np.clip(_mean + _std, 0.0, 1.0),
                color=_color,
                alpha=0.2,
            )

        _ax1.set_title("Data Efficiency: Accuracy")
        _ax1.set_xlabel("Sample Size")
        _ax1.set_ylabel("Test Accuracy")
        _ax1.set_ylim(0, 1.05)
        _ax1.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random")
        _ax1.legend(loc="lower right")
        _ax1.grid(True, alpha=0.3)

        _fig1.tight_layout()
        _fig1.savefig("efficiency_plot.pdf", format="pdf", bbox_inches="tight")

        # ==========================================
        # ROBUSTNESS PLOT
        # ==========================================
        _fig2, _ax2 = plt.subplots(1, 1, figsize=(10, 4.5))
        _x_noise = np.array(noise_sweep_vals)

        for _model_name, _res in noise_results.items():
            _mean = np.array(_res["mean_acc"])
            _std = np.array(_res["std_acc"])
            _title = ui_alt_conv.value if _model_name == "AltGCN" else _model_name
            _color = _colors.get(_model_name, "black")
            _ax2.plot(_x_noise, _mean, marker="o", color=_color, label=_title)
            _ax2.fill_between(
                _x_noise,
                np.clip(_mean - _std, 0.0, 1.0),
                np.clip(_mean + _std, 0.0, 1.0),
                color=_color,
                alpha=0.2,
            )

        _ax2.set_title("Robustness: Accuracy")
        _ax2.set_xlabel("Noise Std")
        _ax2.set_ylabel("Test Accuracy")
        _ax2.set_ylim(0.0, 1.05)
        _ax2.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random")
        _ax2.legend(loc="lower right")
        _ax2.grid(True, alpha=0.3)

        _fig2.tight_layout()
        _fig2.savefig("robustness_plot.pdf", format="pdf", bbox_inches="tight")

        # ==========================================
        # SCALABILITY PLOT
        # ==========================================
        _fig3, _ax3 = plt.subplots(1, 1, figsize=(10, 4.5))
        _x_dim = np.array(dim_sweep_vals)

        for _model_name, _res in dim_results.items():
            _mean = np.array(_res["mean_acc"])
            _std = np.array(_res["std_acc"])
            _title = ui_alt_conv.value if _model_name == "AltGCN" else _model_name
            _color = _colors.get(_model_name, "black")
            _ax3.plot(_x_dim, _mean, marker="o", color=_color, label=_title)
            _ax3.fill_between(
                _x_dim,
                np.clip(_mean - _std, 0.0, 1.0),
                np.clip(_mean + _std, 0.0, 1.0),
                color=_color,
                alpha=0.2,
            )

        _ax3.set_title("Scalability: Accuracy")
        _ax3.set_xlabel("Vector Dimension (d)")
        _ax3.set_ylabel("Test Accuracy")
        _ax3.set_ylim(0.0, 1.05)
        _ax3.set_xticks(dim_sweep_vals)
        _ax3.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random")
        _ax3.legend(loc="lower right")
        _ax3.grid(True, alpha=0.3)

        _fig3.tight_layout()
        _fig3.savefig("scalability_plot.pdf", format="pdf", bbox_inches="tight")

    _fig1, _fig2, _fig3
    return


@app.cell
def _(
    F,
    GCN,
    PyGDataLoader,
    base_pyg_data,
    copy,
    mo,
    torch,
    ui_batch_size,
    ui_dropout,
    ui_hidden,
    ui_layers,
    ui_lr,
    ui_max_epochs,
    ui_min_epochs,
    ui_patience,
    ui_samples,
    ui_test_size,
    ui_train_split,
    ui_val_split,
    ui_wd,
):
    num_samples = ui_samples.value
    test_size = ui_test_size.value
    train_split = ui_train_split.value
    val_split = ui_val_split.value

    dataset_len = len(base_pyg_data)
    total_expected = num_samples + test_size
    if dataset_len < total_expected:
        total_expected = dataset_len
        num_samples = max(1, dataset_len - test_size)

    test_data = base_pyg_data[:test_size]
    train_val_data = base_pyg_data[test_size : test_size + num_samples]

    total_split = train_split + val_split
    train_ratio = train_split / total_split

    train_size = max(1, int(num_samples * train_ratio))
    val_size = num_samples - train_size

    if val_size < 1:
        train_size = max(1, train_size - 1)
        val_size = 1

    generator = torch.Generator().manual_seed(42)
    train_data, val_data = torch.utils.data.random_split(
        train_val_data, [train_size, val_size], generator=generator
    )

    batch_size = ui_batch_size.value
    train_loader = PyGDataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = PyGDataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = PyGDataLoader(test_data, batch_size=batch_size, shuffle=False)

    torch.manual_seed(42)
    hidden_dims = [ui_hidden.value] * ui_layers.value
    model = GCN(
        node_dim=1,
        hidden_dims=hidden_dims,
        learning_rate=ui_lr.value,
        weight_decay=ui_wd.value,
        dropout=ui_dropout.value,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=ui_lr.value, weight_decay=ui_wd.value
    )

    best_val_loss = float("inf")
    best_model_state = None
    patience_counter = 0

    max_epochs = ui_max_epochs.value
    min_epochs = ui_min_epochs.value
    patience = ui_patience.value

    with mo.status.progress_bar(
        total=max_epochs,
        title="Training GCN Misclassification Analyzer",
        subtitle="Initializing...",
    ) as bar:
        for epoch in range(max_epochs):
            model.train()
            epoch_loss = 0

            for batch in train_loader:
                optimizer.zero_grad()
                edge_weight = getattr(batch, "edge_weight", None)
                logits = model(batch.x, batch.edge_index, edge_weight, batch.batch)
                y_true = batch.y.float().view(-1, 1)

                loss = F.binary_cross_entropy_with_logits(logits, y_true)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            model.eval()
            val_loss = 0
            all_preds, all_labels = [], []
            with torch.no_grad():
                for batch in val_loader:
                    edge_weight = getattr(batch, "edge_weight", None)
                    logits = model(batch.x, batch.edge_index, edge_weight, batch.batch)
                    y_true = batch.y.float().view(-1, 1)

                    batch_val_loss = F.binary_cross_entropy_with_logits(logits, y_true)
                    val_loss += batch_val_loss.item()

                    preds = (torch.sigmoid(logits) > 0.5).float()
                    all_preds.append(preds)
                    all_labels.append(y_true)

            avg_val_loss = val_loss / len(val_loader)
            _all_preds_cat = torch.cat(all_preds).cpu().numpy()
            _all_labels_cat = torch.cat(all_labels).cpu().numpy()
            _acc = (_all_preds_cat == _all_labels_cat).mean()

            bar.update(
                increment=1,
                subtitle=f"Epoch {epoch + 1}/{max_epochs} | Val Loss: {avg_val_loss:.4f} | Val Acc: {_acc:.4f}",
            )

            min_delta = 1e-4

            if avg_val_loss < (best_val_loss - min_delta):
                best_val_loss = avg_val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if (epoch + 1) >= min_epochs and patience_counter >= patience:
                bar.update(
                    subtitle=f"Early stopping triggered! Best Val Loss: {best_val_loss:.4f}"
                )
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    model.eval()
    failures = []
    with torch.no_grad():
        for batch in test_loader:
            edge_weight = getattr(batch, "edge_weight", None)
            logits = model(batch.x, batch.edge_index, edge_weight, batch.batch)
            preds = (torch.sigmoid(logits) > 0.5).float().view(-1)
            y = batch.y.float().view(-1)

            incorrect_mask = preds != y
            graphs = batch.to_data_list()

            for _i, is_incorrect in enumerate(incorrect_mask):
                if is_incorrect:
                    failures.append(
                        {
                            "graph": graphs[_i].cpu(),
                            "true_label": int(y[_i].item()),
                            "pred_label": int(preds[_i].item()),
                        }
                    )

    failure_slider = mo.ui.slider(
        start=0,
        stop=max(0, len(failures) - 1),
        step=1,
        value=0,
        label="Inspect Misclassified Graph:",
    )

    mo.vstack(
        [
            mo.md(
                f"**Found {len(failures)} misclassified graphs out of {len(test_data)} test samples.**"
                if failures
                else "**No failures! All GCN predictions were correct.**"
            ),
            failure_slider,
        ]
    )
    return failure_slider, failures


@app.cell
def _(failure_slider, failures, mo, nx, plt):
    def plot_failure(index, misclassified_list):
        from torch_geometric.utils import to_networkx

        if not misclassified_list:
            return mo.md("Nothing to plot.")

        item = misclassified_list[index]
        data = item["graph"]
        G = to_networkx(data, to_undirected=True)
        features = data.x.squeeze().numpy()

        v_max, v_min = features.max(), features.min()
        high_thresh = v_max - (v_max - v_min) * 0.15
        low_thresh = v_min + (v_max - v_min) * 0.15

        _colors = []
        for _i in range(data.num_nodes):
            val = features[_i]
            if val >= high_thresh:
                _colors.append("red")
            elif val <= low_thresh:
                _colors.append("blue")
            else:
                _colors.append("lightgray")

        fig, ax = plt.subplots(figsize=(6, 5))
        pos = nx.spring_layout(G, seed=42)
        nx.draw(
            G,
            pos,
            ax=ax,
            node_color=_colors,
            with_labels=True,
            node_size=400,
            font_color="white",
            font_weight="bold",
        )
        ax.set_title(
            f"Failure Case #{index} | True Class: {item['true_label']} | Pred: {item['pred_label']}\nRed: High Top 15%, Blue: Low Bottom 15%"
        )

        degrees = dict(G.degree())
        extreme_nodes = [n for n, c in enumerate(_colors) if c in ["red", "blue"]]

        diag_lines = [
            f"### Toplogical Diagnostics (Graph {index})",
            "Notice the degree of the extreme nodes!",
        ]
        for n in extreme_nodes:
            val = features[n]
            node_type = "High" if val > 8.0 else "Low "
            diag_lines.append(
                f"* **Node {n:02d}** ({node_type}) | Feature: `{val:.2f}` | **Degree:** `{degrees[n]}`"
            )

        return mo.hstack(
            [fig, mo.md("\n".join(diag_lines))], align="center", gap="2rem"
        )

    plot_failure(failure_slider.value, failures)
    return


if __name__ == "__main__":
    app.run()
