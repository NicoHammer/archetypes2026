import marimo

__generated_with = "0.23.8"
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
    import random
    import sys
    import warnings
    from enum import Enum

    import lightning.pytorch as pl
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    import scipy.stats as stats
    from lightning.pytorch.callbacks.early_stopping import EarlyStopping
    from ptflops import get_model_complexity_info
    from torch_geometric.nn import GCNConv

    from config import config
    from data_generation.label import Label
    from models.base import ArchetypeModel
    from models.cnn import CNN
    from models.gcn import GCN
    from models.mlp import MLP
    from models.rnn import RNN
    from models.transformer import AttentionOnlyEncoderLayer, Transformer
    from translation.to_cnn import graph_grid_layout, translate_cnn_dataset
    from translation.to_gcn import translate_gcn_dataset
    from translation.to_mlp_example import translate_mlp_example_dataset
    from translation.to_rnn import translate_rnn_dataset
    from translation.to_transformer import translate_transformer_dataset

    return (
        ArchetypeModel,
        AttentionOnlyEncoderLayer,
        CNN,
        EarlyStopping,
        Enum,
        F,
        GATConv,
        GCN,
        GCNConv,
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
        get_model_complexity_info,
        global_add_pool,
        graph_grid_layout,
        hashlib,
        json,
        math,
        mo,
        nn,
        np,
        nx,
        os,
        pd,
        pl,
        plt,
        random,
        stats,
        sys,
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
        N = int(d**0.5)
        np.random.seed(42)

        figsize = (12, 4)
        cmap = "coolwarm"

        # 1. DEFAULT (Single Node, N Features)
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

        # 2. RELATIONAL (GCN)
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

        # 3. SEQUENTIAL (RNN)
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

        # 4. SPATIAL (CNN)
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

        # 5. TRANSFORMER (Complete Graph)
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

    The rules below have been generalized to support any valid dimension $d$, where $\sqrt{d}$ is a multiple of 4.
    They are designed to test the limits of Graph Convolutional architectures and the 1-Weisfeiler-Lehman test.
    """)
    return


@app.cell
def _(Enum, Label, graph_grid_layout, mo, np, nx, torch, warnings):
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
        V16_BIPARTITE_COLLISION = "Bipartite Spectral Collapse"
        V17_TRANSFORMER_TRAP = "Isomorphic Gram Matrix (Cycle Swap)"
        V18_AUTOMORPHISM = "Cube Automorphism"
        V19_SPECTRAL_ISOMORPHISM = "Circular Ladder Automorphism"
        V20_DIRECTED_ECHO = "Asymmetric Twin Echo (Directed Path Trap)"
        V21_UNDIRECTED_ANCHOR = "Undirected Mirage (Weak-Backbone Laplacian Trap)"
        V22_INFORMATION_BOTTLENECK = "Information Bottleneck (The Spy)"
        V23_STOCHASTIC_SMURFING = "Stochastic Smurfing (Grafted Random Economy)"

    class ArchetypeVerifier:
        @staticmethod
        def verify_mlp_blindness(
            matrix1: torch.Tensor, matrix0: torch.Tensor, rule: TopologyRule
        ):
            sorted_m1, _ = torch.sort(matrix1.flatten())
            sorted_m0, _ = torch.sort(matrix0.flatten())

            if not torch.allclose(sorted_m1, sorted_m0, atol=1e-5):
                warnings.warn(
                    f"MLP Leak! Multisets of the flattened arrays differ for rule {rule.name}."
                )

        @staticmethod
        def verify_cnn_blindness(matrix1: torch.Tensor, matrix0: torch.Tensor, N: int):
            mat_2d_1 = matrix1.view(N, N).clone()
            mat_2d_1.fill_diagonal_(0)
            mat_2d_0 = matrix0.view(N, N).clone()
            mat_2d_0.fill_diagonal_(0)

            density1, _ = torch.sort(mat_2d_1.sum(dim=1))
            density0, _ = torch.sort(mat_2d_0.sum(dim=1))

            if not torch.allclose(density1, density0, atol=1e-2):
                warnings.warn(
                    "CNN/Spectral Leak! The off-diagonal degree distributions differ."
                )

            try:
                img1 = graph_grid_layout(
                    mat_2d_1, torch.diag(matrix1.view(N, N)), graphMode="spectral"
                )
                img0 = graph_grid_layout(
                    mat_2d_0, torch.diag(matrix0.view(N, N)), graphMode="spectral"
                )

                sort_img1, _ = torch.sort(img1.flatten())
                sort_img0, _ = torch.sort(img0.flatten())

                if not torch.allclose(sort_img1, sort_img0, atol=1e-4):
                    warnings.warn(
                        "CNN Leak! Pixel multisets in the translated image differ."
                    )
                elif not torch.allclose(img1, img0, atol=1e-4):
                    warnings.warn(
                        "CNN Warning: Images have identical pixels but different spatial arrangements."
                    )
            except ImportError:
                pass

        @staticmethod
        def verify_transformer_blindness(
            matrix1: torch.Tensor,
            matrix0: torch.Tensor,
            N: int,
            rule: TopologyRule,
        ):
            M1 = matrix1.view(N, N)
            M0 = matrix0.view(N, N)
            G1 = M1 @ M1.T
            G0 = M0 @ M0.T
            sort_G1, _ = torch.sort(G1.flatten())
            sort_G0, _ = torch.sort(G0.flatten())

            if not torch.allclose(sort_G1, sort_G0, atol=1e-4):
                warnings.warn(
                    f"Transformer Leak! Gram Matrix multisets differ for rule {rule.name}."
                )

        @staticmethod
        def verify_rnn_blindness(matrix1: torch.Tensor, matrix0: torch.Tensor, N: int):
            seq_sums1, _ = torch.sort(matrix1.view(N, N).sum(dim=1))
            seq_sums0, _ = torch.sort(matrix0.view(N, N).sum(dim=1))
            if not torch.allclose(seq_sums1, seq_sums0, atol=1e-5):
                warnings.warn("RNN Leak! The sequential step distribution differs.")

        @staticmethod
        def verify_gcn_solvable(matrix1: torch.Tensor, matrix0: torch.Tensor, N: int):
            # simulate a full 2-hop normalized GCN to ensure deeper layers don't wash out
            def simulate_2hop_gcn(mat):
                mat_2d = mat.view(N, N)
                features = torch.diag(mat_2d).view(N, 1)
                A = mat_2d - torch.diag(features.flatten())
                A_hat = A + torch.eye(N)

                # symmetric degree normalization (D^{-1/2} A D^{-1/2})
                deg = A_hat.sum(dim=1).clamp(min=1e-5)
                D_inv_sqrt = torch.diag(1.0 / torch.sqrt(deg))
                norm_A = D_inv_sqrt @ A_hat @ D_inv_sqrt

                # layer 1 & 2
                H1 = torch.nn.functional.relu(norm_A @ features)
                H2 = torch.nn.functional.relu(norm_A @ H1)

                # pool
                sorted_H2, _ = torch.sort(H2.flatten())
                return sorted_H2

            h1 = simulate_2hop_gcn(matrix1)
            h0 = simulate_2hop_gcn(matrix0)

            if torch.allclose(h1, h0, atol=1e-5):
                warnings.warn(
                    "GCN Warning! 2-hop aggregations are identical. The GCN is mathematically blind to this rule."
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

            self.N = int(d**0.5)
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

            ArchetypeVerifier.verify_mlp_blindness(mat1, mat0, self.rule)
            ArchetypeVerifier.verify_cnn_blindness(mat1, mat0, self.N)
            ArchetypeVerifier.verify_transformer_blindness(
                mat1, mat0, self.N, self.rule
            )
            ArchetypeVerifier.verify_rnn_blindness(mat1, mat0, self.N)

            ArchetypeVerifier.verify_gcn_solvable(mat1, mat0, self.N)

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
                    try:
                        G = nx.connected_watts_strogatz_graph(
                            self.N, k=4, p=0.2, seed=nx_seed
                        )
                        break
                    except nx.NetworkXError:
                        nx_seed += 1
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
                    # Fiedler vector (2nd smallest eigenvalue): maps to structural communities (homophily)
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

                            # lookahead check: ensure no unselected node mimics a hub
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

                base_features = shuffled_features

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

            elif self.rule == TopologyRule.V16_BIPARTITE_COLLISION:
                G = nx.complete_bipartite_graph(self.N // 2, self.N // 2)
                nx.set_edge_attributes(G, 1.0, "weight")

                base_features = torch.zeros(self.N)
                shuffled_features = torch.zeros(self.N)

                # Partition A: nodes 0..3. Partition B: nodes 4..7
                # Class 1: (+10, -10) in A. (+5, -5) in B.
                # Class 0: (+10, -5) in A. (+5, -10) in B.
                # in both classes, Partition A sums to 0, Partition B sums to 0
                # CNN spectral layout averages them to 0.0. CNN is blind.
                # MLP multiset is exactly {10, -10, 5, -5, 0, 0, 0, 0}. MLP is blind.
                if y == 1:
                    shuffled_features[0], shuffled_features[1] = 10.0, -10.0
                    shuffled_features[4], shuffled_features[5] = 5.0, -5.0
                else:
                    shuffled_features[0], shuffled_features[1] = 10.0, -5.0
                    shuffled_features[4], shuffled_features[5] = 5.0, -10.0

                base_features = shuffled_features

            elif self.rule == TopologyRule.V17_TRANSFORMER_TRAP:
                G = nx.cycle_graph(self.N)
                nx.set_edge_attributes(G, 1.0, "weight")

                base_features = (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )

                f_d = (
                    10.0
                    + torch.randn(1, generator=feature_generator).item()
                    * self.noise_std
                )
                f_b = (
                    5.0
                    + torch.randn(1, generator=feature_generator).item()
                    * self.noise_std
                )
                f_c = (
                    -5.0
                    + torch.randn(1, generator=feature_generator).item()
                    * self.noise_std
                )

                base_features[0] = f_d
                base_features[3] = f_d
                base_features[4] = 8.0
                base_features[5] = -8.0
                base_features[6] = 2.0
                base_features[7] = -2.0

                shuffled_features = torch.zeros(self.N)

                if y == 1:
                    # Class 1: [d, b, c, d, e, f, g, h]
                    shuffled_features[0] = f_d
                    shuffled_features[1] = f_b
                    shuffled_features[2] = f_c
                    shuffled_features[3] = f_d
                else:
                    # Class 0: [d, c, b, d, e, f, g, h] -> inner nodes swapped
                    shuffled_features[0] = f_d
                    shuffled_features[1] = f_c
                    shuffled_features[2] = f_b
                    shuffled_features[3] = f_d

                # copy the rest of the identical ring
                shuffled_features[4:] = base_features[4:]
                base_features = shuffled_features

            elif self.rule == TopologyRule.V18_AUTOMORPHISM:
                G = nx.cubical_graph()
                nx.set_edge_attributes(G, 1.0, "weight")
                base_features = (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )

                feat_vals = (
                    torch.tensor([10.0, 10.0, 10.0, 10.0, -10.0, -10.0, -10.0, -10.0])
                    + base_features
                )

                if y == 1:
                    active = [0, 1, 2, 3]
                    inactive = [4, 5, 6, 7]
                else:
                    active = [0, 2, 5, 7]
                    inactive = [1, 3, 4, 6]

                raw_features = torch.zeros(self.N)
                for i, n in enumerate(active):
                    raw_features[n] = feat_vals[i]
                for i, n in enumerate(inactive):
                    raw_features[n] = feat_vals[i + 4]
                base_features = raw_features

            elif self.rule == TopologyRule.V19_SPECTRAL_ISOMORPHISM:
                G = nx.DiGraph()
                G.add_nodes_from(range(self.N))

                for i in range(self.N):
                    for j in range(self.N):
                        if i != j:
                            G.add_edge(i, j, weight=0.5)

                if y == 1:
                    # Class 1: A single Directed C_8
                    for i in range(self.N):
                        G[i][(i + 1) % self.N]["weight"] = 1.0
                        G[(i + 1) % self.N][i]["weight"] = 0.0
                else:
                    # Class 0: Two disjoint Directed C_4 cycles
                    half = self.N // 2
                    for i in range(half):
                        # first C_4
                        G[i][(i + 1) % half]["weight"] = 1.0
                        G[(i + 1) % half][i]["weight"] = 0.0
                        # second C_4
                        G[i + half][(i + 1) % half + half]["weight"] = 1.0
                        G[(i + 1) % half + half][i + half]["weight"] = 0.0

                base_features = torch.zeros(self.N)
                base_features[0] = 10.0

            elif self.rule == TopologyRule.V20_DIRECTED_ECHO:
                G = nx.DiGraph()
                G.add_nodes_from(range(self.N))

                for i in range(self.N):
                    for j in range(self.N):
                        if i != j:
                            G.add_edge(i, j, weight=0.0)

                strong_edges = [
                    (0, 1),
                    (0, 7),  # source splits to the twins
                    (1, 2),
                    (7, 6),  # twins point to the asymmetric paths
                    (6, 1),
                    (
                        2,
                        7,
                    ),  # symmetric cross-links to keep twins identical in undirected view
                    (2, 3),
                    (3, 4),
                    (4, 5),  # path A (long)
                    (6, 5),  # path B (short)
                    (3, 1),
                    (3, 7),
                    (4, 1),
                    (4, 7),
                    (5, 1),
                    (5, 7),
                ]
                for u, v in strong_edges:
                    G[u][v]["weight"] = 1.0

                base_features = (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )

                # symmetry constraints to protect Gram matrix
                f_anchor = (
                    5.0
                    + torch.randn(1, generator=feature_generator).item()
                    * self.noise_std
                )
                base_features[2] = f_anchor
                base_features[6] = f_anchor

                # ensure boundaries are balanced for variance
                base_features[0] = 1.0
                base_features[5] = -1.0

                shuffled_features = base_features.clone()

                f_pos = 10.0
                f_neg = -10.0

                if y == 1:
                    shuffled_features[1] = f_pos
                    shuffled_features[7] = f_neg
                else:
                    shuffled_features[1] = f_neg
                    shuffled_features[7] = f_pos

                base_features = shuffled_features

            elif self.rule == TopologyRule.V21_UNDIRECTED_ANCHOR:
                G = nx.Graph()
                G.add_nodes_from(range(self.N))

                for i in range(self.N):
                    for j in range(self.N):
                        if i != j:
                            G.add_edge(i, j, weight=0.0)

                # strong undirected edges (1.0)
                # Pair A (Identical Twins)
                G[5][0]["weight"] = 1.0
                G[0][5]["weight"] = 1.0
                G[6][0]["weight"] = 1.0
                G[0][6]["weight"] = 1.0
                # Pair B (Identical Twins)
                G[1][7]["weight"] = 1.0
                G[7][1]["weight"] = 1.0
                G[2][7]["weight"] = 1.0
                G[7][2]["weight"] = 1.0

                # weak undirected edges (0.1)
                # drastically lowers \lambda_2 and \lambda_3 below 1.0, mathematically forcing the CNN spectral layout to ignore the twin difference and collapse them to 1 pixel.
                weak_edges = [(0, 3), (3, 4), (4, 7)]
                for u, v in weak_edges:
                    G[u][v]["weight"] = 0.1
                    G[v][u]["weight"] = 0.1

                base_features = torch.zeros(self.N)

                # asymmetric anchors
                # placed exactly 2-hops away from the target pairs so they vanish from the transformer's 1-hop dot products, but remain visible to the GCN
                f_anchor = (
                    50.0
                    + torch.randn(1, generator=feature_generator).item()
                    * self.noise_std
                )
                base_features[3] = f_anchor
                base_features[4] = -f_anchor

                shuffled_features = base_features.clone()

                f_pos = 10.0
                f_neg = -10.0

                # feature swap
                if y == 1:
                    shuffled_features[5] = f_pos
                    shuffled_features[6] = f_neg
                else:
                    shuffled_features[1] = f_pos
                    shuffled_features[2] = f_neg

                base_features = shuffled_features

            elif self.rule == TopologyRule.V22_INFORMATION_BOTTLENECK:
                G = nx.DiGraph()
                G.add_nodes_from(range(self.N))

                for i in range(self.N):
                    for j in range(self.N):
                        if i != j:
                            G.add_edge(i, j, weight=0.0)

                strong_edges = [
                    (1, 0),
                    (2, 0),  # twins to boss
                    (1, 3),
                    (2, 4),  # twins to handlers
                    (4, 1),
                    (
                        3,
                        2,
                    ),  # handlers to twins (CNN Cover-Up -> undirected neighbors {0,3,4})
                    (3, 5),
                    (
                        4,
                        6,
                    ),  # handlers to relays (pushes anchor beyond the 2-hop attention horizon)
                    (5, 7),  # relay server to anchor
                    (
                        6,
                        0,
                    ),  # relay trash to nowhere (boss) to balance structural degrees
                ]

                for u, v in strong_edges:
                    G[u][v]["weight"] = 1.0

                base_features = torch.zeros(self.N)

                # deep anchor
                f_anchor = (
                    50.0
                    + torch.randn(1, generator=feature_generator).item()
                    * self.noise_std
                )
                base_features[7] = f_anchor

                base_features[0] = 0.0
                base_features[3] = 0.0
                base_features[4] = 0.0
                base_features[5] = 0.0
                base_features[6] = 0.0

                shuffled_features = base_features.clone()

                f_pos = 10.0
                f_neg = -10.0

                if y == 1:
                    # Class 1: +10 routes 1 -> 3 -> 5 -> 7 (Anchor)
                    shuffled_features[1] = f_pos
                    shuffled_features[2] = f_neg
                else:
                    # Class 0: -10 routes 1 -> 3 -> 5 -> 7 (Anchor)
                    shuffled_features[1] = f_neg
                    shuffled_features[2] = f_pos

                base_features = shuffled_features
                G = nx.DiGraph()
                G.add_nodes_from(range(self.N))

                for i in range(self.N):
                    for j in range(self.N):
                        if i != j:
                            G.add_edge(i, j, weight=0.0)

                core_edges = [
                    (1, 3),
                    (2, 4),  # twins -> handlers
                    (4, 1),
                    (3, 2),  # handlers -> twins
                    (3, 5),
                    (4, 6),  # handlers -> relays
                    (5, 7),
                    (6, 0),  # relays -> anchor (+50) / void (0.0)
                ]

                # 3. Generate Stochastic Background (Nodes 8 to N-1)
                background_nodes = list(range(8, self.N))
                p_edge = 0.15  # 15% edge density

                for u in background_nodes:
                    for v in background_nodes:
                        if u != v:
                            if (
                                torch.rand(1, generator=feature_generator).item()
                                < p_edge
                            ):
                                core_edges.append((u, v))

                for u in background_nodes:
                    # graft incoming from economy to twins
                    if torch.rand(1, generator=feature_generator).item() < p_edge:
                        core_edges.append((u, 1))
                        core_edges.append((u, 2))

                    # graft outgoing from Twins to economy
                    if torch.rand(1, generator=feature_generator).item() < p_edge:
                        core_edges.append((1, u))
                        core_edges.append((2, u))

                for u, v in core_edges:
                    G[u][v]["weight"] = 1.0

                base_features = torch.zeros(self.N)

                f_anchor = (
                    50.0
                    + torch.randn(1, generator=feature_generator).item()
                    * self.noise_std
                )
                base_features[7] = f_anchor

                # populate the random economy with noise
                for i in range(8, self.N):
                    base_features[i] = (
                        torch.randn(1, generator=feature_generator).item()
                        * self.noise_std
                    )

                shuffled_features = base_features.clone()

                f_pos = 10.0
                f_neg = -10.0

                if y == 1:
                    shuffled_features[1] = f_pos
                    shuffled_features[2] = f_neg
                else:
                    shuffled_features[1] = f_neg
                    shuffled_features[2] = f_pos

                base_features = shuffled_features

            elif self.rule == TopologyRule.V23_STOCHASTIC_SMURFING:
                G = nx.DiGraph()
                G.add_nodes_from(range(self.N))

                for i in range(self.N):
                    for j in range(self.N):
                        if i != j:
                            G.add_edge(i, j, weight=0.0)

                # node roles:
                # 0, 1: the twins
                # 2, 3: the handlers (firewalls)
                # 7: the anchor
                # 4, 5, 6: the random routing fabric

                core_edges = [
                    (0, 2),
                    (1, 3),  # twins point to handlers
                    (2, 1),
                    (3, 0),  # handlers point back to opposite twins (CNN Cover-Up)
                ]

                # 3. generate the random routing fabric
                fabric_nodes = [4, 5, 6]
                fabric_edges = []
                for u in fabric_nodes:
                    for v in fabric_nodes:
                        if (
                            u != v
                            and torch.rand(1, generator=feature_generator).item() < 0.4
                        ):
                            fabric_edges.append((u, v))

                # randomly assign roles within the fabric
                shuffled_fabric = torch.randperm(
                    3, generator=feature_generator
                ).tolist()
                true_gate = fabric_nodes[shuffled_fabric[0]]
                false_gate = fabric_nodes[shuffled_fabric[1]]

                # sever all incoming fabric edges to the true gate
                # guarantees the negative signal (routed to false gate) cannot reach the true gate and anchor.
                fabric_edges = [(u, v) for (u, v) in fabric_edges if v != true_gate]
                core_edges.extend(fabric_edges)

                # ensure the true gate reaches the anchor
                core_edges.append((2, true_gate))
                core_edges.append((true_gate, 7))

                # ensure the false gate receives signal but doesn't directly reach the anchor
                core_edges.append((3, false_gate))

                # symmetrical grafting
                # remove the anchor [7] from the grafting pool
                for u in fabric_nodes:
                    # random incoming to twins
                    if torch.rand(1, generator=feature_generator).item() < 0.3:
                        core_edges.append((u, 0))
                        core_edges.append((u, 1))

                for u, v in core_edges:
                    G[u][v]["weight"] = 1.0

                base_features = (
                    torch.randn(self.N, generator=feature_generator) * self.noise_std
                )

                # feature assignment
                base_features[7] += 100.0

                shuffled_features = base_features.clone()

                f_pos = 30.0
                f_neg = -30.0

                if y == 1:
                    # Class 1: +30 routes to Handler A (2) -> True Gate -> Anchor (7)
                    shuffled_features[0] += f_pos
                    shuffled_features[1] += f_neg
                else:
                    # Class 0: -30 routes to Handler A (2) -> True Gate -> Anchor (7)
                    shuffled_features[0] += f_neg
                    shuffled_features[1] += f_pos

                base_features = shuffled_features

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

            if self.rule not in [TopologyRule.V15_MLP_WIN_ISOMORPHIC_INDEX]:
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
        value=TopologyRule.V23_STOCHASTIC_SMURFING.value,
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
        start=32,
        stop=4096,
        step=32,
        value=1024,
        label="Joint Train + Val Dataset Size (num_samples)",
    )
    ui_noise = mo.ui.slider(
        start=0.0, stop=100, step=20, value=0, label="Feature Noise (Std)"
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
        options=[
            "GCN",
            "AltGCN",
            "MLP",
            "Transformer",
            "RNN",
            "CNN (Spectral)",
            "CNN (Kamada)",
            "CNN (No Translation)",
        ],
        value=[
            "GCN",
            "MLP",
            "Transformer",
            "RNN",
            "CNN (Spectral)",
            "CNN (Kamada)",
        ],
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
        value="1e-3",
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
        options={"8": 8, "16": 16, "32": 32, "64": 64, "128": 128},
        value="32",
        label="Batch Size",
    )

    ui_seeds = mo.ui.slider(
        start=1, stop=10, step=1, value=10, label="Number of Seeds (Averaging)"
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
        start=0.1,
        stop=0.9,
        step=0.05,
        value=config.data.train_split,
        label="Train Split Fraction",
    )
    ui_val_split = mo.ui.slider(
        start=0.1,
        stop=0.9,
        step=0.05,
        value=config.data.val_split,
        label="Val Split Fraction",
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
    Label,
    config,
    generate_gcn_dataset,
    torch,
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
    base_cnn_spectral_data = translate_cnn_dataset(
        "data/_tmp_notebook_raw.pt",
        "data/_tmp_notebook_cnn_spectral.pt",
        graphMode="spectral",
    )
    base_cnn_kamada_data = translate_cnn_dataset(
        "data/_tmp_notebook_raw.pt",
        "data/_tmp_notebook_cnn_kamada.pt",
        graphMode="kamada",
    )
    base_rnn_data = translate_rnn_dataset(
        "data/_tmp_notebook_raw.pt", "data/_tmp_notebook_rnn.pt"
    )
    base_transformer_data = translate_transformer_dataset(
        "data/_tmp_notebook_raw.pt", "data/_tmp_notebook_transformer.pt"
    )

    _raw_data = torch.load(
        "data/_tmp_notebook_raw.pt", weights_only=False, map_location="cpu"
    )
    _spatial_labeled_raw = [(_item[0], _item[1], Label.SPATIAL) for _item in _raw_data]
    torch.save(_spatial_labeled_raw, "data/_tmp_notebook_raw_spatial_labeled.pt")

    base_cnn_no_translation_data = translate_cnn_dataset(
        "data/_tmp_notebook_raw_spatial_labeled.pt",
        "data/_tmp_notebook_cnn_no_translation.pt",
    )
    return (
        base_cnn_kamada_data,
        base_cnn_no_translation_data,
        base_cnn_spectral_data,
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

    _pos_graphs = [g for g in base_pyg_data if g.y.item() == 1.0][:_num_instances]
    _neg_graphs = [g for g in base_pyg_data if g.y.item() == 0.0][:_num_instances]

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
        _fig, ((_ax_mat, _ax_top), (_ax_cnn_kk, _ax_cnn_spec)) = plt.subplots(
            2, 2, figsize=(14, 12)
        )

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

        # 1. UNIFIED MATRIX VIEW (Top Left)
        _im = _ax_mat.imshow(_matrix, cmap="coolwarm")
        _ax_mat.set_title(f"{_title}\n(Unified Matrix view for MLP)")
        _ax_mat.set_xticks(range(N))
        _ax_mat.set_yticks(range(N))

        for _i in range(N):
            for _j in range(N):
                val = _matrix[_i, _j]
                color = "white" if abs(val) > (abs(_matrix).max() * 0.5) else "black"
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

        # 2. GRAPH TOPOLOGY VIEW (Top Right)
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

        _is_v12 = ui_rule.value == TopologyRule.V12_DYN_NEIGHBORHOOD_DENSITY
        _is_v23 = ui_rule.value == TopologyRule.V23_STOCHASTIC_SMURFING

        _node_colors = []
        for _i in _nodes:
            _val = _features[_i]
            _nbrs = list(_G_layout.neighbors(_i))

            _is_mid_value = abs(_val - 0.0) < 2.5
            _is_hub = False
            if _is_mid_value and len(_nbrs) > 0:
                _all_high = all(abs(_features[_v] - 5.0) < 2.0 for _v in _nbrs)
                _all_low = all(abs(_features[_v] + 5.0) < 2.0 for _v in _nbrs)
                if _all_high or _all_low:
                    _is_hub = True

            if _is_v12:
                if _is_hub:
                    _node_colors.append(
                        "gold" if ui_node_color.value != "gold" else "darkorange"
                    )
                elif abs(_val - 5.0) < 2.5:
                    _node_colors.append("royalblue")
                elif abs(_val - 0.0) < 2.5:
                    _node_colors.append("gray")
                else:
                    _node_colors.append("orangered")

            elif _is_v23:
                # 1. Anchor (Massive positive signal + noise)
                if _val > 50.0:
                    _node_colors.append(
                        "gold" if ui_node_color.value != "gold" else "darkorange"
                    )
                # 2. Positive Twin (Target positive signal + noise)
                elif 15.0 < _val < 45.0:
                    _node_colors.append("royalblue")
                # 3. Negative Twin (Target negative signal + noise)
                elif -45.0 < _val < -15.0:
                    _node_colors.append("orangered")
                # 4. Handlers (Mathematical firewalls, explicitly 0.0 without noise)
                elif abs(_val) <= 1e-4:
                    _node_colors.append("plum")
                # 5. Routing Fabric (Noise around 0.0)
                else:
                    _has_anchor_nbr = any(_features[_v] > 50.0 for _v in _nbrs)
                    if _has_anchor_nbr:
                        _node_colors.append("mediumseagreen")  # True Gate
                    else:
                        _node_colors.append(
                            "lightgray"
                        )  # False Gate / Background Fabric

            else:
                _node_colors.append(ui_node_color.value)

        nx.draw_networkx_nodes(
            _G_layout,
            _pos,
            ax=_ax_top,
            node_color=_node_colors,
            node_size=ui_node_size.value,
        )
        nx.draw_networkx_labels(
            _G_layout,
            _pos,
            labels=_node_labels,
            ax=_ax_top,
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
                ax=_ax_top,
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
                ax=_ax_top,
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
                ax=_ax_top,
            )

        _ax_top.set_title(f"{_title}\n(Graph Topology)")
        _ax_top.axis("off")

        _G_clean = _G_layout.copy()
        _G_clean.remove_edges_from(nx.selfloop_edges(_G_clean))

        _grid_size = 8
        _half = (_grid_size - 1) / 2.0
        _margin = 0.5

        # 3. CNN INPUT VIEW: KAMADA KAWAI (Bottom Left)
        try:
            # Kamada Kawai can fail on disconnected graphs
            _pos_kk = nx.kamada_kawai_layout(
                _G_clean, scale=_half - _margin, center=[_half, _half]
            )
        except Exception:
            _pos_kk = nx.spring_layout(
                _G_clean, scale=_half - _margin, center=[_half, _half], seed=42
            )

        _img_kk = np.zeros((_grid_size, _grid_size))
        for _n, _p in _pos_kk.items():
            _gx = int(round(max(0, min(_grid_size - 1, _p[0]))))
            _gy = int(round(max(0, min(_grid_size - 1, _p[1]))))
            _img_kk[_gy, _gx] += _features[_n]

        _im_kk = _ax_cnn_kk.imshow(_img_kk, cmap="coolwarm")
        _ax_cnn_kk.set_title("Translated CNN Input (Kamada Kawai layout)")
        _ax_cnn_kk.set_xticks(range(_grid_size))
        _ax_cnn_kk.set_yticks(range(_grid_size))

        for _r in range(_grid_size):
            for _c in range(_grid_size):
                val = _img_kk[_r, _c]
                if abs(val) > 1e-4:
                    color = (
                        "white" if abs(val) > (abs(_img_kk).max() * 0.5) else "black"
                    )
                    _ax_cnn_kk.text(
                        _c,
                        _r,
                        f"{val:.1f}",
                        ha="center",
                        va="center",
                        color=color,
                        fontsize=8,
                    )

        _fig.colorbar(_im_kk, ax=_ax_cnn_kk, fraction=0.046, pad=0.04)

        # 4. CNN INPUT VIEW: SPECTRAL (Bottom Right)
        _pos_spec = nx.spectral_layout(
            _G_clean, scale=_half - _margin, center=[_half, _half]
        )
        _img_spec = np.zeros((_grid_size, _grid_size))
        for _n, _p in _pos_spec.items():
            _gx = int(round(max(0, min(_grid_size - 1, _p[0]))))
            _gy = int(round(max(0, min(_grid_size - 1, _p[1]))))
            _img_spec[_gy, _gx] += _features[_n]

        _im_spec = _ax_cnn_spec.imshow(_img_spec, cmap="coolwarm")
        _ax_cnn_spec.set_title("Translated CNN Input (Spectral layout)")
        _ax_cnn_spec.set_xticks(range(_grid_size))
        _ax_cnn_spec.set_yticks(range(_grid_size))

        for _r in range(_grid_size):
            for _c in range(_grid_size):
                val = _img_spec[_r, _c]
                if abs(val) > 1e-4:
                    color = (
                        "white" if abs(val) > (abs(_img_spec).max() * 0.5) else "black"
                    )
                    _ax_cnn_spec.text(
                        _c,
                        _r,
                        f"{val:.1f}",
                        ha="center",
                        va="center",
                        color=color,
                        fontsize=8,
                    )

        _fig.colorbar(_im_spec, ax=_ax_cnn_spec, fraction=0.046, pad=0.04)

        _fig.tight_layout()
        _figs.append(_fig)

    display_graphs = mo.hstack(_figs, justify="space-around", wrap=True)
    display_graphs
    return


@app.cell
def _(
    ArchetypeModel,
    CNN,
    EarlyStopping,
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
    np,
    os,
    pl,
    random,
    torch,
    ui_force_retrain,
):
    class AltGCN(ArchetypeModel):
        def __init__(
            self,
            node_dim,
            hidden_dims,
            conv_type="GINConv",
            dropout=0.0,
            learning_rate=1e-3,
            weight_decay=1e-2,
        ):
            super().__init__(
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                task_type="classification",
            )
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

        def _shared_step(self, batch, stage: str) -> torch.Tensor:
            x = batch.x
            edge_index = batch.edge_index
            batch_idx = batch.batch
            y = batch.y.float().view(-1, 1)
            edge_weight = getattr(batch, "edge_weight", None)
            logits = self(x, edge_index, edge_weight, batch_idx)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            preds = torch.sigmoid(logits)
            metric_fn = getattr(self, f"{stage}_metric")
            metric_val = metric_fn(preds, y)
            batch_size = y.size(0)
            self.log(
                f"{stage}_loss",
                loss,
                on_step=False,
                on_epoch=True,
                prog_bar=stage != "train",
                batch_size=batch_size,
            )
            self.log(
                f"{stage}_metric",
                metric_val,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
            )
            return loss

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
        train_split=0.80,
        val_split=0.20,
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

        dataset_config = {}
        if hasattr(dataset, "rule"):
            dataset_config["rule"] = str(dataset.rule)
        if hasattr(dataset, "noise_std"):
            dataset_config["noise_std"] = dataset.noise_std
        if hasattr(dataset, "edge_dropout_prob"):
            dataset_config["edge_dropout_prob"] = dataset.edge_dropout_prob
        if hasattr(dataset, "edge_rewire_prob"):
            dataset_config["edge_rewire_prob"] = dataset.edge_rewire_prob

        def _hash_tensor(t):
            import hashlib

            return hashlib.md5(t.cpu().numpy().tobytes()).hexdigest()

        deep_checksum = ""
        for i in range(min(5, len(test_data))):
            if model_type in ["gcn", "alt"]:
                deep_checksum += _hash_tensor(test_data[i].x) + _hash_tensor(
                    test_data[i].edge_index
                )
            else:
                deep_checksum += _hash_tensor(test_data[i][0])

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
            "dataset_config": dataset_config,
            "deep_checksum": deep_checksum,
        }

        cache_key = hashlib.sha256(
            json.dumps(cache_dict, sort_keys=True).encode()
        ).hexdigest()
        cache_dir = "data/.results_cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"nb_{cache_key}.pt")

        if not ui_force_retrain.value and os.path.exists(cache_path):
            return torch.load(cache_path, weights_only=False, map_location="cpu")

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
        random.seed(seed)
        np.random.seed(seed)

        if model_type in ["gcn", "alt"]:
            train_loader = PyGDataLoader(
                train_data, batch_size=batch_size, shuffle=True, generator=generator
            )
            val_loader = PyGDataLoader(val_data, batch_size=batch_size, shuffle=False)
            test_loader = PyGDataLoader(test_data, batch_size=batch_size, shuffle=False)
        else:
            train_loader = StdDataLoader(
                train_data, batch_size=batch_size, shuffle=True, generator=generator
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
                learning_rate=lr,
                weight_decay=wd,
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
        elif model_type in ("cnn", "cnn_spectral", "cnn_kamada", "cnn_no_translation"):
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
                n_tokens=int(d**0.5),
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

        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        class MarimoProgressCallback(pl.Callback):
            def __init__(self, bar, max_epochs):
                self.bar = bar
                self.max_epochs = max_epochs
                self.history = {"loss": [], "val_loss": [], "val_acc": []}
                self.best_val_loss = float("inf")
                self.best_model_state = None

            def on_train_epoch_end(self, trainer, pl_module):
                loss = trainer.callback_metrics.get("train_loss")
                if loss is not None:
                    self.history["loss"].append(loss.item())

            def on_validation_epoch_end(self, trainer, pl_module):
                if trainer.sanity_checking:
                    return
                val_loss = trainer.callback_metrics.get("val_loss")
                val_acc = trainer.callback_metrics.get("val_metric")
                if val_loss is not None:
                    v_loss = val_loss.item()
                    self.history["val_loss"].append(v_loss)
                    if v_loss < self.best_val_loss:
                        self.best_val_loss = v_loss
                        self.best_model_state = copy.deepcopy(pl_module.state_dict())
                else:
                    v_loss = 0.0

                if val_acc is not None:
                    v_acc = val_acc.item()
                    self.history["val_acc"].append(v_acc)
                else:
                    v_acc = 0.0

                epoch = trainer.current_epoch + 1
                self.bar.update(
                    increment=1,
                    subtitle=f"Epoch {epoch}/{self.max_epochs} | Val Loss: {v_loss:.4f} | Val Acc: {v_acc:.4f}",
                )

        with mo.status.progress_bar(
            total=max_epochs,
            title=f"Training {model_type.upper()} ({num_params:,} params)",
            subtitle="Initializing...",
        ) as bar:
            marimo_cb = MarimoProgressCallback(bar, max_epochs)

            trainer = pl.Trainer(
                max_epochs=max_epochs,
                min_epochs=min_epochs,
                enable_progress_bar=False,
                enable_model_summary=False,
                logger=False,
                enable_checkpointing=False,
                accelerator="cpu",
                num_sanity_val_steps=0,
                callbacks=[
                    marimo_cb,
                    EarlyStopping(
                        monitor="val_loss",
                        patience=patience,
                        min_delta=1e-4,
                        mode="min",
                    ),
                ],
            )
            trainer.fit(
                model, train_dataloaders=train_loader, val_dataloaders=val_loader
            )

            if marimo_cb.best_model_state is not None:
                model.load_state_dict(marimo_cb.best_model_state)

            test_metrics = trainer.test(model, dataloaders=test_loader, verbose=False)
            test_acc = test_metrics[0].get("test_metric", 0.0) if test_metrics else 0.0

        results = (marimo_cb.history, num_params, test_acc)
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
    base_cnn_kamada_data,
    base_cnn_no_translation_data,
    base_cnn_spectral_data,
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
        if _model_name == "CNN (Spectral)":
            return ui_config_cnn.value, base_cnn_spectral_data, "cnn_spectral"
        if _model_name == "CNN (Kamada)":
            return ui_config_cnn.value, base_cnn_kamada_data, "cnn_kamada"
        if _model_name == "CNN (No Translation)":
            return (
                ui_config_cnn.value,
                base_cnn_no_translation_data,
                "cnn_no_translation",
            )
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
            "CNN (Spectral)": "red",
            "CNN (Kamada)": "darkred",
            "CNN (No Translation)": "brown",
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
    Label,
    generate_gcn_dataset,
    mo,
    np,
    torch,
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
        if _model_name == "CNN (Spectral)":
            return ui_config_cnn.value, "cnn_spectral"
        if _model_name == "CNN (Kamada)":
            return ui_config_cnn.value, "cnn_kamada"
        if _model_name == "CNN (No Translation)":
            return ui_config_cnn.value, "cnn_no_translation"
        return [], None

    _total_models = (
        len(size_sweep_vals)
        * ui_seeds.value
        * sum(len(_get_configs(m)[0]) for m in ui_models.value)
    )
    _models_done = 0

    de_results = {}

    with mo.status.progress_bar(
        total=_total_models,
        title="Data Efficiency Sweep",
        subtitle="0 models trained",
    ) as _main_bar:
        for _model_name in ui_models.value:
            de_results[_model_name] = {
                "mean_acc": [],
                "std_acc": [],
                "min_acc": [],
                "max_acc": [],
            }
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
                    elif _m_type == "cnn_spectral":
                        _data = translate_cnn_dataset(
                            f"data/_tmp_s_{_curr_seed}.pt",
                            f"data/_t_cnn_spectral_{_curr_seed}.pt",
                            graphMode="spectral",
                        )
                    elif _m_type == "cnn_kamada":
                        _data = translate_cnn_dataset(
                            f"data/_tmp_s_{_curr_seed}.pt",
                            f"data/_t_cnn_kamada_{_curr_seed}.pt",
                            graphMode="kamada",
                        )
                    elif _m_type == "cnn_no_translation":
                        _raw_data = torch.load(
                            f"data/_tmp_s_{_curr_seed}.pt", weights_only=False
                        )
                        _spatial_raw = [
                            (_item[0], _item[1], Label.SPATIAL) for _item in _raw_data
                        ]
                        torch.save(_spatial_raw, f"data/_tmp_s_spatial_{_curr_seed}.pt")
                        _data = translate_cnn_dataset(
                            f"data/_tmp_s_spatial_{_curr_seed}.pt",
                            f"data/_t_cnn_no_trans_{_curr_seed}.pt",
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
                de_results[_model_name]["mean_acc"].append(np.mean(_seed_accs))
                de_results[_model_name]["std_acc"].append(np.std(_seed_accs))
                de_results[_model_name]["min_acc"].append(np.min(_seed_accs))
                de_results[_model_name]["max_acc"].append(np.max(_seed_accs))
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
        "CNN (Spectral)": "red",
        "CNN (Kamada)": "darkred",
        "CNN (No Translation)": "brown",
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
    base_cnn_kamada_data,
    base_cnn_no_translation_data,
    base_cnn_spectral_data,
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
            return ui_config_gcn.options, base_pyg_data, "gcn"
        if _model_name == "AltGCN":
            return ui_config_gcn.options, base_pyg_data, "alt"
        if _model_name == "MLP":
            return ui_config_mlp.options, base_mlp_data, "mlp"
        if _model_name == "Transformer":
            return ui_config_transformer.options, base_transformer_data, "transformer"
        if _model_name == "RNN":
            return ui_config_rnn.options, base_rnn_data, "rnn"
        if _model_name == "CNN (Spectral)":
            return ui_config_cnn.options, base_cnn_spectral_data, "cnn_spectral"
        if _model_name == "CNN (Kamada)":
            return ui_config_cnn.options, base_cnn_kamada_data, "cnn_kamada"
        if _model_name == "CNN (No Translation)":
            return (
                ui_config_cnn.options,
                base_cnn_no_translation_data,
                "cnn_no_translation",
            )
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
                "min_acc": [],
                "max_acc": [],
            }

            for _target_params in _configs:
                _target_params = int(_target_params)
                _seed_accs = []
                for seed_idx in range(ui_seeds.value):
                    _, _params, test_acc = train_and_evaluate(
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
                expressivity_results[_model_name]["min_acc"].append(np.min(_seed_accs))
                expressivity_results[_model_name]["max_acc"].append(np.max(_seed_accs))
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
        "CNN (Spectral)": "red",
        "CNN (Kamada)": "darkred",
        "CNN (No Translation)": "brown",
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

    _ax.set_title("Expressivity Sweep: Accuracy vs. # of Trainable Parameters")
    _ax.set_xlabel("# of Trainable Parameters")
    _ax.set_ylabel("Test Accuracy")
    _ax.set_ylim(0, 1.05)
    _ax.set_xscale("log")
    _ax.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random Baseline")

    _ax.legend(loc="lower right")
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
    Label,
    generate_gcn_dataset,
    mo,
    np,
    torch,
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
    max_diff = 100.0
    _num_noise_steps = 5
    noise_sweep_vals = [0.0] + np.geomspace(1.0, max_diff, _num_noise_steps).tolist()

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
        if _model_name == "CNN (Spectral)":
            return ui_config_cnn.value, "cnn_spectral"
        if _model_name == "CNN (Kamada)":
            return ui_config_cnn.value, "cnn_kamada"
        if _model_name == "CNN (No Translation)":
            return ui_config_cnn.value, "cnn_no_translation"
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
            noise_results[_model_name] = {
                "mean_acc": [],
                "std_acc": [],
                "min_acc": [],
                "max_acc": [],
            }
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
                    elif _m_type == "cnn_spectral":
                        _data = translate_cnn_dataset(
                            f"data/_tmp_n_{_curr_seed}.pt",
                            f"data/_t_cnn_spectral_n_{_curr_seed}.pt",
                            graphMode="spectral",
                        )
                    elif _m_type == "cnn_kamada":
                        _data = translate_cnn_dataset(
                            f"data/_tmp_n_{_curr_seed}.pt",
                            f"data/_t_cnn_kamada_n_{_curr_seed}.pt",
                            graphMode="kamada",
                        )
                    elif _m_type == "cnn_no_translation":
                        _raw_data = torch.load(
                            f"data/_tmp_n_{_curr_seed}.pt", weights_only=False
                        )
                        _spatial_raw = [
                            (_item[0], _item[1], Label.SPATIAL) for _item in _raw_data
                        ]
                        torch.save(_spatial_raw, f"data/_tmp_n_spatial_{_curr_seed}.pt")
                        _data = translate_cnn_dataset(
                            f"data/_tmp_n_spatial_{_curr_seed}.pt",
                            f"data/_t_cnn_no_trans_n_{_curr_seed}.pt",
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
                noise_results[_model_name]["min_acc"].append(np.min(_seed_accs))
                noise_results[_model_name]["max_acc"].append(np.max(_seed_accs))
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
        "CNN (Spectral)": "red",
        "CNN (Kamada)": "darkred",
        "CNN (No Translation)": "brown",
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
    _ax1.legend(loc="lower right")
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
    Label,
    generate_gcn_dataset,
    mo,
    np,
    torch,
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
    max_noise = 0.25
    _num_noise_steps = 5
    topo_sweep_vals = [0.0] + np.geomspace(
        max_noise / _num_noise_steps, max_noise, _num_noise_steps
    ).tolist()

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
        if _model_name == "CNN (Spectral)":
            return ui_config_cnn.value, "cnn_spectral"
        if _model_name == "CNN (Kamada)":
            return ui_config_cnn.value, "cnn_kamada"
        if _model_name == "CNN (No Translation)":
            return ui_config_cnn.value, "cnn_no_translation"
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
            drop_results[_model_name] = {
                "mean_acc": [],
                "std_acc": [],
                "min_acc": [],
                "max_acc": [],
            }
            rewire_results[_model_name] = {
                "mean_acc": [],
                "std_acc": [],
                "min_acc": [],
                "max_acc": [],
            }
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
                    elif _m_type == "cnn_spectral":
                        _data = translate_cnn_dataset(
                            "data/_tmp_topo_d.pt",
                            "data/_t_topo_cnn_spectral_d.pt",
                            graphMode="spectral",
                        )
                    elif _m_type == "cnn_kamada":
                        _data = translate_cnn_dataset(
                            "data/_tmp_topo_d.pt",
                            "data/_t_topo_cnn_kamada_d.pt",
                            graphMode="kamada",
                        )
                    elif _m_type == "cnn_no_translation":
                        _raw_data = torch.load(
                            "data/_tmp_topo_d.pt", weights_only=False
                        )
                        _spatial_raw = [
                            (_item[0], _item[1], Label.SPATIAL) for _item in _raw_data
                        ]
                        torch.save(_spatial_raw, "data/_tmp_topo_d_spatial.pt")
                        _data = translate_cnn_dataset(
                            "data/_tmp_topo_d_spatial.pt",
                            "data/_t_topo_cnn_no_trans_d.pt",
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
                drop_results[_model_name]["min_acc"].append(np.min(_seed_accs))
                drop_results[_model_name]["max_acc"].append(np.max(_seed_accs))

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
                    elif _m_type == "cnn_spectral":
                        _data = translate_cnn_dataset(
                            "data/_tmp_topo_r.pt",
                            "data/_t_topo_cnn_spectral_r.pt",
                            graphMode="spectral",
                        )
                    elif _m_type == "cnn_kamada":
                        _data = translate_cnn_dataset(
                            "data/_tmp_topo_r.pt",
                            "data/_t_topo_cnn_kamada_r.pt",
                            graphMode="kamada",
                        )
                    elif _m_type == "cnn_no_translation":
                        _raw_data = torch.load(
                            "data/_tmp_topo_r.pt", weights_only=False
                        )
                        _spatial_raw = [
                            (_item[0], _item[1], Label.SPATIAL) for _item in _raw_data
                        ]
                        torch.save(_spatial_raw, "data/_tmp_topo_r_spatial.pt")
                        _data = translate_cnn_dataset(
                            "data/_tmp_topo_r_spatial.pt",
                            "data/_t_topo_cnn_no_trans_r.pt",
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
                rewire_results[_model_name]["min_acc"].append(np.min(_seed_accs))
                rewire_results[_model_name]["max_acc"].append(np.max(_seed_accs))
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
        "CNN (Spectral)": "red",
        "CNN (Kamada)": "darkred",
        "CNN (No Translation)": "brown",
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
    _ax1.legend(loc="lower right")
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
    _ax2.legend(loc="lower right")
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
    Label,
    generate_gcn_dataset,
    mo,
    np,
    torch,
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
    ui_max_epochs,
    ui_min_epochs,
    ui_models,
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

    lr_labels = ["1e-2", "5e-3", "1e-3", "5e-4"]
    wd_labels = ["1e-2", "1e-3", "1e-4", "1e-5"]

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
        if _model_name == "CNN (Spectral)":
            return ui_config_cnn.value, "cnn_spectral"
        if _model_name == "CNN (Kamada)":
            return ui_config_cnn.value, "cnn_kamada"
        if _model_name == "CNN (No Translation)":
            return ui_config_cnn.value, "cnn_no_translation"
        return [], None

    _total_models = (
        len(sweep_wds)
        * len(sweep_lrs)
        * sum(len(_get_configs(m)[0]) for m in ui_models.value)
    )
    _models_done = 0

    hm_results = {}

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

        for _model_name in ui_models.value:
            hm_results[_model_name] = {}
            _configs, _m_type = _get_configs(_model_name)

            if not _configs:
                continue

            if _m_type in ["gcn", "alt"]:
                _data = translate_gcn_dataset(
                    "data/_tmp_opt.pt", f"data/_opt_pyg_{_m_type}.pt"
                )
            elif _m_type == "mlp":
                _data = translate_mlp_example_dataset(
                    "data/_tmp_opt.pt", "data/_opt_mlp.pt"
                )
            elif _m_type == "cnn_spectral":
                _data = translate_cnn_dataset(
                    "data/_tmp_opt.pt",
                    "data/_opt_cnn_spectral.pt",
                    graphMode="spectral",
                )
            elif _m_type == "cnn_kamada":
                _data = translate_cnn_dataset(
                    "data/_tmp_opt.pt", "data/_opt_cnn_kamada.pt", graphMode="kamada"
                )
            elif _m_type == "cnn_no_translation":
                _raw_data = torch.load(
                    "data/_tmp_opt.pt", weights_only=False, map_location="cpu"
                )
                _spatial_raw = [
                    (_item[0], _item[1], Label.SPATIAL) for _item in _raw_data
                ]
                torch.save(_spatial_raw, "data/_tmp_opt_spatial.pt")
                _data = translate_cnn_dataset(
                    "data/_tmp_opt_spatial.pt",
                    "data/_opt_cnn_no_trans.pt",
                )
            elif _m_type == "rnn":
                _data = translate_rnn_dataset("data/_tmp_opt.pt", "data/_opt_rnn.pt")
            elif _m_type == "transformer":
                _data = translate_transformer_dataset(
                    "data/_tmp_opt.pt", "data/_opt_transformer.pt"
                )

            for _target_params in _configs:
                _target_params = int(_target_params)
                _matrix = np.zeros((len(sweep_wds), len(sweep_lrs)))

                for _i, _wd in enumerate(sweep_wds):
                    for _j, _lr in enumerate(sweep_lrs):
                        _, _, _test_acc = train_and_evaluate(
                            _data,
                            _target_params=_target_params,
                            max_epochs=ui_max_epochs.value,
                            min_epochs=ui_min_epochs.value,
                            patience=ui_patience.value,
                            lr=_lr,
                            wd=_wd,
                            train_split=ui_train_split.value,
                            val_split=ui_val_split.value,
                            test_size=ui_test_size.value,
                            num_samples=ui_samples.value,
                            model_type=_m_type,
                            alt_conv=ui_alt_conv.value
                            if _m_type == "alt"
                            else "GINConv",
                            d=ui_d.value,
                            seed=42,
                            dropout=ui_dropout.value,
                            batch_size=ui_batch_size.value,
                        )
                        _matrix[_i, _j] = _test_acc
                        _models_done += 1
                        _main_bar.update(
                            increment=1,
                            subtitle=f"{_models_done}/{_total_models} models trained",
                        )
                hm_results[_model_name][_target_params] = _matrix
    return hm_results, lr_labels, sweep_lrs, sweep_wds, wd_labels


@app.cell
def _(
    hm_results,
    lr_labels,
    np,
    plt,
    sweep_lrs,
    sweep_wds,
    ui_alt_conv,
    wd_labels,
):
    _total_plots = sum(len(configs) for configs in hm_results.values())

    _cols = min(3, _total_plots)
    _rows = int(np.ceil(_total_plots / _cols))
    _fig, _axes = plt.subplots(_rows, _cols, figsize=(6 * _cols, 5 * _rows))

    if _total_plots == 1:
        _axes = [_axes]
    else:
        _axes = _axes.flatten()

    _colors_map = {
        "GCN": "Purples",
        "AltGCN": "GnBu",
        "MLP": "Greys",
        "Transformer": "Blues",
        "RNN": "Oranges",
        "CNN (Spectral)": "Reds",
        "CNN (Kamada)": "OrRd",
        "CNN (No Translation)": "copper",
    }

    _idx = 0
    for _model_name, _configs_dict in hm_results.items():
        for _target_params, _matrix in _configs_dict.items():
            _ax = _axes[_idx]
            _title = ui_alt_conv.value if _model_name == "AltGCN" else _model_name
            _cmap = _colors_map.get(_model_name, "viridis")

            _im = _ax.imshow(_matrix, cmap=_cmap, origin="lower", vmin=0.4, vmax=1.0)
            _ax.set_xticks(np.arange(len(sweep_lrs)))
            _ax.set_yticks(np.arange(len(sweep_wds)))
            _ax.set_xticklabels(lr_labels)
            _ax.set_yticklabels(wd_labels)
            _ax.set_xlabel("Learning Rate")
            _ax.set_ylabel("Weight Decay")
            _ax.set_title(f"{_title} (Params: {_target_params})")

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
            _idx += 1

    for _i in range(_idx, len(_axes)):
        _fig.delaxes(_axes[_i])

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
    Label,
    generate_gcn_dataset,
    mo,
    np,
    torch,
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
        if _model_name == "CNN (Spectral)":
            return ui_config_cnn.value, "cnn_spectral"
        if _model_name == "CNN (Kamada)":
            return ui_config_cnn.value, "cnn_kamada"
        if _model_name == "CNN (No Translation)":
            return ui_config_cnn.value, "cnn_no_translation"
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
                        elif _m_type == "cnn_spectral":
                            _data = translate_cnn_dataset(
                                "data/_tmp_v_raw.pt",
                                "data/_tmp_v_cnn_spectral.pt",
                                graphMode="spectral",
                            )
                        elif _m_type == "cnn_kamada":
                            _data = translate_cnn_dataset(
                                "data/_tmp_v_raw.pt",
                                "data/_tmp_v_cnn_kamada.pt",
                                graphMode="kamada",
                            )
                        elif _m_type == "cnn_no_translation":
                            _raw_data = torch.load(
                                "data/_tmp_v_raw.pt", weights_only=False
                            )
                            _spatial_raw = [
                                (_item[0], _item[1], Label.SPATIAL)
                                for _item in _raw_data
                            ]
                            torch.save(_spatial_raw, "data/_tmp_v_raw_spatial.pt")
                            _data = translate_cnn_dataset(
                                "data/_tmp_v_raw_spatial.pt",
                                "data/_tmp_v_cnn_no_trans.pt",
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
            "CNN (Spectral)": "red",
            "CNN (Kamada)": "darkred",
            "CNN (No Translation)": "brown",
        }

        # use the rules keys from the first model evaluated
        first_model = list(rule_results.keys())[0]
        _names = list(rule_results[first_model]["mean_acc"].keys())
        _x = np.arange(len(_names))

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
                _x + offsets[_i],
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
    ### 9.5 Stage Results
    """)
    return


@app.cell
def _(
    TopologyRule,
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
    ui_seeds,
    ui_test_size,
    ui_train_split,
    ui_val_split,
    ui_wd,
):
    stage_rules = [
        (
            "Stage 1a\n(Alg. 7)",
            TopologyRule.V3_ISOMORPHIC_CONTIGUOUS_VS_FRAGMENTED,
        ),
        ("Stage 1b\n(Alg. 8)", TopologyRule.V6_DIFF_TOPOLOGY_ASSORTATIVITY),
        ("Stage 2\n(Alg. 9)", TopologyRule.V12_DYN_NEIGHBORHOOD_DENSITY),
        ("Stage 3a\n(Alg. 10)", TopologyRule.V22_INFORMATION_BOTTLENECK),
        ("Stage 3b\n(Alg. 1)", TopologyRule.V23_STOCHASTIC_SMURFING),
    ]

    def _get_stage_configs(_model_name):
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
        if _model_name == "CNN (Spectral)":
            return ui_config_cnn.value, "cnn_spectral"
        if _model_name == "CNN (Kamada)":
            return ui_config_cnn.value, "cnn_kamada"
        if _model_name == "CNN (No Translation)":
            return ui_config_cnn.value, "cnn_no_translation"
        return [], None

    _total_models = len(stage_rules) * ui_seeds.value * len(ui_models.value)
    _models_done = 0

    stage_results = {}

    with mo.status.progress_bar(
        total=_total_models,
        title="Collecting Stage-by-Stage Results (Dataset Size: 4096)",
    ) as _main_bar:
        for _model_name in ui_models.value:
            stage_results[_model_name] = {
                "mean_acc": [],
                "std_acc": [],
                "min_acc": [],
                "max_acc": [],
            }
            _configs, _m_type = _get_stage_configs(_model_name)
            _target_params = int(_configs[-1]) if _configs else 0

            for stage_name, rule in stage_rules:
                _seed_accs = []
                for _seed_idx in range(ui_seeds.value):
                    _curr_seed = 42 + _seed_idx

                    generate_gcn_dataset(
                        rule=rule,
                        num_samples=4096 + ui_test_size.value,
                        save_path=f"data/_tmp_stage_{_curr_seed}.pt",
                        noise_std=ui_noise.value,
                        edge_dropout_prob=ui_edge_dropout.value,
                        edge_rewire_prob=ui_edge_rewire.value,
                        d=ui_d.value,
                        seed=_curr_seed,
                    )

                    if _m_type in ["gcn", "alt"]:
                        _data = translate_gcn_dataset(
                            f"data/_tmp_stage_{_curr_seed}.pt",
                            f"data/_t_stage_gcn_{_curr_seed}.pt",
                        )
                    elif _m_type == "mlp":
                        _data = translate_mlp_example_dataset(
                            f"data/_tmp_stage_{_curr_seed}.pt",
                            f"data/_t_stage_mlp_{_curr_seed}.pt",
                        )
                    elif _m_type == "cnn_spectral":
                        _data = translate_cnn_dataset(
                            f"data/_tmp_stage_{_curr_seed}.pt",
                            f"data/_t_stage_cnn_spectral_{_curr_seed}.pt",
                            graphMode="spectral",
                        )
                    elif _m_type == "cnn_kamada":
                        _data = translate_cnn_dataset(
                            f"data/_tmp_stage_{_curr_seed}.pt",
                            f"data/_t_stage_cnn_kamada_{_curr_seed}.pt",
                            graphMode="kamada",
                        )
                    elif _m_type == "transformer":
                        _data = translate_transformer_dataset(
                            f"data/_tmp_stage_{_curr_seed}.pt",
                            f"data/_t_stage_transformer_{_curr_seed}.pt",
                        )
                    elif _m_type == "rnn":
                        _data = translate_rnn_dataset(
                            f"data/_tmp_stage_{_curr_seed}.pt",
                            f"data/_t_stage_rnn_{_curr_seed}.pt",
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
                        num_samples=4096,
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

                stage_results[_model_name]["mean_acc"].append(np.mean(_seed_accs))
                stage_results[_model_name]["std_acc"].append(np.std(_seed_accs))
                stage_results[_model_name]["min_acc"].append(np.min(_seed_accs))
                stage_results[_model_name]["max_acc"].append(np.max(_seed_accs))
    return (stage_results,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 10. Scalability (Vector Dimension Sweep)
    """)
    return


@app.cell
def _(
    Label,
    config,
    generate_gcn_dataset,
    mo,
    np,
    torch,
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
        if _model_name == "CNN (Spectral)":
            return ui_config_cnn.value, "cnn_spectral"
        if _model_name == "CNN (Kamada)":
            return ui_config_cnn.value, "cnn_kamada"
        if _model_name == "CNN (No Translation)":
            return ui_config_cnn.value, "cnn_no_translation"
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
                config.data.input_dim = _d_val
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
                    elif _m_type == "cnn_spectral":
                        _data = translate_cnn_dataset(
                            "data/_tmp_d.pt",
                            "data/_t_cnn_spectral_d.pt",
                            graphMode="spectral",
                        )
                    elif _m_type == "cnn_kamada":
                        _data = translate_cnn_dataset(
                            "data/_tmp_d.pt",
                            "data/_t_cnn_kamada_d.pt",
                            graphMode="kamada",
                        )
                    elif _m_type == "cnn_no_translation":
                        _raw_data = torch.load(
                            "data/_tmp_d.pt", weights_only=False, map_location="cpu"
                        )
                        _spatial_raw = [
                            (_item[0], _item[1], Label.SPATIAL) for _item in _raw_data
                        ]
                        torch.save(_spatial_raw, "data/_tmp_d_spatial.pt")
                        _data = translate_cnn_dataset(
                            "data/_tmp_d_spatial.pt",
                            "data/_t_cnn_no_trans_d.pt",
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
    config.data.input_dim = ui_d.value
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
        "CNN (Spectral)": "red",
        "CNN (Kamada)": "darkred",
        "CNN (No Translation)": "brown",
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 11. FLOPs
    """)
    return


@app.cell
def _(
    AttentionOnlyEncoderLayer,
    CNN,
    GATConv,
    GCN,
    GCNConv,
    GraphConv,
    MLP,
    PyGDataLoader,
    RNN,
    SAGEConv,
    StdDataLoader,
    Transformer,
    base_cnn_spectral_data,
    base_mlp_data,
    base_pyg_data,
    base_rnn_data,
    base_transformer_data,
    config,
    expressivity_results,
    get_model_complexity_info,
    os,
    sys,
    torch,
    ui_config_cnn,
    ui_config_gcn,
    ui_config_mlp,
    ui_config_rnn,
    ui_config_transformer,
    warnings,
):
    flops_results = {}

    pyg_batch = next(iter(PyGDataLoader([base_pyg_data[0]], batch_size=1)))
    mlp_batch = next(iter(StdDataLoader([base_mlp_data[0]], batch_size=1)))
    cnn_batch = next(iter(StdDataLoader([base_cnn_spectral_data[0]], batch_size=1)))
    rnn_batch = next(iter(StdDataLoader([base_rnn_data[0]], batch_size=1)))
    tf_batch = next(iter(StdDataLoader([base_transformer_data[0]], batch_size=1)))

    for _model_name, _res in expressivity_results.items():
        flops_results[_model_name] = {
            "_configs": [],
            "mean_acc": _res["mean_acc"],
            "std_acc": _res["std_acc"],
        }

        options = []
        if _model_name == "GCN" or _model_name == "AltGCN":
            options = ui_config_gcn.options
        elif _model_name == "MLP":
            options = ui_config_mlp.options
        elif "CNN" in _model_name:
            options = ui_config_cnn.options
        elif _model_name == "RNN":
            options = ui_config_rnn.options
        elif _model_name == "Transformer":
            options = ui_config_transformer.options

        for target_params in options:
            tp = int(target_params)
            model = None

            if _model_name == "GCN" or _model_name == "AltGCN":
                if tp in config.gcn.sweep:
                    hyperparams = config.gcn.sweep[tp]
                    model = GCN(
                        node_dim=1,
                        hidden_dims=hyperparams.hidden_dims,
                        learning_rate=config.training.learning_rate,
                        weight_decay=config.training.weight_decay,
                    )
                    model.example_input_array = (
                        pyg_batch.x,
                        pyg_batch.edge_index,
                        getattr(pyg_batch, "edge_weight", None),
                        pyg_batch.batch,
                    )

            elif _model_name == "MLP":
                if tp in config.mlp.sweep:
                    hyperparams = config.mlp.sweep[tp]
                    model = MLP(
                        input_dim=64,
                        hidden_dims=hyperparams.hidden_dims,
                        learning_rate=config.training.learning_rate,
                        weight_decay=config.training.weight_decay,
                    )
                    model.example_input_array = mlp_batch[0]

            elif "CNN" in _model_name:
                if tp in config.cnn.sweep:
                    hyperparams = config.cnn.sweep[tp]
                    model = CNN(
                        in_channels=1,
                        hidden_dims=hyperparams.hidden_dims,
                        learning_rate=config.training.learning_rate,
                        weight_decay=config.training.weight_decay,
                    )
                    model.example_input_array = cnn_batch[0]

            elif _model_name == "RNN":
                if tp in config.rnn.sweep:
                    hyperparams = config.rnn.sweep[tp]
                    model = RNN(
                        input_dim=64,
                        hidden_dim=hyperparams.hidden_dim,
                        num_layers=hyperparams.num_layers,
                        archetype="relational",
                        learning_rate=config.training.learning_rate,
                        weight_decay=config.training.weight_decay,
                    )
                    model.example_input_array = rnn_batch[0]

            elif _model_name == "Transformer":
                if tp in config.transformer.sweep:
                    hyperparams = config.transformer.sweep[tp]
                    model = Transformer(
                        input_dim=64,
                        n_tokens=8,
                        d_model=hyperparams.d_model,
                        n_heads=hyperparams.n_heads,
                        n_layers=hyperparams.n_layers,
                        dim_feedforward=hyperparams.dim_feedforward,
                        learning_rate=config.training.learning_rate,
                        weight_decay=config.training.weight_decay,
                    )
                    model.example_input_array = tf_batch[0]

            if model is not None:

                def pyg_flops_counter_hook(module, input, output):
                    try:
                        args = (
                            input[0]
                            if (
                                isinstance(input, tuple)
                                and len(input) == 1
                                and isinstance(input[0], tuple)
                            )
                            else input
                        )
                        x = args[0]
                        edge_index = args[1]
                        if isinstance(x, torch.Tensor) and isinstance(
                            edge_index, torch.Tensor
                        ):
                            N = x.size(0)
                            E = edge_index.size(1)
                            in_c = getattr(module, "in_channels", x.size(-1))
                            out_c = getattr(module, "out_channels", output.size(-1))
                            module.__flops__ += int((N * in_c * out_c) + (E * out_c))
                    except Exception:
                        pass

                def transformer_attn_hook(module, input, output):
                    try:
                        args = (
                            input[0]
                            if (
                                isinstance(input, tuple)
                                and len(input) == 1
                                and isinstance(input[0], tuple)
                            )
                            else input
                        )
                        src = args[0]
                        if isinstance(src, torch.Tensor):
                            N = src.size(1)
                            C = src.size(2)
                            macs = (4 * N * (C**2)) + (2 * (N**2) * C)
                            module.__flops__ += int(macs)
                    except Exception:
                        pass

                real_batch = model.example_input_array

                if _model_name in ["GCN", "AltGCN"]:

                    def input_constructor(_):
                        return {
                            "x": real_batch[0],
                            "edge_index": real_batch[1],
                            "edge_weight": real_batch[2],
                            "batch": real_batch[3],
                        }
                else:

                    def input_constructor(_):
                        return {"x": real_batch}

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with open(os.devnull, "w") as devnull:
                        old_stdout = sys.stdout
                        sys.stdout = devnull
                        try:
                            macs, _ = get_model_complexity_info(
                                model,
                                (1,),
                                as_strings=False,
                                print_per_layer_stat=False,
                                input_constructor=input_constructor,
                                custom_modules_hooks={
                                    GCNConv: pyg_flops_counter_hook,
                                    GATConv: pyg_flops_counter_hook,
                                    SAGEConv: pyg_flops_counter_hook,
                                    GraphConv: pyg_flops_counter_hook,
                                    AttentionOnlyEncoderLayer: transformer_attn_hook,
                                },
                            )
                        finally:
                            sys.stdout = old_stdout

                inference_flops = macs * 2
                flops_results[_model_name]["_configs"].append(inference_flops)
            else:
                flops_results[_model_name]["_configs"].append(None)
    return (flops_results,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 12. Research Paper Plots
    """)
    return


@app.cell
def _(
    de_results,
    drop_results,
    expressivity_results,
    flops_results,
    noise_results,
    noise_sweep_vals,
    np,
    plt,
    rewire_results,
    size_sweep_vals,
    stage_results,
    stats,
    topo_sweep_vals,
    ui_seeds,
):
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "font.size": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.figsize": (4, 3),
            "lines.linewidth": 1.5,
            "lines.markersize": 4,
            "grid.alpha": 0.3,
        }
    ):
        colors = {
            "GCN": "purple",
            "MLP": "gray",
            "Transformer": "blue",
            "RNN": "orange",
            "CNN (Kamada)": "darkred",
            "CNN (Spectral)": "red",
        }

        def plot_ieee_pdf(
            results_dict,
            xlabel,
            ylabel,
            filename,
            global_sweep_vals=None,
            is_expressivity=False,
            x_log=False,
        ):
            fig, ax = plt.subplots()

            for model_name, res in results_dict.items():
                if model_name not in colors:
                    continue

                mean = np.array(res["mean_acc"])
                std = np.array(res["std_acc"])
                color = colors[model_name]

                _n_seeds = ui_seeds.value
                _t_stat = stats.t.ppf(0.975, df=_n_seeds - 1)
                _ci = _t_stat * (std / np.sqrt(_n_seeds))

                if is_expressivity:
                    x = np.array(res["_configs"])
                else:
                    x = np.array(global_sweep_vals)

                ax.plot(x, mean, marker="o", color=color, label=model_name)
                ax.fill_between(
                    x,
                    np.clip(mean - _ci, 0.0, 1.0),
                    np.clip(mean + _ci, 0.0, 1.0),
                    color=color,
                    alpha=0.2,
                )

            if x_log:
                ax.set_xscale("log")

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_ylim(0, 1.05)
            ax.axhline(0.5, color="black", linestyle="--", alpha=0.5, label="Random")

            ax.legend(loc="lower right", ncol=2)
            ax.grid(True)

            fig.tight_layout()
            fig.savefig(filename, format="pdf", bbox_inches="tight")
            return fig

        # 1. Expressivity
        _fig1 = plot_ieee_pdf(
            expressivity_results,
            "# of Trainable Parameters",
            "Test Accuracy",
            "expressivity.pdf",
            is_expressivity=True,
            x_log=True,
        )

        # 2. Data Efficiency
        _fig2 = plot_ieee_pdf(
            de_results,
            "Sample Size",
            "Test Accuracy",
            "data_efficiency.pdf",
            global_sweep_vals=size_sweep_vals,
            x_log=True,
        )

        # 3. Feature Noise
        _fig3 = plot_ieee_pdf(
            noise_results,
            "Feature Noise $\sigma$",
            "Test Accuracy",
            "feature_noise.pdf",
            global_sweep_vals=noise_sweep_vals,
        )

        # 4. Edge Dropout
        _fig4 = plot_ieee_pdf(
            drop_results,
            "Edge Dropout Probability",
            "Test Accuracy",
            "edge_dropout.pdf",
            global_sweep_vals=topo_sweep_vals,
        )

        # 5. Edge Rewiring
        _fig5 = plot_ieee_pdf(
            rewire_results,
            "Edge Rewire Probability",
            "Test Accuracy",
            "edge_rewiring.pdf",
            global_sweep_vals=topo_sweep_vals,
        )

        # 6. FLOPs Plot
        _fig6 = plot_ieee_pdf(
            flops_results,
            "Forward-Pass FPOs",
            "Test Accuracy",
            "computational_efficiency.pdf",
            is_expressivity=True,
            x_log=True,
        )

        _fig_stages, _ax_stages = plt.subplots()

        stages = [
            "Stage 1a\n(Alg. 7)",
            "Stage 1b\n(Alg. 8)",
            "Stage 2\n(Alg. 9)",
            "Stage 3\n(Alg. 10)",
            "Stage 4\n(Alg. 1)",
        ]
        _x_stages = np.arange(len(stages))

        for _model_name, _res in stage_results.items():
            if _model_name not in colors:
                continue

            _mean = np.array(_res["mean_acc"])
            _std = np.array(_res["std_acc"])
            _color = colors[_model_name]

            _std = np.array(_res["std_acc"])
            _n_seeds = ui_seeds.value
            _t_stat = stats.t.ppf(0.975, df=_n_seeds - 1)
            _ci = _t_stat * (_std / np.sqrt(_n_seeds))

            _ax_stages.plot(
                _x_stages, _mean, marker="o", color=_color, label=_model_name
            )
            _ax_stages.fill_between(
                _x_stages,
                np.clip(_mean - _ci, 0.0, 1.0),
                np.clip(_mean + _ci, 0.0, 1.0),
                color=_color,
                alpha=0.2,
            )

        _ax_stages.set_xticks(_x_stages)
        _ax_stages.set_xticklabels(stages)
        _ax_stages.set_ylabel("Test Accuracy")
        _ax_stages.set_ylim(0, 1.05)
        _ax_stages.axhline(
            0.5, color="black", linestyle="--", alpha=0.5, label="Random"
        )

        _ax_stages.legend(loc="lower right", ncol=2)
        _ax_stages.grid(True)

        _fig_stages.tight_layout()
        _fig_stages.savefig("stage_evolution.pdf", format="pdf", bbox_inches="tight")

    _fig1, _fig2, _fig3, _fig4, _fig5, _fig6, _fig_stages
    return (colors,)


@app.cell
def _(colors, expressivity_results, pd):
    data = []
    for _model_name, _res in expressivity_results.items():
        if _model_name not in colors:
            continue

        for real_params, mean_acc, std_acc, min_acc, max_acc in zip(
            _res["_configs"],
            _res["mean_acc"],
            _res["std_acc"],
            _res.get("min_acc", []),
            _res.get("max_acc", []),
        ):
            _p_int = int(real_params)

            if mean_acc >= 0.90:
                acc_str = f"$\\mathbf{{{mean_acc * 100:.1f} \\pm {std_acc * 100:.1f}}}$"
                min_max_str = (
                    f"$\\mathbf{{[{min_acc * 100:.1f}, {max_acc * 100:.1f}]}}$"
                )
            else:
                acc_str = f"${mean_acc * 100:.1f} \\pm {std_acc * 100:.1f}$"
                min_max_str = f"$[{min_acc * 100:.1f}, {max_acc * 100:.1f}]$"

            data.append(
                {
                    "Model": _model_name,
                    "# of Trainable Parameters": f"${_p_int:,}$".replace(",", r"\,")
                    if _p_int >= 10000
                    else f"${_p_int}$",
                    "_sort_params": _p_int,
                    "Test Accuracy (\%)": acc_str,
                    "Range (\%)": min_max_str,
                }
            )

    df = pd.DataFrame(data)

    df = df.sort_values(by=["Model", "_sort_params"])
    df = df.drop(columns=["_sort_params"])

    df = df.set_index(["Model", "# of Trainable Parameters"])

    latex_code = df.style.to_latex(
        column_format="llcc",
        hrules=True,
        multirow_align="c",
        clines="skip-last;data",
    )

    lines = latex_code.split("\n")
    for i, line in enumerate(lines):
        if "Test Accuracy" in line and "Range" in line and line.startswith(" &"):
            if i + 1 < len(lines) and "Model" in lines[i + 1]:
                lines[i] = (
                    "Model & \\# of Trainable Parameters & Test Accuracy (\\%) & Range (\\%) \\\\"
                )
                lines.pop(i + 1)
                break
    latex_code = "\n".join(lines)

    latex_code = latex_code.replace("\\cline{1-4}", "\\midrule")

    latex_code = latex_code.replace("\\midrule\n\\bottomrule", "\\bottomrule")

    with open("main_results_table.tex", "w") as f:
        f.write(latex_code)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 13. Ablation Studies (Appendix)
    """)
    return


@app.cell
def _(
    generate_gcn_dataset,
    mo,
    np,
    plt,
    stats,
    train_and_evaluate,
    translate_gcn_dataset,
    ui_alt_conv,
    ui_batch_size,
    ui_d,
    ui_dropout,
    ui_edge_dropout,
    ui_edge_rewire,
    ui_lr,
    ui_max_epochs,
    ui_min_epochs,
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
    _target_params = 100
    _m_type = "gcn"

    # Sweep settings
    _size_sweep_vals = [2**i for i in range(5, 13)]  # 32 to 4096
    _num_noise_steps = 5
    _noise_sweep_vals = [0.0] + np.geomspace(1.0, 100.0, _num_noise_steps).tolist()
    _max_noise = 0.25
    _topo_sweep_vals = [0.0] + np.geomspace(
        _max_noise / _num_noise_steps, _max_noise, _num_noise_steps
    ).tolist()

    _de_res = {"mean_acc": [], "std_acc": []}
    _noise_res = {"mean_acc": [], "std_acc": []}
    _drop_res = {"mean_acc": [], "std_acc": []}
    _rewire_res = {"mean_acc": [], "std_acc": []}

    _total_runs = (
        len(_size_sweep_vals) + len(_noise_sweep_vals) + len(_topo_sweep_vals) * 2
    ) * ui_seeds.value

    _runs_done = 0

    with mo.status.progress_bar(
        total=_total_runs, title="GCN Ablation Sweeps (100 Params)"
    ) as _bar:
        # 1. Data Efficiency
        for _s in _size_sweep_vals:
            _accs = []
            for _seed_idx in range(ui_seeds.value):
                _curr_seed = 42 + _seed_idx
                generate_gcn_dataset(
                    rule=ui_rule.value,
                    num_samples=_s + ui_test_size.value,
                    save_path=f"data/_tmp_a_s_{_curr_seed}.pt",
                    noise_std=ui_noise.value,
                    edge_dropout_prob=ui_edge_dropout.value,
                    edge_rewire_prob=ui_edge_rewire.value,
                    d=ui_d.value,
                    seed=_curr_seed,
                )
                _data = translate_gcn_dataset(
                    f"data/_tmp_a_s_{_curr_seed}.pt",
                    f"data/_t_a_s_{_curr_seed}.pt",
                )
                _, _, _acc = train_and_evaluate(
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
                    seed=_curr_seed,
                    dropout=ui_dropout.value,
                    batch_size=ui_batch_size.value,
                )
                _accs.append(_acc)
                _runs_done += 1
                _bar.update(1, subtitle=f"Data Efficiency: {_runs_done}/{_total_runs}")
            _de_res["mean_acc"].append(np.mean(_accs))
            _de_res["std_acc"].append(np.std(_accs))

        # 2. Noise Sweep
        for _n in _noise_sweep_vals:
            _accs = []
            for _seed_idx in range(ui_seeds.value):
                _curr_seed = 42 + _seed_idx
                generate_gcn_dataset(
                    rule=ui_rule.value,
                    num_samples=ui_samples.value + ui_test_size.value,
                    save_path=f"data/_tmp_a_n_{_curr_seed}.pt",
                    noise_std=_n,
                    edge_dropout_prob=ui_edge_dropout.value,
                    edge_rewire_prob=ui_edge_rewire.value,
                    d=ui_d.value,
                    seed=_curr_seed,
                )
                _data = translate_gcn_dataset(
                    f"data/_tmp_a_n_{_curr_seed}.pt",
                    f"data/_t_a_n_{_curr_seed}.pt",
                )
                _, _, _acc = train_and_evaluate(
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
                _accs.append(_acc)
                _runs_done += 1
                _bar.update(1, subtitle=f"Noise Sweep: {_runs_done}/{_total_runs}")
            _noise_res["mean_acc"].append(np.mean(_accs))
            _noise_res["std_acc"].append(np.std(_accs))

        # 3. Edge Dropout
        for _t in _topo_sweep_vals:
            _accs = []
            for _seed_idx in range(ui_seeds.value):
                _curr_seed = 42 + _seed_idx
                generate_gcn_dataset(
                    rule=ui_rule.value,
                    num_samples=ui_samples.value + ui_test_size.value,
                    save_path=f"data/_tmp_a_d_{_curr_seed}.pt",
                    noise_std=ui_noise.value,
                    edge_dropout_prob=_t,
                    edge_rewire_prob=0.0,
                    d=ui_d.value,
                    seed=_curr_seed,
                )
                _data = translate_gcn_dataset(
                    f"data/_tmp_a_d_{_curr_seed}.pt",
                    f"data/_t_a_d_{_curr_seed}.pt",
                )
                _, _, _acc = train_and_evaluate(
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
                _accs.append(_acc)
                _runs_done += 1
                _bar.update(1, subtitle=f"Dropout Sweep: {_runs_done}/{_total_runs}")
            _drop_res["mean_acc"].append(np.mean(_accs))
            _drop_res["std_acc"].append(np.std(_accs))

        # 4. Edge Rewiring
        for _t in _topo_sweep_vals:
            _accs = []
            for _seed_idx in range(ui_seeds.value):
                _curr_seed = 42 + _seed_idx
                generate_gcn_dataset(
                    rule=ui_rule.value,
                    num_samples=ui_samples.value + ui_test_size.value,
                    save_path=f"data/_tmp_a_r_{_curr_seed}.pt",
                    noise_std=ui_noise.value,
                    edge_dropout_prob=0.0,
                    edge_rewire_prob=_t,
                    d=ui_d.value,
                    seed=_curr_seed,
                )
                _data = translate_gcn_dataset(
                    f"data/_tmp_a_r_{_curr_seed}.pt",
                    f"data/_t_a_r_{_curr_seed}.pt",
                )
                _, _, _acc = train_and_evaluate(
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
                _accs.append(_acc)
                _runs_done += 1
                _bar.update(1, subtitle=f"Rewire Sweep: {_runs_done}/{_total_runs}")
            _rewire_res["mean_acc"].append(np.mean(_accs))
            _rewire_res["std_acc"].append(np.std(_accs))

    _fig, _axs = plt.subplots(2, 2, figsize=(7.16, 5.0))
    _plot_configs = [
        (
            _axs[0, 0],
            _de_res,
            _size_sweep_vals,
            "Sample Size",
            "Test Accuracy",
            True,
        ),
        (
            _axs[0, 1],
            _noise_res,
            _noise_sweep_vals,
            "Feature Noise $\sigma$",
            "",
            False,
        ),
        (
            _axs[1, 0],
            _drop_res,
            _topo_sweep_vals,
            "Edge Dropout Probability",
            "Test Accuracy",
            False,
        ),
        (
            _axs[1, 1],
            _rewire_res,
            _topo_sweep_vals,
            "Edge Rewire Probability",
            "",
            False,
        ),
    ]

    for _ax, _res, _x_vals, _xlabel, _ylabel, _x_log in _plot_configs:
        _mean = np.array(_res["mean_acc"])
        _std = np.array(_res["std_acc"])
        _n_seeds = ui_seeds.value
        _t_stat = stats.t.ppf(0.975, df=_n_seeds - 1)
        _ci = _t_stat * (_std / np.sqrt(_n_seeds))
        _x = np.array(_x_vals)

        _ax.plot(
            _x,
            _mean,
            marker="o",
            color="purple",
            label="GCN",
            markersize=3,
            linewidth=1.5,
        )
        _ax.fill_between(
            _x,
            np.clip(_mean - _ci, 0.0, 1.0),
            np.clip(_mean + _ci, 0.0, 1.0),
            color="purple",
            alpha=0.2,
        )

        if _x_log:
            _ax.set_xscale("log")

        _ax.set_xlabel(_xlabel)
        if _ylabel:
            _ax.set_ylabel(_ylabel)
        _ax.set_ylim(0, 1.05)
        _ax.axhline(0.5, color="black", linestyle="--", alpha=0.5, label="Random")
        _ax.grid(True, alpha=0.3)

    _handles, _labels = _axs[0, 0].get_legend_handles_labels()
    _fig.legend(
        _handles,
        _labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=2,
        fontsize=8,
        frameon=False,
    )

    _fig.tight_layout()
    _fig.savefig("ablation_studies_grid.pdf", format="pdf", bbox_inches="tight")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 14. Poster Plots
    """)
    return


@app.cell
def _(
    de_results,
    drop_results,
    flops_results,
    noise_results,
    noise_sweep_vals,
    np,
    plt,
    rewire_results,
    size_sweep_vals,
    stats,
    topo_sweep_vals,
    ui_seeds,
):
    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.size": 22,
            "axes.titlesize": 24,
            "axes.labelsize": 24,
            "xtick.labelsize": 20,
            "ytick.labelsize": 20,
            "legend.handlelength": 3.5,
            "legend.fontsize": 18,
            "lines.markersize": 14,
            "lines.linewidth": 4.0,
            "grid.alpha": 0.3,
        }
    ):
        _colors = {
            "GCN": "purple",
            "MLP": "gray",
            "Transformer": "blue",
            "RNN": "orange",
            "CNN (Kamada)": "darkred",
            "CNN (Spectral)": "red",
        }

        def plot_poster_pdf(
            results_dict,
            title,
            xlabel,
            ylabel,
            filename,
            global_sweep_vals=None,
            is_expressivity=False,
            x_log=False,
            figsize=(18, 6),
        ):
            fig, ax = plt.subplots(figsize=figsize)

            for model_name, res in results_dict.items():
                if model_name not in _colors:
                    continue

                mean = np.array(res["mean_acc"])
                std = np.array(res["std_acc"])
                color = _colors[model_name]

                _n_seeds = ui_seeds.value
                _t_stat = stats.t.ppf(0.975, df=_n_seeds - 1)
                _ci = _t_stat * (std / np.sqrt(_n_seeds))

                if is_expressivity:
                    x = np.array(res["_configs"])
                else:
                    x = np.array(global_sweep_vals)

                ax.plot(x, mean, marker="o", color=color, label=model_name)
                ax.fill_between(
                    x,
                    np.clip(mean - _ci, 0.0, 1.0),
                    np.clip(mean + _ci, 0.0, 1.0),
                    color=color,
                    alpha=0.2,
                )

            if x_log:
                ax.set_xscale("log")

            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_ylim(0, 1.05)
            ax.axhline(0.5, color="black", linestyle="--", alpha=0.5, label="Random")

            ax.legend(loc="lower right", ncol=2)
            ax.grid(True)

            fig.tight_layout()
            fig.savefig(filename, format="pdf", bbox_inches="tight")
            return fig

        # 1. FPO Plot (Computations)
        _fig_fpo = plot_poster_pdf(
            flops_results,
            "Computational Efficiency",
            "Forward-Pass FPOs",
            "Test Accuracy",
            "poster_fpo.pdf",
            is_expressivity=True,
            x_log=True,
        )

        # 2. Data Efficiency
        _fig_de = plot_poster_pdf(
            de_results,
            "Data Efficiency",
            "Sample Size",
            "Test Accuracy",
            "poster_data_efficiency.pdf",
            global_sweep_vals=size_sweep_vals,
            x_log=True,
        )

        # 3. Feature Noise
        _fig_noise = plot_poster_pdf(
            noise_results,
            "Feature Noise Robustness",
            "Feature Noise $\sigma$",
            "Test Accuracy",
            "poster_feature_noise.pdf",
            global_sweep_vals=noise_sweep_vals,
            figsize=(18, 6),
        )

        # 4. GCN Topology Ablation (Dropout vs Rewire)
        _fig_topo, _ax_topo = plt.subplots(figsize=(18, 6))

        # Dropout
        if "GCN" in drop_results:
            d_res = drop_results["GCN"]
            d_mean = np.array(d_res["mean_acc"])
            d_std = np.array(d_res["std_acc"])
            _ax_topo.plot(
                topo_sweep_vals,
                d_mean,
                marker="o",
                color="purple",
                label="Edge Dropout",
                linestyle="-",
            )
            _ax_topo.fill_between(
                topo_sweep_vals,
                np.clip(d_mean - d_std, 0.0, 1.0),
                np.clip(d_mean + d_std, 0.0, 1.0),
                color="purple",
                alpha=0.2,
            )

        # Rewire
        if "GCN" in rewire_results:
            r_res = rewire_results["GCN"]
            r_mean = np.array(r_res["mean_acc"])
            r_std = np.array(r_res["std_acc"])
            _ax_topo.plot(
                topo_sweep_vals,
                r_mean,
                marker="s",
                color="darkmagenta",
                label="Edge Rewiring",
                linestyle="--",
            )
            _ax_topo.fill_between(
                topo_sweep_vals,
                np.clip(r_mean - r_std, 0.0, 1.0),
                np.clip(r_mean + r_std, 0.0, 1.0),
                color="darkmagenta",
                alpha=0.2,
            )

        _ax_topo.set_title("GCN Topological Robustness")
        _ax_topo.set_xlabel("Probability")
        _ax_topo.set_ylabel("Test Accuracy")
        _ax_topo.set_ylim(0, 1.05)
        _ax_topo.axhline(0.5, color="black", linestyle="--", alpha=0.5, label="Random")
        _ax_topo.legend(loc="lower right")
        _ax_topo.grid(True)
        _fig_topo.tight_layout()
        _fig_topo.savefig("poster_topology.pdf", format="pdf", bbox_inches="tight")

    _fig_fpo, _fig_de, _fig_noise, _fig_topo
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 15. Presentation Plots
    """)
    return


@app.cell
def _(
    de_results,
    drop_results,
    flops_results,
    np,
    plt,
    rewire_results,
    size_sweep_vals,
    stats,
    topo_sweep_vals,
    ui_seeds,
):
    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "axes.titlesize": 18,
            "axes.labelsize": 18,
            "font.size": 16,
            "legend.fontsize": 14,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "figure.figsize": (14, 7),
            "lines.linewidth": 3.5,
            "lines.markersize": 8,
            "grid.alpha": 0.3,
        }
    ):
        _colors = {
            "GCN": "purple",
            "MLP": "gray",
            "Transformer": "blue",
            "RNN": "orange",
            "CNN (Kamada)": "darkred",
            "CNN (Spectral)": "red",
        }

        def plot_presentation_pdf(
            results_dict,
            xlabel,
            ylabel,
            filename,
            global_sweep_vals=None,
            is_expressivity=False,
            x_log=False,
            figsize=(8, 5),
        ):
            fig, ax = plt.subplots(figsize=figsize)

            for model_name, res in results_dict.items():
                if model_name not in _colors:
                    continue

                mean = np.array(res["mean_acc"])
                std = np.array(res["std_acc"])
                color = _colors[model_name]

                _n_seeds = ui_seeds.value
                _t_stat = stats.t.ppf(0.975, df=_n_seeds - 1)
                _ci = _t_stat * (std / np.sqrt(_n_seeds))

                if is_expressivity:
                    x = np.array(res["_configs"])
                else:
                    x = np.array(global_sweep_vals)

                ax.plot(x, mean, marker="o", color=color, label=model_name)
                ax.fill_between(
                    x,
                    np.clip(mean - _ci, 0.0, 1.0),
                    np.clip(mean + _ci, 0.0, 1.0),
                    color=color,
                    alpha=0.2,
                )

            if x_log:
                ax.set_xscale("log")

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_ylim(0, 1.05)
            ax.axhline(0.5, color="black", linestyle="--", alpha=0.5, label="Random")

            ax.legend(loc="lower right", ncol=2)
            ax.grid(True)

            fig.tight_layout()
            fig.savefig(filename, format="pdf", bbox_inches="tight")
            return fig

        # 1. Computational Efficiency
        _fig_fpo = plot_presentation_pdf(
            flops_results,
            "Forward-Pass FPOs",
            "Test Accuracy",
            "presentation_computational_efficiency.pdf",
            is_expressivity=True,
            x_log=True,
        )

        # 2. Data Efficiency
        _fig_de = plot_presentation_pdf(
            de_results,
            "Sample Size",
            "Test Accuracy",
            "presentation_data_efficiency.pdf",
            global_sweep_vals=size_sweep_vals,
            x_log=True,
        )

        # 3. Edge Robustness (Vertically Stacked)
        _fig_topo, (_ax_drop, _ax_rewire) = plt.subplots(2, 1, figsize=(8.5, 6.5))

        for _model_name, _res in drop_results.items():
            if _model_name not in _colors:
                continue
            _mean = np.array(_res["mean_acc"])
            _std = np.array(_res["std_acc"])
            _c = _colors[_model_name]
            _n_seeds = ui_seeds.value
            _ci = stats.t.ppf(0.975, df=_n_seeds - 1) * (_std / np.sqrt(_n_seeds))
            _ax_drop.plot(
                topo_sweep_vals, _mean, marker="o", color=_c, label=_model_name
            )
            _ax_drop.fill_between(
                topo_sweep_vals,
                np.clip(_mean - _ci, 0.0, 1.0),
                np.clip(_mean + _ci, 0.0, 1.0),
                color=_c,
                alpha=0.2,
            )

        for _model_name, _res in rewire_results.items():
            if _model_name not in _colors:
                continue
            _mean = np.array(_res["mean_acc"])
            _std = np.array(_res["std_acc"])
            _c = _colors[_model_name]
            _n_seeds = ui_seeds.value
            _ci = stats.t.ppf(0.975, df=_n_seeds - 1) * (_std / np.sqrt(_n_seeds))
            _ax_rewire.plot(
                topo_sweep_vals, _mean, marker="o", color=_c, label=_model_name
            )
            _ax_rewire.fill_between(
                topo_sweep_vals,
                np.clip(_mean - _ci, 0.0, 1.0),
                np.clip(_mean + _ci, 0.0, 1.0),
                color=_c,
                alpha=0.2,
            )

        _ax_drop.set_title("Edge Dropout")
        _ax_drop.set_xlabel("Probability")
        _ax_drop.set_ylabel("Test Accuracy")
        _ax_drop.set_ylim(0, 1.05)
        _ax_drop.axhline(0.5, color="black", linestyle="--", alpha=0.5, label="Random")
        _ax_drop.grid(True)

        _ax_rewire.set_title("Edge Rewiring")
        _ax_rewire.set_xlabel("Probability")
        _ax_rewire.set_ylabel("Test Accuracy")
        _ax_rewire.set_ylim(0, 1.05)
        _ax_rewire.axhline(
            0.5, color="black", linestyle="--", alpha=0.5, label="Random"
        )
        _ax_rewire.grid(True)

        _handles, _labels = _ax_drop.get_legend_handles_labels()
        _by_label = dict(zip(_labels, _handles))
        _fig_topo.legend(
            _by_label.values(),
            _by_label.keys(),
            loc="center left",
            bbox_to_anchor=(0.85, 0.5),
            ncol=1,
        )

        _fig_topo.tight_layout(rect=[0, 0, 0.85, 1.0], h_pad=1.0)
        _fig_topo.savefig(
            "presentation_edge_robustness.pdf", format="pdf", bbox_inches="tight"
        )

    _fig_fpo, _fig_de, _fig_topo
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 16. Results Backup
    """)
    return


@app.cell
def _(
    de_results,
    drop_results,
    expressivity_results,
    flops_results,
    noise_results,
    noise_sweep_vals,
    plt,
    rewire_results,
    size_sweep_vals,
    stage_results,
    topo_sweep_vals,
    ui_seeds,
):
    import pickle

    _export_data = {
        "de_results": de_results,
        "drop_results": drop_results,
        "expressivity_results": expressivity_results,
        "flops_results": flops_results,
        "noise_results": noise_results,
        "noise_sweep_vals": noise_sweep_vals,
        "rewire_results": rewire_results,
        "size_sweep_vals": size_sweep_vals,
        "stage_results": stage_results,
        "topo_sweep_vals": topo_sweep_vals,
        "n_seeds": ui_seeds.value,
    }

    _figures_data = {}
    for _i in plt.get_fignums():
        _fig = plt.figure(_i)
        _fig_data = {}
        for _ax_idx, _ax in enumerate(_fig.axes):
            _ax_data = {"lines": [], "collections": []}
            for _line in _ax.lines:
                _ax_data["lines"].append(
                    {
                        "label": _line.get_label(),
                        "x": _line.get_xdata(),
                        "y": _line.get_ydata(),
                        "color": _line.get_color(),
                    }
                )
            for _poly in _ax.collections:
                _ax_data["collections"].append(
                    {
                        "paths": [_p.vertices for _p in _poly.get_paths()],
                        "facecolor": _poly.get_facecolor(),
                    }
                )
            _fig_data[f"ax_{_ax_idx}"] = _ax_data
        _figures_data[f"fig_{_i}"] = _fig_data

    _export_data["rescued_figure_data"] = _figures_data

    with open("exported_experiment_data.pkl", "wb") as _f:
        pickle.dump(_export_data, _f)

    print("Data successfully exported to exported_experiment_data.pkl!")
    return


if __name__ == "__main__":
    app.run()
