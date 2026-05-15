import marimo

__generated_with = "0.23.3"
app = marimo.App(auto_download=["html"])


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

    import math
    from enum import Enum

    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    from torch.utils.data import Dataset

    from data_generation.label import Label
    from models.gcn import GCN
    from models.mlp import MLP
    from translation.to_gcn import translate_gcn_dataset

    def translate_mlp_dynamic(
        source_path: str | Path, target_path: str | Path
    ) -> list[tuple[torch.Tensor, int]]:
        source = Path(source_path)
        target = Path(target_path)
        data = torch.load(source, weights_only=False)
        translated = []
        for item in data:
            x, y = item[0], item[1]
            x_tensor = torch.as_tensor(x, dtype=torch.float32).flatten()
            translated.append((x_tensor, 1 if y > 0 else 0))
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(translated, target)
        return translated

    return (
        Dataset,
        Enum,
        F,
        GATConv,
        GCN,
        GINConv,
        GraphConv,
        Label,
        MLP,
        PyGDataLoader,
        SAGEConv,
        StdDataLoader,
        global_add_pool,
        math,
        mo,
        nn,
        np,
        nx,
        pd,
        plt,
        torch,
        translate_gcn_dataset,
        translate_mlp_dynamic,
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
        # 1. DEFAULT (Isolated Nodes)
        # ==========================================
        fig1, (ax1_native, ax1_graph) = plt.subplots(1, 2, figsize=figsize)
        fig1.suptitle("Default / MLP Archetype", fontsize=18, fontweight="bold", y=1.08)

        features_default = np.random.rand(d)

        # native: vector (square cells)
        ax1_native.set_title(f"Native Format (Vector, len={d})", pad=15)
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

        # graph: isolated nodes
        ax1_graph.set_title("Graph Format (Isolated Nodes)", pad=15)
        G_default = nx.empty_graph(d)
        pos_def = nx.circular_layout(G_default)
        nx.draw(
            G_default,
            pos_def,
            ax=ax1_graph,
            node_color=features_default,
            cmap=cmap,
            node_size=500,
            edgecolors="black",
        )
        labels_def = {i: f"{features_default[i]:.1f}" for i in range(d)}
        nx.draw_networkx_labels(
            G_default, pos_def, labels=labels_def, ax=ax1_graph, font_size=8
        )
        ax1_graph.margins(0.2)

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

        # native Format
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

        # graph Format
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
        im4 = ax4_native.imshow(features_spatial, cmap="Blues")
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
        for i in range(N):
            ax5_native.text(
                -0.8, i, f"Token {i}", ha="right", va="center", fontweight="bold"
            )
            for j in range(N):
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
        fig.savefig(filename, format="png", bbox_inches="tight")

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
def _(Enum, Label, math, mo, nx, torch):
    class TopologyRule(Enum):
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
        V6_DIFF_TOPOLOGY_ASSORTATIVITY = (
            "Assortativity: Path vs Cycle + Edge (Identical Degrees)"
        )
        V7_DIFF_TOPOLOGY_BIPARTITE = (
            "Chromatic: Circular Ladder vs Möbius Ladder (3-Regular)"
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
                ]:
                    raise AssertionError(
                        f"MLP is not blind! Graphs are not isomorphic for rule {rule.name}."
                    )

            sorted_m1, _ = torch.sort(matrix1.flatten())
            sorted_m0, _ = torch.sort(matrix0.flatten())

            if not torch.allclose(sorted_m1, sorted_m0, atol=1e-5):
                raise AssertionError(
                    "MLP is not blind! Multisets of the flattened arrays differ."
                )

        @staticmethod
        def verify_gcn_solvable(matrix1: torch.Tensor, matrix0: torch.Tensor, N: int):
            def simulate_1hop_gcn_relu(mat):
                mat_2d = mat.view(N, N)
                features = torch.diag(mat_2d).view(N, 1)
                A = mat_2d - torch.diag(features.flatten())
                A_hat = A + torch.eye(N)
                D_hat = torch.diag(1.0 / A_hat.sum(dim=1))
                H = torch.mm(torch.mm(D_hat, A_hat), features)
                H_relu = torch.nn.functional.relu(H)
                sorted_H, _ = torch.sort(H_relu.flatten())
                return sorted_H

            h1 = simulate_1hop_gcn_relu(matrix1)
            h0 = simulate_1hop_gcn_relu(matrix0)
            if torch.allclose(h1, h0, atol=1e-5):
                raise AssertionError(
                    "GCN Warning! 1-hop aggregations (post-ReLU) are identical."
                )

    class CustomGCNDataset(torch.utils.data.Dataset):
        def __init__(
            self,
            rule: TopologyRule,
            size: int = 1024,
            d: int = 64,
            noise_std: float = 0.15,
            seed: int = 42,
            verify_generation: bool = True,
        ):
            self.rule = rule
            self.size = size
            self.d = d
            self.noise_std = noise_std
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
            ArchetypeVerifier.verify_gcn_solvable(mat1, mat0, self.N)

        def __len__(self) -> int:
            return self.size

        def __getitem__(self, idx: int):
            pair_seed = self.seed + (idx // 2)
            feature_generator = torch.Generator().manual_seed(pair_seed)
            shuffle_generator = torch.Generator().manual_seed(self.seed + idx)

            y = idx % 2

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
                    for i in range(self.N):
                        if bipartite_color[i] == 1:
                            shuffled_features[i] = base_features[pos_idx]
                            pos_idx += 1
                        else:
                            shuffled_features[i] = base_features[neg_idx]
                            neg_idx += 1
                else:
                    G = nx.cycle_graph(self.N)
                    G.add_edges_from([(i, i + self.N // 2) for i in range(self.N // 2)])

                    shuffled_features[0::2] = base_features[: self.N // 2]
                    shuffled_features[1::2] = base_features[self.N // 2 :]

                nx.set_edge_attributes(G, 1.0, "weight")
                base_features = shuffled_features

            mapping = dict(
                zip(
                    G.nodes(),
                    torch.randperm(self.N, generator=shuffle_generator).tolist(),
                )
            )
            G = nx.relabel_nodes(G, mapping)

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
        d: int = 64,
        seed: int = 42,
    ):
        dataset = CustomGCNDataset(
            rule=rule, size=num_samples, d=d, noise_std=noise_std, seed=seed
        )
        samples = [dataset[i] for i in range(num_samples)]
        torch.save(samples, save_path)
        return samples

    ui_rule = mo.ui.dropdown(
        options={r.value: r for r in TopologyRule},
        value=TopologyRule.V1_ISOMORPHIC_FEATURE_CLUSTERS.value,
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
def _(mo):
    ui_samples = mo.ui.slider(
        start=128, stop=2048, step=128, value=512, label="Base Dataset Size"
    )
    ui_noise = mo.ui.slider(
        start=0.0, stop=1.0, step=0.05, value=0.15, label="Feature Noise (Std)"
    )
    ui_epochs = mo.ui.slider(
        start=1, stop=100, step=1, value=50, label="Training Epochs"
    )

    ui_hidden = mo.ui.slider(start=8, stop=256, step=8, value=64, label="Hidden Width")
    ui_layers = mo.ui.slider(start=1, stop=5, step=1, value=2, label="Hidden Layers")
    ui_alt_conv = mo.ui.dropdown(
        options=["GINConv", "SAGEConv", "GATConv", "GraphConv"],
        value="GINConv",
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
    ui_seeds = mo.ui.slider(
        start=1, stop=5, step=1, value=1, label="Number of Seeds (Averaging)"
    )

    ui_d = mo.ui.dropdown(
        options={
            "64 (8 Nodes)": 64,
            "100 (10 Nodes)": 100,
            "144 (12 Nodes)": 144,
            "256 (16 Nodes)": 256,
        },
        value="64 (8 Nodes)",
        label="Vector Dimension (d)",
    )

    controls = mo.vstack(
        [
            ui_d,
            ui_samples,
            ui_noise,
            ui_epochs,
            ui_hidden,
            ui_layers,
            ui_alt_conv,
            ui_lr,
            ui_wd,
            ui_seeds,
        ]
    )
    controls
    return (
        ui_alt_conv,
        ui_d,
        ui_epochs,
        ui_hidden,
        ui_layers,
        ui_lr,
        ui_noise,
        ui_samples,
        ui_seeds,
        ui_wd,
    )


@app.cell
def _(
    generate_gcn_dataset,
    translate_gcn_dataset,
    translate_mlp_dynamic,
    ui_d,
    ui_noise,
    ui_rule,
    ui_samples,
):
    _raw = generate_gcn_dataset(
        rule=ui_rule.value,
        num_samples=ui_samples.value,
        save_path="data/_tmp_notebook_raw.pt",
        noise_std=ui_noise.value,
        d=ui_d.value,
        seed=42,
    )

    base_pyg_data = translate_gcn_dataset(
        "data/_tmp_notebook_raw.pt", "data/_tmp_notebook.pt"
    )
    base_mlp_data = translate_mlp_dynamic(
        "data/_tmp_notebook_raw.pt", "data/_tmp_notebook_mlp.pt"
    )
    return base_mlp_data, base_pyg_data


@app.cell
def _(mo):
    mo.md("""
    ### 3. Topological Rule Verification (Interactive)
    """)
    return


@app.cell
def _(mo):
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
                [ui_layout, ui_node_color, ui_edge_color, ui_show_labels],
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
        ui_show_labels,
        ui_spring_k,
    )


@app.cell
def _(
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
    ui_show_labels,
    ui_spring_k,
):
    _pos_graph = next(g for g in base_pyg_data if g.y.item() == 1.0)
    _neg_graph = next(g for g in base_pyg_data if g.y.item() == 0.0)

    _figs = []

    for _data, _title in [
        (_pos_graph, "Positive Class"),
        (_neg_graph, "Negative Class"),
    ]:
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
        for i in range(N):
            _matrix[i, i] = _features[i]

        _im = _ax_mat.imshow(_matrix, cmap="coolwarm")
        _ax_mat.set_title(f"{_title}\n(Unified Matrix view for MLP)")
        _ax_mat.set_xticks(range(N))
        _ax_mat.set_yticks(range(N))

        for i in range(N):
            for j in range(N):
                val = _matrix[i, j]
                color = "white" if abs(val) > (_matrix.max() * 0.5) else "black"
                _ax_mat.text(
                    j,
                    i,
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

        nx.draw_networkx_nodes(
            _G_layout,
            _pos,
            ax=_ax,
            node_color=ui_node_color.value,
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
def _():
    return


@app.cell
def _(
    F,
    GATConv,
    GCN,
    GINConv,
    GraphConv,
    MLP,
    PyGDataLoader,
    SAGEConv,
    StdDataLoader,
    global_add_pool,
    nn,
    torch,
):
    class AltGCN(nn.Module):
        def __init__(self, node_dim, hidden_dims, conv_type="GINConv", dropout=0.0):
            super().__init__()
            self.layers = nn.ModuleList()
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
            for i in range(1, len(hidden_dims)):
                self.layers.append(get_conv(hidden_dims[i - 1], hidden_dims[i]))

            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(hidden_dims[-1], 1)

        def forward(self, x, edge_index, batch):
            for layer in self.layers:
                x = layer(x, edge_index)
                if self.conv_type != "GINConv":  # GIN MLP already has ReLU
                    x = F.relu(x)
                x = self.dropout(x)
            x = global_add_pool(x, batch)
            return self.classifier(x)

    def train_and_evaluate(
        dataset,
        hidden_width,
        layers,
        epochs,
        lr,
        wd,
        seed=42,
        model_type="gcn",
        alt_conv="GINConv",
        d=64,
    ):
        split_idx = int(len(dataset) * 0.8)
        train_data = dataset[:split_idx]
        val_data = dataset[split_idx:]

        torch.manual_seed(seed)
        hidden_dims = [hidden_width] * layers

        if model_type == "gcn":
            train_loader = PyGDataLoader(train_data, batch_size=32, shuffle=True)
            val_loader = PyGDataLoader(val_data, batch_size=32, shuffle=False)
            model = GCN(
                node_dim=1,
                hidden_dims=hidden_dims,
                learning_rate=lr,
                weight_decay=wd,
                dropout=0.0,
            )
        elif model_type == "alt":
            train_loader = PyGDataLoader(train_data, batch_size=32, shuffle=True)
            val_loader = PyGDataLoader(val_data, batch_size=32, shuffle=False)
            model = AltGCN(
                node_dim=1,
                hidden_dims=hidden_dims,
                conv_type=alt_conv,
                dropout=0.0,
            )
        else:
            train_loader = StdDataLoader(train_data, batch_size=32, shuffle=True)
            val_loader = StdDataLoader(val_data, batch_size=32, shuffle=False)
            model = MLP(
                input_dim=d,
                hidden_dims=hidden_dims,
                learning_rate=lr,
                weight_decay=wd,
                dropout=0.0,
            )

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        history = {"loss": [], "val_acc": []}

        for epoch in range(epochs):
            model.train()
            epoch_loss = 0
            for batch in train_loader:
                optimizer.zero_grad()
                if model_type == "gcn":
                    edge_weight = getattr(batch, "edge_weight", None)
                    logits = model(batch.x, batch.edge_index, edge_weight, batch.batch)
                    y_true = batch.y.float().view(-1, 1)
                elif model_type == "alt":
                    logits = model(batch.x, batch.edge_index, batch.batch)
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
            all_preds, all_labels = [], []
            with torch.no_grad():
                for batch in val_loader:
                    if model_type == "gcn":
                        edge_weight = getattr(batch, "edge_weight", None)
                        logits = model(
                            batch.x, batch.edge_index, edge_weight, batch.batch
                        )
                    elif model_type == "alt":
                        logits = model(batch.x, batch.edge_index, batch.batch)
                    else:
                        logits = model(batch[0])

                    y_true = (
                        (batch.y if model_type != "mlp" else batch[1])
                        .float()
                        .view(-1, 1)
                    )
                    preds = (torch.sigmoid(logits) > 0.5).float()
                    all_preds.append(preds)
                    all_labels.append(y_true)

            _all_preds_cat = torch.cat(all_preds).cpu().numpy()
            _all_labels_cat = torch.cat(all_labels).cpu().numpy()
            _acc = (_all_preds_cat == _all_labels_cat).mean()
            history["val_acc"].append(_acc)

        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return history, num_params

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


@app.cell
def _(
    base_mlp_data,
    base_pyg_data,
    mo,
    train_and_evaluate,
    ui_alt_conv,
    ui_d,
    ui_epochs,
    ui_hidden,
    ui_layers,
    ui_lr,
    ui_wd,
):
    mo.md("### 4. Single-Run Baseline Evaluation")

    gcn_history, gcn_params = train_and_evaluate(
        base_pyg_data,
        hidden_width=ui_hidden.value,
        layers=ui_layers.value,
        epochs=ui_epochs.value,
        lr=ui_lr.value,
        wd=ui_wd.value,
        model_type="gcn",
        alt_conv=ui_alt_conv.value,
        d=ui_d.value,
        seed=42,
    )
    alt_history, alt_params = train_and_evaluate(
        base_pyg_data,
        hidden_width=ui_hidden.value,
        layers=ui_layers.value,
        epochs=ui_epochs.value,
        lr=ui_lr.value,
        wd=ui_wd.value,
        model_type="alt",
        alt_conv=ui_alt_conv.value,
        d=ui_d.value,
        seed=42,
    )
    mlp_history, mlp_params = train_and_evaluate(
        base_mlp_data,
        hidden_width=ui_hidden.value,
        layers=ui_layers.value,
        epochs=ui_epochs.value,
        lr=ui_lr.value,
        wd=ui_wd.value,
        model_type="mlp",
        alt_conv=ui_alt_conv.value,
        d=ui_d.value,
        seed=42,
    )
    return (
        alt_history,
        alt_params,
        gcn_history,
        gcn_params,
        mlp_history,
        mlp_params,
    )


@app.cell
def _(
    alt_history,
    alt_params,
    gcn_history,
    gcn_params,
    mlp_history,
    mlp_params,
    plt,
    ui_alt_conv,
    ui_epochs,
):
    _fig, (_ax1, _ax2, _ax3) = plt.subplots(1, 3, figsize=(18, 5))

    for _ax, _hist, _params, _title, _color in [
        (_ax1, gcn_history, gcn_params, "GCN", "purple"),
        (_ax2, alt_history, alt_params, ui_alt_conv.value, "teal"),
        (_ax3, mlp_history, mlp_params, "MLP", "gray"),
    ]:
        _ax.plot(
            range(1, ui_epochs.value + 1),
            _hist["loss"],
            "b-",
            marker="o",
            label="Train Loss",
            color=_color,
            alpha=0.5,
        )
        _ax.set_xlabel("Epochs")
        _ax.set_ylabel("BCE Loss", color=_color)

        _ax_twin = _ax.twinx()
        _ax_twin.plot(
            range(1, ui_epochs.value + 1),
            _hist["val_acc"],
            "g-",
            marker="s",
            label="Val Acc",
        )
        _ax_twin.set_ylabel("Validation Metric")
        _ax_twin.set_ylim(0, 1.05)
        _ax.set_title(f"{_title} ({_params:,} Params)")
        _ax_twin.legend(loc="lower right")

    _fig.tight_layout()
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
    translate_gcn_dataset,
    translate_mlp_dynamic,
    ui_alt_conv,
    ui_d,
    ui_epochs,
    ui_hidden,
    ui_layers,
    ui_lr,
    ui_noise,
    ui_rule,
    ui_seeds,
    ui_wd,
):
    size_sweep_vals = [128, 256, 512, 1024]
    size_acc_gcn, size_acc_alt, size_acc_mlp = [], [], []

    with mo.status.spinner(f"Running Sample Size Sweep ({ui_seeds.value} seeds)..."):
        for _s in size_sweep_vals:
            _a_gcn, _a_alt, _a_mlp = [], [], []

            for _seed_idx in range(ui_seeds.value):
                _curr_seed = 42 + _seed_idx
                generate_gcn_dataset(
                    rule=ui_rule.value,
                    num_samples=_s,
                    save_path="data/_tmp_s.pt",
                    noise_std=ui_noise.value,
                    d=ui_d.value,
                    seed=_curr_seed,
                )
                _pyg_data = translate_gcn_dataset("data/_tmp_s.pt", "data/_t_pyg.pt")
                _mlp_data = translate_mlp_dynamic("data/_tmp_s.pt", "data/_t_mlp.pt")

                _hgcn, _ = train_and_evaluate(
                    _pyg_data,
                    hidden_width=ui_hidden.value,
                    layers=ui_layers.value,
                    epochs=ui_epochs.value,
                    lr=ui_lr.value,
                    wd=ui_wd.value,
                    model_type="gcn",
                    alt_conv=ui_alt_conv.value,
                    d=ui_d.value,
                    seed=42,
                )
                _halt, _ = train_and_evaluate(
                    _pyg_data,
                    hidden_width=ui_hidden.value,
                    layers=ui_layers.value,
                    epochs=ui_epochs.value,
                    lr=ui_lr.value,
                    wd=ui_wd.value,
                    model_type="alt",
                    alt_conv=ui_alt_conv.value,
                    d=ui_d.value,
                    seed=42,
                )
                _hmlp, _ = train_and_evaluate(
                    _mlp_data,
                    hidden_width=ui_hidden.value,
                    layers=ui_layers.value,
                    epochs=ui_epochs.value,
                    lr=ui_lr.value,
                    wd=ui_wd.value,
                    model_type="mlp",
                    alt_conv=ui_alt_conv.value,
                    d=ui_d.value,
                    seed=42,
                )

                _a_gcn.append(_hgcn["val_acc"][-1])
                _a_alt.append(_halt["val_acc"][-1])
                _a_mlp.append(_hmlp["val_acc"][-1])

            size_acc_gcn.append(np.mean(_a_gcn))
            size_acc_alt.append(np.mean(_a_alt))
            size_acc_mlp.append(np.mean(_a_mlp))
    return size_acc_alt, size_acc_gcn, size_acc_mlp, size_sweep_vals


@app.cell
def _(
    plt,
    size_acc_alt,
    size_acc_gcn,
    size_acc_mlp,
    size_sweep_vals,
    ui_alt_conv,
):
    _fig, _ax1 = plt.subplots(1, 1, figsize=(8, 4))

    _ax1.plot(size_sweep_vals, size_acc_gcn, marker="o", color="purple", label="GCN")
    _ax1.plot(
        size_sweep_vals,
        size_acc_alt,
        marker="D",
        color="teal",
        label=ui_alt_conv.value,
    )
    _ax1.plot(
        size_sweep_vals,
        size_acc_mlp,
        marker="s",
        color="gray",
        label="MLP",
    )
    _ax1.set_title("Data Efficiency: Accuracy")
    _ax1.set_xlabel("Sample Size")
    _ax1.set_ylabel("Validation Accuracy")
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
    base_mlp_data,
    base_pyg_data,
    mo,
    np,
    train_and_evaluate,
    ui_alt_conv,
    ui_d,
    ui_epochs,
    ui_lr,
    ui_wd,
):
    sweep_widths = [8, 16, 32, 64]
    sweep_layers = [1, 2, 3, 4]

    hm_gcn_exp = np.zeros((len(sweep_layers), len(sweep_widths)))
    hm_alt_exp = np.zeros((len(sweep_layers), len(sweep_widths)))
    hm_mlp_exp = np.zeros((len(sweep_layers), len(sweep_widths)))

    _hm_epochs = max(10, ui_epochs.value)

    with mo.status.spinner(
        f"Running Expressivity Heatmaps (Training 48 models for {_hm_epochs} epochs)..."
    ):
        for _i, _l in enumerate(sweep_layers):
            for _j, _w in enumerate(sweep_widths):
                _hgcn, _ = train_and_evaluate(
                    base_pyg_data,
                    hidden_width=_w,
                    layers=_l,
                    epochs=_hm_epochs,
                    lr=ui_lr.value,
                    wd=ui_wd.value,
                    model_type="gcn",
                    alt_conv=ui_alt_conv.value,
                    d=ui_d.value,
                    seed=42,
                )
                _halt, _ = train_and_evaluate(
                    base_pyg_data,
                    hidden_width=_w,
                    layers=_l,
                    epochs=_hm_epochs,
                    lr=ui_lr.value,
                    wd=ui_wd.value,
                    model_type="alt",
                    alt_conv=ui_alt_conv.value,
                    d=ui_d.value,
                    seed=42,
                )
                _hmlp, _ = train_and_evaluate(
                    base_mlp_data,
                    hidden_width=_w,
                    layers=_l,
                    epochs=_hm_epochs,
                    lr=ui_lr.value,
                    wd=ui_wd.value,
                    model_type="mlp",
                    alt_conv=ui_alt_conv.value,
                    d=ui_d.value,
                    seed=42,
                )

                hm_gcn_exp[_i, _j] = _hgcn["val_acc"][-1]
                hm_alt_exp[_i, _j] = _halt["val_acc"][-1]
                hm_mlp_exp[_i, _j] = _hmlp["val_acc"][-1]
    return hm_alt_exp, hm_gcn_exp, hm_mlp_exp, sweep_layers, sweep_widths


@app.cell
def _(
    hm_alt_exp,
    hm_gcn_exp,
    hm_mlp_exp,
    np,
    plt,
    sweep_layers,
    sweep_widths,
    ui_alt_conv,
    ui_epochs,
):
    _fig, _axes = plt.subplots(1, 3, figsize=(18, 5))
    _hm_epochs = max(10, ui_epochs.value)

    _titles = ["GCN", ui_alt_conv.value, "MLP"]
    _matrices = [hm_gcn_exp, hm_alt_exp, hm_mlp_exp]
    _cmaps = ["Purples", "GnBu", "Greys"]

    for _ax, _matrix, _title, _cmap in zip(_axes, _matrices, _titles, _cmaps):
        _im = _ax.imshow(_matrix, cmap=_cmap, origin="lower", vmin=0.4, vmax=1.0)

        _ax.set_xticks(np.arange(len(sweep_widths)))
        _ax.set_yticks(np.arange(len(sweep_layers)))
        _ax.set_xticklabels(sweep_widths)
        _ax.set_yticklabels(sweep_layers)

        _ax.set_xlabel("Hidden Width")
        _ax.set_ylabel("Hidden Layers")
        _ax.set_title(f"{_title} Expressivity (Depth vs. Width)")

        for _i in range(len(sweep_layers)):
            for _j in range(len(sweep_widths)):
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
    ### 7. Robustness (Feature Noise Sweep)
    """)
    return


@app.cell
def _(
    generate_gcn_dataset,
    mo,
    np,
    train_and_evaluate,
    translate_gcn_dataset,
    translate_mlp_dynamic,
    ui_alt_conv,
    ui_d,
    ui_epochs,
    ui_hidden,
    ui_layers,
    ui_lr,
    ui_rule,
    ui_samples,
    ui_seeds,
    ui_wd,
):
    noise_sweep_vals = [0.0, 0.2, 0.5, 1.0, 2.0]
    noise_acc_gcn, noise_acc_alt, noise_acc_mlp = [], [], []

    with mo.status.spinner(f"Running Noise Sweep ({ui_seeds.value} seeds)..."):
        for _n_val in noise_sweep_vals:
            _a_gcn, _a_alt, _a_mlp = [], [], []

            for _seed_idx in range(ui_seeds.value):
                _curr_seed = 42 + _seed_idx
                generate_gcn_dataset(
                    rule=ui_rule.value,
                    num_samples=ui_samples.value,
                    save_path="data/_tmp_n.pt",
                    noise_std=_n_val,
                    d=ui_d.value,
                    seed=_curr_seed,
                )
                _pyg_data = translate_gcn_dataset("data/_tmp_n.pt", "data/_t_pyg.pt")
                _mlp_data = translate_mlp_dynamic("data/_tmp_n.pt", "data/_t_mlp.pt")

                _hgcn, _ = train_and_evaluate(
                    _pyg_data,
                    hidden_width=ui_hidden.value,
                    layers=ui_layers.value,
                    epochs=ui_epochs.value,
                    lr=ui_lr.value,
                    wd=ui_wd.value,
                    model_type="gcn",
                    alt_conv=ui_alt_conv.value,
                    d=ui_d.value,
                    seed=_curr_seed,
                )
                _halt, _ = train_and_evaluate(
                    _pyg_data,
                    hidden_width=ui_hidden.value,
                    layers=ui_layers.value,
                    epochs=ui_epochs.value,
                    lr=ui_lr.value,
                    wd=ui_wd.value,
                    model_type="alt",
                    alt_conv=ui_alt_conv.value,
                    d=ui_d.value,
                    seed=_curr_seed,
                )
                _hmlp, _ = train_and_evaluate(
                    _mlp_data,
                    hidden_width=ui_hidden.value,
                    layers=ui_layers.value,
                    epochs=ui_epochs.value,
                    lr=ui_lr.value,
                    wd=ui_wd.value,
                    model_type="mlp",
                    alt_conv=ui_alt_conv.value,
                    d=ui_d.value,
                    seed=_curr_seed,
                )

                _a_gcn.append(_hgcn["val_acc"][-1])
                _a_alt.append(_halt["val_acc"][-1])
                _a_mlp.append(_hmlp["val_acc"][-1])

            noise_acc_gcn.append(np.mean(_a_gcn))
            noise_acc_alt.append(np.mean(_a_alt))
            noise_acc_mlp.append(np.mean(_a_mlp))
    return noise_acc_alt, noise_acc_gcn, noise_acc_mlp, noise_sweep_vals


@app.cell
def _(
    noise_acc_alt,
    noise_acc_gcn,
    noise_acc_mlp,
    noise_sweep_vals,
    plt,
    ui_alt_conv,
):
    _fig, _ax1 = plt.subplots(1, 1, figsize=(8, 4))

    _ax1.plot(noise_sweep_vals, noise_acc_gcn, marker="o", color="purple", label="GCN")
    _ax1.plot(
        noise_sweep_vals,
        noise_acc_alt,
        marker="D",
        color="teal",
        label=ui_alt_conv.value,
    )
    _ax1.plot(
        noise_sweep_vals,
        noise_acc_mlp,
        marker="s",
        color="gray",
        label="MLP",
    )
    _ax1.set_title("Robustness: Accuracy")
    _ax1.set_xlabel("Noise Std")
    _ax1.set_ylabel("Validation Accuracy")
    _ax1.set_ylim(0.0, 1.05)
    _ax1.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random")
    _ax1.legend()
    _ax1.grid(True, alpha=0.3)

    _fig.tight_layout()
    _fig.savefig("robustness_plot.pdf", format="pdf", bbox_inches="tight")
    _fig
    return


@app.cell
def _(
    noise_acc_gcn,
    noise_acc_mlp,
    noise_sweep_vals,
    plt,
    size_acc_gcn,
    size_acc_mlp,
    size_sweep_vals,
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
        # ==========================================
        # DATA EFFICIENCY PLOT
        # ==========================================
        _fig1, _ax1 = plt.subplots(1, 1, figsize=(10, 4.5))

        _ax1.plot(
            size_sweep_vals, size_acc_gcn, marker="o", color="purple", label="GCN"
        )
        _ax1.plot(size_sweep_vals, size_acc_mlp, marker="s", color="gray", label="MLP")

        _ax1.set_title("Data Efficiency: Accuracy")
        _ax1.set_xlabel("Sample Size")
        _ax1.set_ylabel("Validation Accuracy")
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

        _ax2.plot(
            noise_sweep_vals, noise_acc_gcn, marker="o", color="purple", label="GCN"
        )
        _ax2.plot(
            noise_sweep_vals, noise_acc_mlp, marker="s", color="gray", label="MLP"
        )

        _ax2.set_title("Robustness: Accuracy")
        _ax2.set_xlabel("Noise Std")
        _ax2.set_ylabel("Validation Accuracy")
        _ax2.set_ylim(0.0, 1.05)
        _ax2.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random")
        _ax2.legend(loc="lower right")
        _ax2.grid(True, alpha=0.3)

        _fig2.tight_layout()
        _fig2.savefig("robustness_plot.pdf", format="pdf", bbox_inches="tight")

    _fig1, _fig2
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
    translate_mlp_dynamic,
    ui_alt_conv,
    ui_d,
    ui_epochs,
    ui_hidden,
    ui_layers,
    ui_noise,
    ui_rule,
    ui_samples,
):
    sweep_lrs = [0.01, 0.005, 0.001, 0.0005, 0.0001]
    sweep_wds = [0.01, 0.001, 0.0001, 0.00001, 0.0]

    lr_labels = ["1e-2", "5e-3", "1e-3", "5e-4", "1e-4"]
    wd_labels = ["1e-2", "1e-3", "1e-4", "1e-5", "0.0"]

    hm_gcn_opt = np.zeros((len(sweep_wds), len(sweep_lrs)))
    hm_alt_opt = np.zeros((len(sweep_wds), len(sweep_lrs)))
    hm_mlp_opt = np.zeros((len(sweep_wds), len(sweep_lrs)))

    _hm_epochs = max(10, ui_epochs.value)

    with mo.status.spinner(
        f"Running Optimization Heatmaps (Training 75 models for {_hm_epochs} epochs)..."
    ):
        generate_gcn_dataset(
            rule=ui_rule.value,
            num_samples=ui_samples.value,
            save_path="data/_tmp_opt.pt",
            noise_std=ui_noise.value,
            d=ui_d.value,
            seed=42,
        )
        _pyg_data = translate_gcn_dataset("data/_tmp_opt.pt", "data/_opt_pyg.pt")
        _mlp_data = translate_mlp_dynamic("data/_tmp_opt.pt", "data/_opt_mlp.pt")

        for _i, _wd in enumerate(sweep_wds):
            for _j, _lr in enumerate(sweep_lrs):
                _hgcn, _ = train_and_evaluate(
                    _pyg_data,
                    hidden_width=ui_hidden.value,
                    layers=ui_layers.value,
                    epochs=_hm_epochs,
                    lr=_lr,
                    wd=_wd,
                    model_type="gcn",
                    seed=42,
                )
                _halt, _ = train_and_evaluate(
                    _pyg_data,
                    hidden_width=ui_hidden.value,
                    layers=ui_layers.value,
                    epochs=_hm_epochs,
                    lr=_lr,
                    wd=_wd,
                    model_type="alt",
                    alt_conv=ui_alt_conv.value,
                    seed=42,
                )
                _hmlp, _ = train_and_evaluate(
                    _mlp_data,
                    hidden_width=ui_hidden.value,
                    layers=ui_layers.value,
                    epochs=_hm_epochs,
                    lr=_lr,
                    wd=_wd,
                    model_type="mlp",
                    d=ui_d.value,
                    seed=42,
                )

                hm_gcn_opt[_i, _j] = _hgcn["val_acc"][-1]
                hm_alt_opt[_i, _j] = _halt["val_acc"][-1]
                hm_mlp_opt[_i, _j] = _hmlp["val_acc"][-1]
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
        value=[r.value for r in TopologyRule],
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
    translate_gcn_dataset,
    translate_mlp_dynamic,
    ui_alt_conv,
    ui_d,
    ui_epochs,
    ui_hidden,
    ui_layers,
    ui_lr,
    ui_noise,
    ui_samples,
    ui_seeds,
    ui_sweep_rules,
    ui_wd,
):
    rule_acc_gcn, rule_acc_alt, rule_acc_mlp = {}, {}, {}

    with mo.status.spinner(f"Running topology sweeps ({ui_seeds.value} seeds)..."):
        if ui_sweep_rules.value:
            for _rule in ui_sweep_rules.value:
                _a_gcn, _a_alt, _a_mlp = [], [], []

                for _seed_idx in range(ui_seeds.value):
                    _curr_seed = 42 + _seed_idx
                    generate_gcn_dataset(
                        rule=_rule,
                        num_samples=ui_samples.value,
                        save_path="data/_tmp_v_raw.pt",
                        noise_std=ui_noise.value,
                        d=ui_d.value,
                        seed=_curr_seed,
                    )

                    _pyg_data = translate_gcn_dataset(
                        "data/_tmp_v_raw.pt", "data/_tmp_v.pt"
                    )
                    _mlp_data = translate_mlp_dynamic(
                        "data/_tmp_v_raw.pt", "data/_tmp_v_mlp.pt"
                    )

                    _hgcn, _ = train_and_evaluate(
                        _pyg_data,
                        hidden_width=ui_hidden.value,
                        layers=ui_layers.value,
                        epochs=ui_epochs.value,
                        lr=ui_lr.value,
                        wd=ui_wd.value,
                        model_type="gcn",
                        alt_conv=ui_alt_conv.value,
                        d=ui_d.value,
                        seed=_curr_seed,
                    )
                    _halt, _ = train_and_evaluate(
                        _pyg_data,
                        hidden_width=ui_hidden.value,
                        layers=ui_layers.value,
                        epochs=ui_epochs.value,
                        lr=ui_lr.value,
                        wd=ui_wd.value,
                        model_type="alt",
                        alt_conv=ui_alt_conv.value,
                        d=ui_d.value,
                        seed=_curr_seed,
                    )
                    _hmlp, _ = train_and_evaluate(
                        _mlp_data,
                        hidden_width=ui_hidden.value,
                        layers=ui_layers.value,
                        epochs=ui_epochs.value,
                        lr=ui_lr.value,
                        wd=ui_wd.value,
                        model_type="mlp",
                        alt_conv=ui_alt_conv.value,
                        d=ui_d.value,
                        seed=_curr_seed,
                    )

                    _a_gcn.append(_hgcn["val_acc"][-1])
                    _a_alt.append(_halt["val_acc"][-1])
                    _a_mlp.append(_hmlp["val_acc"][-1])

                _r_name = _rule.name.split("_")[0]

                rule_acc_gcn[_r_name] = np.mean(_a_gcn)
                rule_acc_alt[_r_name] = np.mean(_a_alt)
                rule_acc_mlp[_r_name] = np.mean(_a_mlp)
    return rule_acc_alt, rule_acc_gcn, rule_acc_mlp


@app.cell
def _(
    mo,
    np,
    plt,
    rule_acc_alt,
    rule_acc_gcn,
    rule_acc_mlp,
    ui_alt_conv,
    ui_noise,
    ui_samples,
    ui_sweep_rules,
):
    _fig_out = None
    if ui_sweep_rules.value:
        _fig, _ax1 = plt.subplots(1, 1, figsize=(12, 5))

        _names = list(rule_acc_gcn.keys())
        _x = np.arange(len(_names))
        _w = 0.25

        _bars_gcn1 = _ax1.bar(
            _x - _w, list(rule_acc_gcn.values()), _w, label="GCN", color="purple"
        )
        _bars_alt1 = _ax1.bar(
            _x, list(rule_acc_alt.values()), _w, label=ui_alt_conv.value, color="teal"
        )
        _bars_mlp1 = _ax1.bar(
            _x + _w,
            list(rule_acc_mlp.values()),
            _w,
            label="MLP",
            color="gray",
            alpha=0.7,
        )

        _ax1.set_title(
            f"Architecture Expressivity (Samples: {ui_samples.value}, Noise: {ui_noise.value})"
        )
        _ax1.set_ylabel("Validation Metric")
        _ax1.set_xticks(_x)
        _ax1.set_xticklabels(_names)
        _ax1.set_ylim(0.4, 1.05)
        _ax1.axhline(0.5, color="r", linestyle="--", alpha=0.8, label="Random Guess")

        for _bars, _color in zip(
            [_bars_gcn1, _bars_alt1, _bars_mlp1], ["purple", "teal", "gray"]
        ):
            for _b in _bars:
                _ax1.text(
                    _b.get_x() + _b.get_width() / 2,
                    _b.get_height() + 0.01,
                    f"{_b.get_height():.2f}",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                    fontsize=9,
                    color=_color,
                )
        _ax1.legend(loc="lower right")

        _fig.tight_layout()
        _fig_out = _fig

    _fig_out if _fig_out is not None else mo.md(
        "*Enable 'Sweep Rules' to see the comparison plot.*"
    )
    return


@app.cell
def _(Dataset, Enum, Label, TopologyRule, math, nx, torch):
    class LegacyTopologyRule(Enum):
        # CATEGORY 1: Trivial Features (MLP, GCN, GIN succeed)
        V1_TRIVIAL_STAR_PATH = "Cat 1: Star Hub vs Long Path (Different Degrees)"
        V2_TRIVIAL_DENSITY = "Cat 1: Dense Graph vs Sparse Graph (Different Degrees)"
        V3_TRIVIAL_COMPLETE_CYCLE = (
            "Cat 1: Complete Graph vs Cycle Graph (Extreme Degree Delta)"
        )

        # CATEGORY 2: Relational Neighborhoods (MLP fails, GCN & GIN succeed)
        V4_RELATIONAL_SNAKE = (
            "Cat 2: 1 Long Path vs 1 Cycle + Isolated Edge (Identical Degrees)"
        )
        V5_RELATIONAL_FRAGMENTS = "Cat 2: Paths vs Squares + Edges (Identical Degrees)"
        V6_RELATIONAL_ADJACENT_CHORDS = (
            "Cat 2: Adjacent Chords vs Distant Chords (Mean-Pool Distinguishable)"
        )

        # CATEGORY 3: Sum-Pooling Isomorphism (MLP & GCN fail, GIN succeeds)
        V7_ISOMORPH_PAN = "Cat 3: Triangle Pan vs Square Pan (Identical Degrees)"
        V8_ISOMORPH_RINGS = "Cat 3: 1 Large Cycle vs 2 Small Cycles (Strict 2-Regular)"
        V9_ISOMORPH_PENDANTS = (
            "Cat 3: Cycle with Adjacent vs Distanced Pendants (Identical Degrees)"
        )

        # CATEGORY 4: Beyond 1-WL (MPNNs Fail; MLP exploits global variance)
        V10_BEYOND_1WL_CLIQUES = (
            "Cat 4: Disjoint K4 Cliques vs Circular Ladder (Strict 3-Regular)"
        )
        V11_BEYOND_1WL_LADDERS = (
            "Cat 4: Circular Ladder vs Möbius Ladder (1-WL Indistinguishable)"
        )
        V12_BEYOND_1WL_BIPARTITE_CIRCULANT = (
            "Cat 4: Complete Bipartite vs Circulant (Strict N/2-Regular)"
        )

    class LegacyCustomGCNDataset(Dataset):
        def __init__(
            self,
            rule: TopologyRule,
            size: int = 1024,
            d: int = 64,
            noise_std: float = 0.15,
            seed: int = 42,
        ):
            self.rule = rule
            self.size = size
            self.d = d
            self.noise_std = noise_std
            self.seed = seed

            self.N = int(math.sqrt(self.d))
            if self.N * self.N != self.d:
                raise ValueError(
                    f"Vector dimension d={self.d} must be a perfect square."
                )
            if self.N < 8 or self.N % 4 != 0:
                raise ValueError(
                    "N must be a multiple of 4 (>= 8) for these precise archetypes."
                )

        def __len__(self) -> int:
            return self.size

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, Label]:
            generator = torch.Generator().manual_seed(self.seed + idx)
            y = idx % 2
            _nx_seed = self.seed + idx

            # ==========================================
            # CAT 1: TRIVIAL (MLP, GCN, GIN Win)
            # ==========================================
            if self.rule == TopologyRule.V1_TRIVIAL_STAR_PATH:
                G = nx.star_graph(self.N - 1) if y == 1 else nx.path_graph(self.N)

            elif self.rule == TopologyRule.V2_TRIVIAL_DENSITY:
                p = 0.8 if y == 1 else 0.15
                G = nx.erdos_renyi_graph(self.N, p=p, seed=_nx_seed)

            elif self.rule == TopologyRule.V3_TRIVIAL_COMPLETE_CYCLE:
                G = nx.complete_graph(self.N) if y == 1 else nx.cycle_graph(self.N)

            # ==========================================
            # CAT 2: RELATIONAL (GCN & GIN Win, MLP Fails)
            # ==========================================
            elif self.rule == TopologyRule.V4_RELATIONAL_SNAKE:
                if y == 1:
                    G = nx.path_graph(self.N)
                else:
                    G = nx.disjoint_union(nx.cycle_graph(self.N - 2), nx.path_graph(2))

            elif self.rule == TopologyRule.V5_RELATIONAL_FRAGMENTS:
                if y == 1:
                    paths = [nx.path_graph(4) for _ in range(self.N // 4)]
                    G = nx.disjoint_union_all(paths)
                else:
                    edges = [nx.path_graph(2) for _ in range(self.N // 4)]
                    squares = [nx.cycle_graph(4) for _ in range(self.N // 8)]
                    G = nx.disjoint_union_all(edges + squares)

            elif self.rule == TopologyRule.V6_RELATIONAL_ADJACENT_CHORDS:
                G = nx.cycle_graph(self.N)
                if y == 1:
                    G.add_edge(0, 2)
                    G.add_edge(1, 3)
                else:
                    G.add_edge(0, 2)
                    G.add_edge(self.N // 2, (self.N // 2) + 2)

            # ==========================================
            # CAT 3: SUM-POOLING ISOMORPHISM (GIN Wins, GCN & MLP Fail)
            # ==========================================
            elif self.rule == TopologyRule.V7_ISOMORPH_PAN:
                if y == 1:
                    G = nx.cycle_graph(3)
                    G.add_edges_from([(i, i + 1) for i in range(2, self.N - 1)])
                else:
                    G = nx.cycle_graph(4)
                    G.add_edges_from([(i, i + 1) for i in range(3, self.N - 1)])

            elif self.rule == TopologyRule.V8_ISOMORPH_RINGS:
                if y == 1:
                    G = nx.cycle_graph(self.N)
                else:
                    G = nx.disjoint_union(
                        nx.cycle_graph(self.N // 2), nx.cycle_graph(self.N // 2)
                    )

            elif self.rule == TopologyRule.V9_ISOMORPH_PENDANTS:
                G = nx.cycle_graph(self.N - 2)
                G.add_nodes_from([self.N - 2, self.N - 1])
                G.add_edge(0, self.N - 2)
                if y == 1:
                    G.add_edge(1, self.N - 1)
                else:
                    G.add_edge((self.N - 2) // 2, self.N - 1)

            # ==========================================
            # CAT 4: BEYOND 1-WL (MPNNs Fail; MLP may exploit global spectral variance)
            # ==========================================
            elif self.rule == TopologyRule.V10_BEYOND_1WL_CLIQUES:
                if y == 1:
                    cliques = [nx.complete_graph(4) for _ in range(self.N // 4)]
                    G = nx.disjoint_union_all(cliques)
                else:
                    G = nx.circular_ladder_graph(self.N // 2)

            elif self.rule == TopologyRule.V11_BEYOND_1WL_LADDERS:
                if y == 1:
                    G = nx.circular_ladder_graph(self.N // 2)
                else:
                    G = nx.cycle_graph(self.N)
                    for i in range(self.N // 2):
                        G.add_edge(i, i + (self.N // 2))

            elif self.rule == TopologyRule.V12_BEYOND_1WL_BIPARTITE_CIRCULANT:
                if y == 1:
                    G = nx.complete_bipartite_graph(self.N // 2, self.N // 2)
                else:
                    offsets = list(range(1, (self.N // 4) + 1))
                    G = nx.circulant_graph(self.N, offsets)
            else:
                G = nx.empty_graph(self.N)

            # Shuffle and serialize to vector
            mapping = dict(
                zip(G.nodes(), torch.randperm(self.N, generator=generator).tolist())
            )
            G = nx.relabel_nodes(G, mapping)
            matrix = torch.zeros((self.N, self.N))
            for u, v in G.edges():
                matrix[u, v] = matrix[v, u] = 1.0

            degrees = matrix.sum(dim=1)
            node_features = degrees + (
                torch.randn(self.N, generator=generator) * self.noise_std
            )
            matrix += torch.diag(node_features)

            return matrix.flatten(), y, Label.RELATIONAL

    return


if __name__ == "__main__":
    app.run()
