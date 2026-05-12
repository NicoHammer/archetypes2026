import marimo

__generated_with = "0.23.3"
app = marimo.App(auto_download=["html"])


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader as StdDataLoader
    from torch_geometric.loader import DataLoader as PyGDataLoader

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
        GCN,
        Label,
        MLP,
        PyGDataLoader,
        StdDataLoader,
        math,
        mo,
        np,
        nx,
        plt,
        torch,
        translate_gcn_dataset,
        translate_mlp_dynamic,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Procedural Dataset Generation (Generalized Topological Variants)

    The rules below have been generalized to support any valid dimension $N$.
    They are designed to test the limits of Graph Convolutional architectures and the 1-Weisfeiler-Lehman test.
    """)
    return


@app.cell
def _(Dataset, Enum, Label, math, mo, nx, torch):
    class TopologyRule(Enum):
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

    class CustomGCNDataset(Dataset):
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
        value=TopologyRule.V4_RELATIONAL_SNAKE.value,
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
    ui_hidden = mo.ui.slider(start=8, stop=128, step=8, value=32, label="Hidden Width")
    ui_lr = mo.ui.number(value=0.005, step=0.001, label="Learning Rate")
    ui_seeds = mo.ui.slider(
        start=1, stop=5, step=1, value=1, label="Number of Seeds (Averaging)"
    )

    ui_d = mo.ui.dropdown(
        options={
            "64 (8 Nodes)": 64,
            "144 (12 Nodes)": 144,
            "256 (16 Nodes)": 256,
        },
        value="64 (8 Nodes)",
        label="Vector Dimension (d)",
    )

    controls = mo.vstack(
        [ui_d, ui_samples, ui_noise, ui_epochs, ui_hidden, ui_lr, ui_seeds]
    )
    controls
    return ui_d, ui_epochs, ui_hidden, ui_lr, ui_noise, ui_samples, ui_seeds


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
        value="spring",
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
        value=["Node IDs", "Node Values"],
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
        _fig, _ax = plt.subplots(figsize=(7, 6))

        _edges = _data.edge_index.t().tolist()
        _has_weights = hasattr(_data, "edge_weight") and _data.edge_weight is not None
        _weights = _data.edge_weight.tolist() if _has_weights else [1.0] * len(_edges)

        _edge_dict = {(u, v): w for (u, v), w in zip(_edges, _weights)}

        _G_layout = nx.Graph()
        _nodes = list(range(_data.num_nodes))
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

        _features = _data.x.flatten().tolist()
        _node_labels = {}
        for i in _nodes:
            parts = []
            if "Node IDs" in ui_show_labels.value:
                parts.append(str(i))
            if "Node Values" in ui_show_labels.value:
                parts.append(f"({_features[i]:.2f})")
            _node_labels[i] = "\n".join(parts)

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

        _ax.set_title(_title)
        _ax.axis("off")
        _fig.tight_layout()
        _figs.append(_fig)

    display_graphs = mo.hstack(_figs, justify="space-around", wrap=True)
    display_graphs
    return


@app.cell
def _(F, GCN, MLP, PyGDataLoader, StdDataLoader, torch):
    from torch import nn
    from torch_geometric.nn import GINConv, global_add_pool

    class SimpleGIN(nn.Module):
        def __init__(self, node_dim, hidden_dims, dropout=0.0):
            super().__init__()
            self.layers = nn.ModuleList()

            def make_mlp(in_d, out_d):
                return nn.Sequential(
                    nn.Linear(in_d, out_d),
                    nn.BatchNorm1d(out_d),
                    nn.ReLU(),
                    nn.Linear(out_d, out_d),
                    nn.BatchNorm1d(out_d),
                    nn.ReLU(),
                )

            self.layers.append(
                GINConv(make_mlp(node_dim, hidden_dims[0]), train_eps=True)
            )
            for i in range(1, len(hidden_dims)):
                self.layers.append(
                    GINConv(
                        make_mlp(hidden_dims[i - 1], hidden_dims[i]), train_eps=True
                    )
                )

            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(hidden_dims[-1], 1)

        def forward(self, x, edge_index, batch):
            for layer in self.layers:
                x = layer(x, edge_index)
                x = self.dropout(x)
            x = global_add_pool(x, batch)
            return self.classifier(x)

    def train_and_evaluate(
        dataset, hidden_width, epochs, lr, seed=42, model_type="gcn", d=64
    ):
        split_idx = int(len(dataset) * 0.8)
        train_data = dataset[:split_idx]
        val_data = dataset[split_idx:]

        torch.manual_seed(seed)

        if model_type == "gcn":
            train_loader = PyGDataLoader(train_data, batch_size=32, shuffle=True)
            val_loader = PyGDataLoader(val_data, batch_size=32, shuffle=False)
            model = GCN(
                node_dim=1,
                hidden_dims=[hidden_width, hidden_width],
                learning_rate=lr,
                weight_decay=1e-5,
                dropout=0.0,
            )
        elif model_type == "gin":
            train_loader = PyGDataLoader(train_data, batch_size=32, shuffle=True)
            val_loader = PyGDataLoader(val_data, batch_size=32, shuffle=False)
            model = SimpleGIN(
                node_dim=1, hidden_dims=[hidden_width, hidden_width], dropout=0.0
            )
        else:
            train_loader = StdDataLoader(train_data, batch_size=32, shuffle=True)
            val_loader = StdDataLoader(val_data, batch_size=32, shuffle=False)
            model = MLP(
                input_dim=d,
                hidden_dims=[hidden_width, hidden_width],
                learning_rate=lr,
                weight_decay=1e-5,
                dropout=0.0,
            )

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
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
                elif model_type == "gin":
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
                        y_true = batch.y.float().view(-1, 1)
                    elif model_type == "gin":
                        logits = model(batch.x, batch.edge_index, batch.batch)
                        y_true = batch.y.float().view(-1, 1)
                    else:
                        x_batch, y_batch = batch
                        logits = model(x_batch)
                        y_true = y_batch.float().view(-1, 1)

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


@app.cell
def _(
    base_mlp_data,
    base_pyg_data,
    mo,
    train_and_evaluate,
    ui_d,
    ui_epochs,
    ui_hidden,
    ui_lr,
):
    mo.md("### 4. Single-Run Baseline Evaluation")

    gcn_history, gcn_params = train_and_evaluate(
        base_pyg_data,
        hidden_width=ui_hidden.value,
        epochs=ui_epochs.value,
        lr=ui_lr.value,
        model_type="gcn",
        seed=42,
    )
    gin_history, gin_params = train_and_evaluate(
        base_pyg_data,
        hidden_width=ui_hidden.value,
        epochs=ui_epochs.value,
        lr=ui_lr.value,
        model_type="gin",
        seed=42,
    )
    mlp_history, mlp_params = train_and_evaluate(
        base_mlp_data,
        hidden_width=ui_hidden.value,
        epochs=ui_epochs.value,
        lr=ui_lr.value,
        model_type="mlp",
        d=ui_d.value,
        seed=42,
    )
    return (
        gcn_history,
        gcn_params,
        gin_history,
        gin_params,
        mlp_history,
        mlp_params,
    )


@app.cell
def _(
    gcn_history,
    gcn_params,
    gin_history,
    gin_params,
    mlp_history,
    mlp_params,
    plt,
    ui_epochs,
):
    _fig, (_ax1, _ax2, _ax3) = plt.subplots(1, 3, figsize=(18, 5))

    for _ax, _hist, _params, _title, _color in [
        (_ax1, gcn_history, gcn_params, "GCN", "purple"),
        (_ax2, gin_history, gin_params, "GIN", "teal"),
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
    ---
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
    ui_d,
    ui_epochs,
    ui_hidden,
    ui_lr,
    ui_noise,
    ui_rule,
    ui_seeds,
):
    size_sweep_vals = [128, 256, 512, 1024]
    size_acc_gcn, size_acc_gin, size_acc_mlp = [], [], []

    with mo.status.spinner(f"Running Sample Size Sweep ({ui_seeds.value} seeds)..."):
        for _s in size_sweep_vals:
            _a_gcn, _a_gin, _a_mlp = [], [], []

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
                    ui_hidden.value,
                    ui_epochs.value,
                    ui_lr.value,
                    model_type="gcn",
                    seed=_curr_seed,
                )
                _hgin, _ = train_and_evaluate(
                    _pyg_data,
                    ui_hidden.value,
                    ui_epochs.value,
                    ui_lr.value,
                    model_type="gin",
                    seed=_curr_seed,
                )
                _hmlp, _ = train_and_evaluate(
                    _mlp_data,
                    ui_hidden.value,
                    ui_epochs.value,
                    ui_lr.value,
                    model_type="mlp",
                    d=ui_d.value,
                    seed=_curr_seed,
                )

                _a_gcn.append(_hgcn["val_acc"][-1])
                _a_gin.append(_hgin["val_acc"][-1])
                _a_mlp.append(_hmlp["val_acc"][-1])

            size_acc_gcn.append(np.mean(_a_gcn))
            size_acc_gin.append(np.mean(_a_gin))
            size_acc_mlp.append(np.mean(_a_mlp))
    return size_acc_gcn, size_acc_gin, size_acc_mlp, size_sweep_vals


@app.cell
def _(plt, size_acc_gcn, size_acc_gin, size_acc_mlp, size_sweep_vals):
    _fig, _ax1 = plt.subplots(1, 1, figsize=(8, 4))

    _ax1.plot(size_sweep_vals, size_acc_gcn, marker="o", color="purple", label="GCN")
    _ax1.plot(size_sweep_vals, size_acc_gin, marker="D", color="teal", label="GIN")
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
    ---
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
    ui_d,
    ui_epochs,
    ui_lr,
    ui_seeds,
):
    cap_sweep_vals = [8, 16, 32, 64]
    cap_acc_gcn, cap_acc_gin, cap_acc_mlp = [], [], []
    cap_params_gcn, cap_params_gin, cap_params_mlp = [], [], []

    with mo.status.spinner(f"Running Capacity Sweep ({ui_seeds.value} seeds)..."):
        for _w in cap_sweep_vals:
            _a_gcn, _a_gin, _a_mlp = [], [], []
            _p_gcn, _p_gin, _p_mlp = 0, 0, 0

            for _seed_idx in range(ui_seeds.value):
                _curr_seed = 42 + _seed_idx
                _hgcn, _p_gcn = train_and_evaluate(
                    base_pyg_data,
                    hidden_width=_w,
                    epochs=ui_epochs.value,
                    lr=ui_lr.value,
                    model_type="gcn",
                    seed=_curr_seed,
                )
                _hgin, _p_gin = train_and_evaluate(
                    base_pyg_data,
                    hidden_width=_w,
                    epochs=ui_epochs.value,
                    lr=ui_lr.value,
                    model_type="gin",
                    seed=_curr_seed,
                )
                _hmlp, _p_mlp = train_and_evaluate(
                    base_mlp_data,
                    hidden_width=_w,
                    epochs=ui_epochs.value,
                    lr=ui_lr.value,
                    model_type="mlp",
                    d=ui_d.value,
                    seed=_curr_seed,
                )

                _a_gcn.append(_hgcn["val_acc"][-1])
                _a_gin.append(_hgin["val_acc"][-1])
                _a_mlp.append(_hmlp["val_acc"][-1])

            cap_acc_gcn.append(np.mean(_a_gcn))
            cap_params_gcn.append(_p_gcn)
            cap_acc_gin.append(np.mean(_a_gin))
            cap_params_gin.append(_p_gin)
            cap_acc_mlp.append(np.mean(_a_mlp))
            cap_params_mlp.append(_p_mlp)
    return (
        cap_acc_gcn,
        cap_acc_gin,
        cap_acc_mlp,
        cap_params_gcn,
        cap_params_gin,
        cap_params_mlp,
    )


@app.cell
def _(
    cap_acc_gcn,
    cap_acc_gin,
    cap_acc_mlp,
    cap_params_gcn,
    cap_params_gin,
    cap_params_mlp,
    plt,
):
    _fig, _ax1 = plt.subplots(1, 1, figsize=(8, 4))

    _ax1.plot(cap_params_gcn, cap_acc_gcn, marker="o", color="purple", label="GCN")
    _ax1.plot(cap_params_gin, cap_acc_gin, marker="D", color="teal", label="GIN")
    _ax1.plot(
        cap_params_mlp,
        cap_acc_mlp,
        marker="s",
        color="gray",
        label="MLP",
    )
    _ax1.set_title("Expressivity: Accuracy")
    _ax1.set_xlabel("Trainable Parameters")
    _ax1.set_ylabel("Validation Metric")
    _ax1.set_ylim(0.0, 1.05)
    _ax1.set_xscale("log")
    _ax1.axhline(0.5, color="r", linestyle="--", alpha=0.5, label="Random")
    _ax1.legend()
    _ax1.grid(True, alpha=0.3)

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ---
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
    ui_d,
    ui_epochs,
    ui_hidden,
    ui_lr,
    ui_rule,
    ui_samples,
    ui_seeds,
):
    noise_sweep_vals = [0.0, 0.2, 0.5, 1.0, 2.0]
    noise_acc_gcn, noise_acc_gin, noise_acc_mlp = [], [], []

    with mo.status.spinner(f"Running Noise Sweep ({ui_seeds.value} seeds)..."):
        for _n_val in noise_sweep_vals:
            _a_gcn, _a_gin, _a_mlp = [], [], []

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
                    ui_hidden.value,
                    ui_epochs.value,
                    ui_lr.value,
                    model_type="gcn",
                    seed=_curr_seed,
                )
                _hgin, _ = train_and_evaluate(
                    _pyg_data,
                    ui_hidden.value,
                    ui_epochs.value,
                    ui_lr.value,
                    model_type="gin",
                    seed=_curr_seed,
                )
                _hmlp, _ = train_and_evaluate(
                    _mlp_data,
                    ui_hidden.value,
                    ui_epochs.value,
                    ui_lr.value,
                    model_type="mlp",
                    d=ui_d.value,
                    seed=_curr_seed,
                )

                _a_gcn.append(_hgcn["val_acc"][-1])
                _a_gin.append(_hgin["val_acc"][-1])
                _a_mlp.append(_hmlp["val_acc"][-1])

            noise_acc_gcn.append(np.mean(_a_gcn))
            noise_acc_gin.append(np.mean(_a_gin))
            noise_acc_mlp.append(np.mean(_a_mlp))
    return noise_acc_gcn, noise_acc_mlp, noise_sweep_vals


@app.cell
def _(noise_acc_gcn, noise_acc_mlp, noise_sweep_vals, plt):
    _fig, _ax1 = plt.subplots(1, 1, figsize=(8, 4))

    _ax1.plot(noise_sweep_vals, noise_acc_gcn, marker="o", color="purple", label="GCN")
    # _ax1.plot(noise_sweep_vals, noise_acc_gin, marker="D", color="teal", label="GIN")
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
    plt.rcParams.update(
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
    )

    # ==========================================
    # DATA EFFICIENCY PLOT
    # ==========================================
    _fig1, _ax1 = plt.subplots(1, 1, figsize=(10, 4.5))

    _ax1.plot(size_sweep_vals, size_acc_gcn, marker="o", color="purple", label="GCN")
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

    _ax2.plot(noise_sweep_vals, noise_acc_gcn, marker="o", color="purple", label="GCN")
    _ax2.plot(noise_sweep_vals, noise_acc_mlp, marker="s", color="gray", label="MLP")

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


@app.cell
def _(mo):
    mo.md("""
    ---
    ### 8. 2D Heatmap Grid: Performance vs. Sample Size and Parameters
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
    ui_d,
    ui_epochs,
    ui_lr,
    ui_noise,
    ui_rule,
):
    hm_sizes = [128, 512, 1024]
    hm_widths = [8, 16, 32, 64]

    hm_gcn = np.zeros((len(hm_sizes), len(hm_widths)))
    hm_gin = np.zeros((len(hm_sizes), len(hm_widths)))
    hm_mlp = np.zeros((len(hm_sizes), len(hm_widths)))

    _hm_epochs = max(10, ui_epochs.value)

    with mo.status.spinner(
        f"Generating 2D Heatmaps (Training 36 models for {_hm_epochs} epochs)..."
    ):
        for _i, _s in enumerate(hm_sizes):
            generate_gcn_dataset(
                rule=ui_rule.value,
                num_samples=_s,
                save_path="data/_tmp_hm.pt",
                noise_std=ui_noise.value,
                d=ui_d.value,
                seed=42,
            )
            _pyg_data = translate_gcn_dataset("data/_tmp_hm.pt", "data/_hm_pyg.pt")
            _mlp_data = translate_mlp_dynamic("data/_tmp_hm.pt", "data/_hm_mlp.pt")

            for _j, _w in enumerate(hm_widths):
                _hgcn, _ = train_and_evaluate(
                    _pyg_data, _w, _hm_epochs, ui_lr.value, model_type="gcn", seed=42
                )
                _hgin, _ = train_and_evaluate(
                    _pyg_data, _w, _hm_epochs, ui_lr.value, model_type="gin", seed=42
                )
                _hmlp, _ = train_and_evaluate(
                    _mlp_data,
                    _w,
                    _hm_epochs,
                    ui_lr.value,
                    model_type="mlp",
                    d=ui_d.value,
                    seed=42,
                )

                hm_gcn[_i, _j] = _hgcn["val_acc"][-1]
                hm_gin[_i, _j] = _hgin["val_acc"][-1]
                hm_mlp[_i, _j] = _hmlp["val_acc"][-1]
    return hm_gcn, hm_gin, hm_mlp, hm_sizes, hm_widths


@app.cell
def _(hm_gcn, hm_gin, hm_mlp, hm_sizes, hm_widths, np, plt, ui_epochs):
    _fig, _axes = plt.subplots(1, 3, figsize=(18, 5))
    _hm_epochs = max(10, ui_epochs.value)

    _titles = ["GCN", "GIN", "MLP"]
    _matrices = [hm_gcn, hm_gin, hm_mlp]
    _cmaps = ["Purples", "GnBu", "Greys"]

    for _ax, _matrix, _title, _cmap in zip(_axes, _matrices, _titles, _cmaps):
        _im = _ax.imshow(_matrix, cmap=_cmap, origin="lower", vmin=0.4, vmax=1.0)
        _ax.set_xticks(np.arange(len(hm_widths)))
        _ax.set_yticks(np.arange(len(hm_sizes)))
        _ax.set_xticklabels(hm_widths)
        _ax.set_yticklabels(hm_sizes)
        _ax.set_xlabel("Hidden Width")
        _ax.set_ylabel("Sample Size")
        _ax.set_title(f"{_title} Accuracy Grid ({_hm_epochs} epochs)")

        for _i in range(len(hm_sizes)):
            for _j in range(len(hm_widths)):
                _text_color = "white" if _matrix[_i, _j] > 0.75 else "black"
                _ax.text(
                    _j,
                    _i,
                    f"{_matrix[_i, _j]:.2f}",
                    ha="center",
                    va="center",
                    color=_text_color,
                    fontweight="bold",
                )

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ---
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
    translate_gcn_dataset,
    translate_mlp_dynamic,
    ui_d,
    ui_epochs,
    ui_hidden,
    ui_lr,
    ui_noise,
    ui_samples,
    ui_seeds,
    ui_sweep_rules,
):
    rule_acc_gcn, rule_acc_gin, rule_acc_mlp = {}, {}, {}

    with mo.status.spinner(f"Running topology sweeps ({ui_seeds.value} seeds)..."):
        if ui_sweep_rules.value:
            for _rule in ui_sweep_rules.value:
                _a_gcn, _a_gin, _a_mlp = [], [], []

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
                        ui_hidden.value,
                        ui_epochs.value,
                        ui_lr.value,
                        model_type="gcn",
                        seed=_curr_seed,
                    )
                    _hgin, _ = train_and_evaluate(
                        _pyg_data,
                        ui_hidden.value,
                        ui_epochs.value,
                        ui_lr.value,
                        model_type="gin",
                        seed=_curr_seed,
                    )
                    _hmlp, _ = train_and_evaluate(
                        _mlp_data,
                        ui_hidden.value,
                        ui_epochs.value,
                        ui_lr.value,
                        model_type="mlp",
                        d=ui_d.value,
                        seed=_curr_seed,
                    )

                    _a_gcn.append(_hgcn["val_acc"][-1])
                    _a_gin.append(_hgin["val_acc"][-1])
                    _a_mlp.append(_hmlp["val_acc"][-1])

                _r_name = _rule.name.split("_")[0]

                rule_acc_gcn[_r_name] = np.mean(_a_gcn)
                rule_acc_gin[_r_name] = np.mean(_a_gin)
                rule_acc_mlp[_r_name] = np.mean(_a_mlp)
    return rule_acc_gcn, rule_acc_gin, rule_acc_mlp


@app.cell
def _(
    mo,
    np,
    plt,
    rule_acc_gcn,
    rule_acc_gin,
    rule_acc_mlp,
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
        _bars_gin1 = _ax1.bar(
            _x, list(rule_acc_gin.values()), _w, label="GIN", color="teal"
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
            [_bars_gcn1, _bars_gin1, _bars_mlp1], ["purple", "teal", "gray"]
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


if __name__ == "__main__":
    app.run()
