import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import torch
    import torch.nn.functional as F
    from torch_geometric.loader import DataLoader

    repo_root = Path(__file__).resolve().parents[1]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    import matplotlib.pyplot as plt
    import networkx as nx
    from data_generation.gcn_gen import generate_gcn_dataset
    from models.gcn import GCN
    from translation.to_gcn import translate_gcn_dataset

    return (
        DataLoader,
        F,
        GCN,
        generate_gcn_dataset,
        mo,
        nx,
        plt,
        torch,
        translate_gcn_dataset,
    )


@app.cell
def _(mo):
    mo.md("""
    # GCN Independent Exploration & Research Lab

    This notebook serves as an independent experimental surface for the GCN archetype.
    **It explicitly bypasses the global `config.py`** to allow rapid, isolated manipulation of:
    - Hidden capacity (Parameters)
    - Dataset size (Sample limits)
    - Feature corruption (Noise levels)

    It includes a lightweight, built-in PyTorch training loop to instantly visualize learning curves and generate the 2D sweep heuristics required for the thesis methodology.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 1. Global Experiment Controls
    Adjust these to set the baseline for the dataset and the single-run training loop.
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
        start=1, stop=50, step=1, value=20, label="Training Epochs"
    )
    ui_hidden = mo.ui.slider(
        start=8, stop=128, step=8, value=32, label="GCN Hidden Width"
    )
    ui_lr = mo.ui.number(value=0.005, step=0.001, label="Learning Rate")

    controls = mo.vstack([ui_samples, ui_noise, ui_epochs, ui_hidden, ui_lr])
    controls
    return ui_epochs, ui_hidden, ui_lr, ui_noise, ui_samples


@app.cell
def _(generate_gcn_dataset, translate_gcn_dataset, ui_noise, ui_samples):
    _raw = generate_gcn_dataset(
        num_samples=ui_samples.value,
        save_path="data/_tmp_notebook_raw.pt",
        n=64,
        noise_std=ui_noise.value,
        seed=42,
    )

    base_pyg_data = translate_gcn_dataset(
        "data/_tmp_notebook_raw.pt", "data/_tmp_notebook.pt"
    )
    return (base_pyg_data,)


@app.cell
def _(base_pyg_data, mo, nx, plt):
    mo.md("### 2. Topological Rule Verification")

    pos_graph = next(g for g in base_pyg_data if g.y.item() == 1.0)
    neg_graph = next(g for g in base_pyg_data if g.y.item() == 0.0)

    figs = []

    for _data, _title in [
        (pos_graph, "Positive Class (3-Clique)"),
        (neg_graph, "Negative Class (Star Graph)"),
    ]:
        _fig, _ax = plt.subplots(figsize=(7, 6))

        _G = nx.Graph()
        _nodes = list(range(_data.num_nodes))
        _G.add_nodes_from(_nodes)

        _edges = _data.edge_index.t().tolist()
        for _u, _v in _edges:
            _G.add_edge(_u, _v)

        _features = _data.x.flatten().tolist()
        _labels = {i: f"{i}\n({_features[i]:.2f})" for i in _nodes}

        _pos = nx.circular_layout(_G)

        nx.draw(
            _G,
            _pos,
            ax=_ax,
            labels=_labels,
            node_color="lightblue",
            edge_color="gray",
            node_size=1600,
            font_size=8,
            font_weight="bold",
        )
        _ax.set_title(_title)
        _fig.tight_layout()
        figs.append(_fig)

    display_graphs = mo.hstack(figs, justify="space-around", wrap=True)
    display_graphs
    return


@app.cell
def _(DataLoader, F, GCN, torch):
    def train_and_evaluate(pyg_data_list, hidden_width, epochs, lr, silent=True):
        """Self-contained training loop to bypass PyTorch Lightning overhead in the notebook."""
        split_idx = int(len(pyg_data_list) * 0.8)
        train_data = pyg_data_list[:split_idx]
        val_data = pyg_data_list[split_idx:]

        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

        model = GCN(
            node_dim=1,
            hidden_dims=[hidden_width, hidden_width],  # 2-layer GCN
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
                edge_weight = getattr(batch, "edge_weight", None)
                logits = model(batch.x, batch.edge_index, edge_weight, batch.batch)

                loss = F.binary_cross_entropy_with_logits(
                    logits, batch.y.float().view(-1, 1)
                )
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            history["loss"].append(epoch_loss / len(train_loader))

            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for batch in val_loader:
                    edge_weight = getattr(batch, "edge_weight", None)
                    logits = model(batch.x, batch.edge_index, edge_weight, batch.batch)
                    preds = (torch.sigmoid(logits) > 0.5).float()
                    correct += (preds == batch.y.float().view(-1, 1)).sum().item()
                    total += batch.y.size(0)

            history["val_acc"].append(correct / total if total > 0 else 0)

        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return history, num_params

    return (train_and_evaluate,)


@app.cell
def _(base_pyg_data, mo, train_and_evaluate, ui_epochs, ui_hidden, ui_lr):
    mo.md(
        "### 3. Baseline Training Run\nExecuting lightweight PyTorch training loop on the baseline dataset..."
    )

    base_history, base_params = train_and_evaluate(
        base_pyg_data,
        hidden_width=ui_hidden.value,
        epochs=ui_epochs.value,
        lr=ui_lr.value,
    )
    return base_history, base_params


@app.cell
def _(base_history, base_params, plt, ui_epochs):
    _fig, _ax1 = plt.subplots(figsize=(8, 4))

    _ax1.plot(
        range(1, ui_epochs.value + 1),
        base_history["loss"],
        "b-",
        marker="o",
        label="Train Loss",
    )
    _ax1.set_xlabel("Epochs")
    _ax1.set_ylabel("BCE Loss", color="b")
    _ax1.tick_params(axis="y", labelcolor="b")

    _ax2 = _ax1.twinx()
    _ax2.plot(
        range(1, ui_epochs.value + 1),
        base_history["val_acc"],
        "g-",
        marker="s",
        label="Val Accuracy",
    )
    _ax2.set_ylabel("Accuracy", color="g")
    _ax2.tick_params(axis="y", labelcolor="g")
    _ax2.set_ylim(0, 1.05)

    plt.title(f"Baseline Learning Curve ({base_params:,} Parameters)")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ---
    ### 4. Thesis Sub-Question: Performance vs. Dataset Size
    How much data does the GCN need to reliably encode the topological rule?
    """)
    return


@app.cell
def _(
    generate_gcn_dataset,
    train_and_evaluate,
    translate_gcn_dataset,
    ui_epochs,
    ui_hidden,
    ui_lr,
    ui_noise,
):
    size_sweep = [64, 128, 256, 512, 1024]
    size_results = []

    for s in size_sweep:
        # generate temporary dataset of size `s`
        generate_gcn_dataset(
            num_samples=s,
            save_path="data/_tmp_sweep_raw.pt",
            n=64,
            noise_std=ui_noise.value,
            seed=42,
        )
        _pyg_data = translate_gcn_dataset(
            "data/_tmp_sweep_raw.pt", "data/_tmp_sweep.pt"
        )

        _hist, _ = train_and_evaluate(
            _pyg_data, ui_hidden.value, ui_epochs.value, ui_lr.value
        )
        size_results.append(_hist["val_acc"][-1])  # save final epoch accuracy

    return size_results, size_sweep


@app.cell
def _(plt, size_results, size_sweep):
    _fig, _ax = plt.subplots(figsize=(7, 4))
    _ax.plot(size_sweep, size_results, marker="o", color="purple", linewidth=2)
    _ax.set_title("Data Efficiency: Accuracy vs. Sample Size")
    _ax.set_xlabel("Total Dataset Size (N)")
    _ax.set_ylabel("Final Validation Accuracy")
    _ax.set_ylim(0.4, 1.05)
    _ax.axhline(y=0.5, color="r", linestyle="--", alpha=0.5, label="Random Guess (50%)")
    _ax.legend()
    _ax.grid(True, alpha=0.3)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ---
    ### 5. Thesis Sub-Question: Performance vs. Capacity (Parameter Sweep)
    At what representational capacity does the GCN successfully converge?
    """)
    return


@app.cell
def _(base_pyg_data, train_and_evaluate, ui_epochs, ui_lr):
    width_sweep = [4, 8, 16, 32, 64]
    param_counts = []
    capacity_results = []

    for w in width_sweep:
        _hist, _p_count = train_and_evaluate(
            base_pyg_data, hidden_width=w, epochs=ui_epochs.value, lr=ui_lr.value
        )
        param_counts.append(_p_count)
        capacity_results.append(_hist["val_acc"][-1])

    return capacity_results, param_counts


@app.cell
def _(capacity_results, param_counts, plt):
    _fig, _ax = plt.subplots(figsize=(7, 4))
    _ax.plot(param_counts, capacity_results, marker="s", color="orange", linewidth=2)
    _ax.set_title("Expressivity: Accuracy vs. Parameter Count")
    _ax.set_xlabel("Trainable Parameters")
    _ax.set_ylabel("Final Validation Accuracy")
    _ax.set_ylim(0.4, 1.05)
    _ax.axhline(y=0.5, color="r", linestyle="--", alpha=0.5, label="Random Guess (50%)")
    _ax.legend()
    _ax.grid(True, alpha=0.3)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ---
    ### 6. Thesis Sub-Question: Robustness to Noise
    How does continuous node feature noise degrade the GCN's ability to classify relational topology?
    """)
    return


@app.cell
def _(
    generate_gcn_dataset,
    train_and_evaluate,
    translate_gcn_dataset,
    ui_epochs,
    ui_hidden,
    ui_lr,
    ui_samples,
):
    noise_sweep = [0.0, 0.25, 0.5, 1.0, 2.0]
    noise_results = []

    for n_val in noise_sweep:
        generate_gcn_dataset(
            num_samples=ui_samples.value,
            save_path="data/_tmp_noise_raw.pt",
            n=64,
            noise_std=n_val,
            seed=42,
        )
        _pyg_data = translate_gcn_dataset(
            "data/_tmp_noise_raw.pt", "data/_tmp_noise.pt"
        )

        _hist, _ = train_and_evaluate(
            _pyg_data, ui_hidden.value, ui_epochs.value, ui_lr.value
        )
        noise_results.append(_hist["val_acc"][-1])

    return noise_results, noise_sweep


@app.cell
def _(noise_results, noise_sweep, plt):
    _fig, _ax = plt.subplots(figsize=(7, 4))
    _ax.plot(noise_sweep, noise_results, marker="D", color="teal", linewidth=2)
    _ax.set_title("Robustness: Accuracy vs. Node Feature Noise")
    _ax.set_xlabel("Noise Standard Deviation")
    _ax.set_ylabel("Final Validation Accuracy")
    _ax.set_ylim(0.4, 1.05)
    _ax.axhline(y=0.5, color="r", linestyle="--", alpha=0.5, label="Random Guess (50%)")
    _ax.legend()
    _ax.grid(True, alpha=0.3)
    _fig.tight_layout()
    _fig
    return


if __name__ == "__main__":
    app.run()
