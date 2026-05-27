import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import torch

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from config import config
    from data_generation.rnn_gen import RNNDataset, RNNTask, generate_rnn_dataset
    from evaluation.archetype_eval import evaluate_pair
    from models.rnn import RNN
    from translation.to_rnn import translate_rnn_dataset

    return (
        Path,
        RNN,
        RNNDataset,
        RNNTask,
        config,
        evaluate_pair,
        generate_rnn_dataset,
        mo,
        torch,
    )


@app.cell
def _(mo):
    mo.md("""
    # RNN (LSTM) — Sequential Archetype Notebook

    This notebook provides an interactive view into the dataset progression based on the professor's feedback.
    Use the dropdown below to explore the tasks.
    """)
    return


@app.cell
def _(Path, config, mo):
    data_dir = Path("data")
    raw_path = data_dir / "rnn_raw.pt"
    translated_path = data_dir / "rnn.pt"

    mo.md(f"""
    ## Active Configuration

    | Parameter | Value |
    |---|---|
    | input_dim (sequence length) | {config.data.input_dim} |
    | batch_size | {config.data.batch_size} |
    | max_epochs | {config.training.max_epochs} |
    | rnn.hidden_dim | {config.rnn.sweep[20_000].hidden_dim} |
    | rnn.num_layers | {config.rnn.sweep[20_000].num_layers} |
    | rnn.dropout | {config.rnn.dropout} |
    | parameter target | 20,000 |
    """)
    return


@app.cell
def _(RNN, config, mo, torch):
    _r = config.rnn
    _model = RNN(
        input_dim=config.data.input_dim,
        hidden_dim=_r.sweep[20_000].hidden_dim,
        num_layers=_r.sweep[20_000].num_layers,
        dropout=_r.dropout,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        archetype="sequential",
    )
    _params = sum(p.numel() for p in _model.parameters() if p.requires_grad)
    _budget = 20_000

    _x = torch.randn(8, _model.seq_len, _model.input_size)
    with torch.no_grad():
        _out = _model(_x)

    mo.md(f"""
    ## Forward Pass Smoke Test

    - Parameters: **{_params:,}** / {_budget:,} ({100 * _params / _budget:.1f}% of budget)
    - Input shape: `{tuple(_x.shape)}` → Output shape: `{tuple(_out.shape)}` ✓
    """)
    return


@app.cell
def _():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
    return (plt,)


@app.cell
def _(mo):
    ui_task = mo.ui.dropdown(
        options=["CUMSUM", "ZERO_PADDED", "TREND_STOP", "COMPLEX_FEATURES"],
        value="COMPLEX_FEATURES",
        label="Select Dataset Variant"
    )
    return (ui_task,)


@app.cell
def _():
    return


@app.cell
def _(RNNDataset, RNNTask, mo, plt, ui_task):
    mo.stop(plt is None, mo.md("Install matplotlib: `uv add matplotlib`"))

    _task_enum = getattr(RNNTask, ui_task.value)
    _dataset = RNNDataset(size=200, seed=42, task=_task_enum)

    _class0, _class1 = [], []
    for _i in range(200):
        _x, _y, _ = _dataset[_i]
        if _y == 0 and len(_class0) < 2:
            _class0.append(_x)
        if _y == 1 and len(_class1) < 2:
            _class1.append(_x)
        if len(_class0) == 2 and len(_class1) == 2:
            break

    _fig, _axes = plt.subplots(2, 4, figsize=(16, 6))
    _fig.suptitle(f"Task: {ui_task.value}", fontsize=13)

    _examples = (
        [(x, "tab:blue", f"Class 0 — #{i+1}") for i, x in enumerate(_class0)] +
        [(x, "tab:orange", f"Class 1 — #{i+1}") for i, x in enumerate(_class1)]
    )

    for _col, (_x, _color, _title) in enumerate(_examples):
        _x_seq = _x.view(-1, 2).numpy()
        _vals = _x_seq[:, 0]
        _f2 = _x_seq[:, 1]
        _seq_len = len(_vals)

        if ui_task.value == "CUMSUM":
            _cumsum = _vals.cumsum()
            _axes[0, _col].plot(_vals, color=_color, alpha=0.8, lw=1)
            _axes[1, _col].plot(_cumsum, color=_color, lw=1.5)
            _axes[1, _col].axhline(5.0, color="red", linestyle="--", lw=1.5)
        elif ui_task.value == "ZERO_PADDED":
            _axes[0, _col].bar(range(_seq_len), _vals, color=_color, alpha=0.7)
            _net_count = (_vals > 0).cumsum() - (_vals < 0).cumsum()
            _axes[1, _col].plot(range(_seq_len), _net_count, color=_color, lw=2)
            _axes[1, _col].axhline(0, color="gray", linestyle="-", lw=1)
        elif ui_task.value == "TREND_STOP":
            _L = int(_f2.argmax())
            _axes[0, _col].plot(range(_L), _vals[:_L], color="tab:green", marker="o", markersize=3)
            _axes[0, _col].plot(range(_L, _seq_len), _vals[_L:], color="tab:red", marker="x", markersize=3)
            _axes[0, _col].axvline(_L, color="black", linestyle="--")
            _net_count = (_vals[:_L] > 0).cumsum() - (_vals[:_L] < 0).cumsum()
            _axes[1, _col].plot(range(_L), _net_count, color=_color, lw=2)
            _axes[1, _col].axhline(0, color="gray", linestyle="-", lw=1)
        elif ui_task.value == "COMPLEX_FEATURES":
            _c_map = {1.0: "tab:green", -1.0: "tab:red", 0.0: "gray"}
            _bar_colors = [_c_map[float(c)] for c in _f2]
            _axes[0, _col].bar(range(_seq_len), _vals, color=_bar_colors, alpha=0.7)
            _axes[1, _col].plot((_vals * _f2).cumsum(), color=_color, lw=2)
            _axes[1, _col].axhline(0, color="gray", linestyle="-", lw=1)

        _axes[0, _col].set_title(_title, fontsize=9)
        _axes[0, _col].axhline(0, color="gray", lw=0.5)
        _axes[0, _col].set_ylabel("Value" if _col == 0 else "")
        _axes[0, _col].grid(True, alpha=0.3)

        if ui_task.value == "CUMSUM":
            _axes[1, _col].set_ylabel("Cumsum" if _col == 0 else "")
        else:
            _axes[1, _col].set_ylabel("Net Count" if _col == 0 else "")
        _axes[1, _col].set_xlabel("Timestep")
        _axes[1, _col].grid(True, alpha=0.3)
        if _col == 0:
            _axes[1, _col].legend(fontsize=8)

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Dataset Sanity Checks
    """)
    return


@app.cell
def _(RNNDataset, RNNTask, mo, plt, torch, ui_task):
    mo.stop(plt is None, None)

    _task_enum = getattr(RNNTask, ui_task.value)
    _dataset = RNNDataset(size=1000, seed=42, task=_task_enum)
    _labels = torch.tensor(
        [_dataset[i][1] for i in range(1000)], dtype=torch.float32
    )

    _fig_bal, _ax_bal = plt.subplots(figsize=(4, 3))
    _counts = torch.bincount(_labels.long(), minlength=2).numpy()
    _ax_bal.bar(
        ["Class 0\n(never crosses)", "Class 1\n(crosses threshold)"],
        _counts,
        color=["tab:blue", "tab:orange"],
    )
    _ax_bal.set_title("Label Balance (N=1000)")
    _ax_bal.set_ylabel("Count")
    _ax_bal.grid(True, alpha=0.3, axis="y")
    _fig_bal.tight_layout()

    mo.vstack([
        mo.md(f"Positive rate: **{float(_labels.mean()):.3f}** (target ≈ 0.500)"),
        _fig_bal,
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Feature-Label Correlation by Sequence Position

    If each position in the sequence were equally predictive of the label,
    correlation would be uniform across timesteps. For the cumulative threshold
    task, later positions carry more signal — the cumsum has accumulated more
    by then. This demonstrates that the label depends on the full sequential
    history, not just any single position.
    """)
    return


@app.cell
def _(RNNDataset, RNNTask, mo, plt, torch, ui_task):
    mo.stop(plt is None, None)

    _task_enum = getattr(RNNTask, ui_task.value)
    _dataset = RNNDataset(size=1000, seed=42, task=_task_enum)
    _xs = torch.stack([_dataset[i][0] for i in range(1000)])
    _ys = torch.tensor(
        [_dataset[i][1] for i in range(1000)], dtype=torch.float32
    )

    _x_centered = _xs - _xs.mean(dim=0)
    _y_centered = _ys - _ys.mean()
    _covariance = (_x_centered * _y_centered.unsqueeze(1)).mean(dim=0)
    _correlation = _covariance / (_xs.std(dim=0) * _ys.std() + 1e-8)

    _fig_corr, _ax_corr = plt.subplots(figsize=(10, 4))
    _ax_corr.bar(
        range(len(_correlation)),
        _correlation.cpu().numpy(),
        color="tab:purple",
        alpha=0.8,
    )
    _ax_corr.axhline(0, color="black", lw=1)
    _ax_corr.set_title("Feature-Label Correlation by Sequence Position")
    _ax_corr.set_xlabel("Sequence Position (Timestep)")
    _ax_corr.set_ylabel("Pearson Correlation with Label")
    _ax_corr.grid(True, alpha=0.3)
    _fig_corr.tight_layout()
    _fig_corr
    return


@app.cell
def _(mo):
    mo.md("""
    ## RNN vs MLP Comparison

    Both models trained on the same sequential dataset.
    The LSTM tracks the running cumulative sum through its hidden state.
    The MLP sees all 64 values simultaneously as a flat vector —
    it can approximate the total sum but cannot track whether
    the cumsum crossed the threshold at any intermediate point.
    """)
    return


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="Run RNN vs MLP comparison")
    epochs_dropdown = mo.ui.dropdown(
        options=[10, 20, 50, 100], value=50, label="epochs"
    )
    samples_slider = mo.ui.slider(
        start=256, stop=2048, step=256, value=1024, label="num_samples"
    )
    mo.vstack([samples_slider, epochs_dropdown, run_button])
    return epochs_dropdown, run_button, samples_slider


@app.cell
def _(
    Path,
    RNNTask,
    config,
    epochs_dropdown,
    evaluate_pair,
    generate_rnn_dataset,
    mo,
    plt,
    run_button,
    samples_slider,
    ui_task,
):
    mo.stop(
        not run_button.value,
        mo.md("_Press **Run RNN vs MLP comparison** to train both models._"),
    )

    _orig_workers = config.data.num_workers
    config.data.num_workers = 0

    _n = int(samples_slider.value)
    _e = int(epochs_dropdown.value)
    _task_enum = getattr(RNNTask, ui_task.value)

    generate_rnn_dataset(num_samples=max(_n, 2048), save_path=Path("data/rnn_raw.pt"), seed=42, task=_task_enum)

    for _m in ["rnn", "mlp"]:
        _t_path = Path(f"data/sequential_to_{_m}.pt")
        if _t_path.exists():
            _t_path.unlink()

    _rnn_result = evaluate_pair(
        model_name="rnn",
        archetype="sequential",
        epochs=_e,
        batch_size=32,
        num_samples=_n,
        seed=42,
        force_regenerate=False,
    )
    _mlp_result = evaluate_pair(
        model_name="mlp",
        archetype="sequential",
        epochs=_e,
        batch_size=32,
        num_samples=_n,
        seed=42,
        force_regenerate=False,
    )

    config.data.num_workers = _orig_workers

    _rnn_acc = _rnn_result.test_metric if _rnn_result.status == "ok" else None
    _mlp_acc = _mlp_result.test_metric if _mlp_result.status == "ok" else None

    if _rnn_acc is not None and _mlp_acc is not None and plt is not None:
        _fig_cmp, _ax_cmp = plt.subplots(figsize=(5, 4))
        _ax_cmp.bar(
            ["LSTM", "MLP"],
            [_rnn_acc, _mlp_acc],
            color=["tab:orange", "tab:blue"],
            alpha=0.85,
        )
        _ax_cmp.set_ylim(0, 1)
        _ax_cmp.axhline(
            0.5, color="red", linestyle="--", lw=1.5, label="random chance"
        )
        _ax_cmp.set_title(f"Test Accuracy — {_n} samples, {_e} epochs")
        _ax_cmp.set_ylabel("Test Accuracy")
        _ax_cmp.legend()
        _ax_cmp.grid(True, alpha=0.3, axis="y")
        _fig_cmp.tight_layout()

        _out = mo.vstack([
            mo.md(f"""
            | Model | Test Accuracy |
            |---|---|
            | **LSTM** | **{_rnn_acc:.4f}** |
            | MLP | {_mlp_acc:.4f} |
            """),
            _fig_cmp,
        ])
    else:
        _out = mo.md("One or both models failed to run.")
    _out
    return


@app.cell
def _(mo):
    mo.md("""
    ## RNN Performance vs Dataset Size

    How many samples does the LSTM need to learn the task?
    This directly addresses one of the research sub-questions:
    does the advantage persist across varying dataset sizes?
    """)
    return


@app.cell
def _(mo):
    sweep_button = mo.ui.run_button(label="Run size sweep")
    mo.vstack([sweep_button])
    return (sweep_button,)


@app.cell
def _(
    Path,
    RNNTask,
    evaluate_pair,
    generate_rnn_dataset,
    mo,
    plt,
    sweep_button,
    ui_task,
):
    mo.stop(
        not sweep_button.value,
        mo.md("_Press **Run size sweep** to test across dataset sizes._"),
    )

    _sizes = [256, 512, 1024, 2048]
    _task_enum = getattr(RNNTask, ui_task.value)

    _rnn_metrics = []
    _mlp_metrics = []

    for _size in _sizes:
        generate_rnn_dataset(num_samples=_size, save_path=Path("data/rnn_raw.pt"), seed=42, task=_task_enum)
        for _m in ["rnn", "mlp"]:
            _t_path = Path(f"data/sequential_to_{_m}.pt")
            if _t_path.exists():
                _t_path.unlink()

        _r_rnn = evaluate_pair(
            model_name="rnn",
            archetype="sequential",
            epochs=50,
            batch_size=32,
            num_samples=_size,
            seed=42,
            force_regenerate=False,
        )
        _r_mlp = evaluate_pair(
            model_name="mlp",
            archetype="sequential",
            epochs=50,
            batch_size=32,
            num_samples=_size,
            seed=42,
            force_regenerate=False,
        )
        _rnn_metrics.append(
            float(_r_rnn.test_metric) if _r_rnn.test_metric is not None else 0.0
        )
        _mlp_metrics.append(
            float(_r_mlp.test_metric) if _r_mlp.test_metric is not None else 0.0
        )

    mo.stop(plt is None, mo.md("Install matplotlib to see the plot."))

    _fig_sweep, _ax_sweep = plt.subplots(figsize=(8, 4))
    _ax_sweep.plot(_sizes, _rnn_metrics, marker="o", color="tab:orange", lw=2, label="LSTM")
    _ax_sweep.plot(_sizes, _mlp_metrics, marker="s", color="tab:blue", lw=2, label="MLP")
    _ax_sweep.axhline(0.5, color="red", linestyle="--", lw=1, label="random chance")
    _ax_sweep.set_title("Test Accuracy vs Dataset Size")
    _ax_sweep.set_xlabel("Number of Training Samples")
    _ax_sweep.set_ylabel("Test Accuracy")
    _ax_sweep.legend()
    _ax_sweep.grid(True, alpha=0.3)
    _fig_sweep.tight_layout()
    _fig_sweep
    return


@app.cell
def _(mo):
    mo.md("""
    ## Next Steps

    - Replace the placeholder cumulative threshold task with a stronger archetype
      where the MLP shortcut (approximating the total sum) is eliminated
    - Run cross-architecture evaluation once all models are implemented:

    ```bash
    uv run python -m evaluation.archetype_eval --model all --archetype sequential --epochs 100
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
